//! SurrealDB-backed vector storage implementing [`crate::vector_store::VectorStore`].
//!
//! Replaces the LanceDB adapter for environments that want a single unified vector
//! store (SurrealDB). The store connects to a SurrealDB instance over WebSocket,
//! creates two tables (`documents` and `memory`) with HNSW vector indexes, and
//! provides the same insert/upsert/delete/KNN surface as [`crate::lance::LanceStore`].
//!
//! # Configuration
//!
//! Add a `[vector]` section to `basemind.toml`:
//!
//! ```toml
//! [vector]
//! backend = "surreal"           # "lance" (default) or "surreal"
//! surreal_endpoint = "ws://localhost:8765"
//! surreal_namespace = "basemind"
//! surreal_database = "basemind"
//! surreal_username = "root"
//! surreal_password = "root"
//! ```
//!
//! # Schema
//!
//! ## `documents` table
//! - `scope`       string    repo identity
//! - `path`        string    repo-relative file path
//! - `chunk_idx`   int       0-based chunk index within the file
//! - `mime_type`   string    IANA MIME type
//! - `text`        string    chunk text
//! - `byte_start`  int       chunk start byte offset
//! - `byte_end`    int       chunk end byte offset
//! - `embedding`   array<float>  embedding vector (HNSW indexed)
//!
//! ## `memory` table
//! - `scope`       string    repo identity
//! - `key`         string    lookup key (unique within namespace)
//! - `value`       string    stored value text
//! - `tags`        array<string>  optional tags
//! - `visibility`  string    "group" or "individual"
//! - `agent_id`    string    owner for individual tier (empty for group)
//! - `embedding`   array<float>  embedding vector (HNSW indexed)
//! - `created_at`  int       microseconds since unix epoch
//! - `updated_at`  int       microseconds since unix epoch

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, anyhow};
use serde::{Deserialize, Serialize};
use surrealdb::Surreal;
use surrealdb::engine::remote::http::{Client, Http};
use surrealdb::opt::auth::Root;
use tokio::runtime::Runtime;

use crate::lance::{DocumentHit, DocumentRow, MemoryHit, MemoryRow};
use crate::vector_store::VectorStore;

/// On-disk metadata for the SurrealDB vector store. Mirrors [`LanceMeta`] — a
/// mismatch on `(dim, embedding_model, schema_ver)` triggers a wipe-and-rebuild
/// of the local meta file (the remote SurrealDB tables are dropped and recreated).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
struct SurrealMeta {
    dim: u16,
    embedding_model: String,
    #[serde(default)]
    schema_ver: u32,
}

const META_FILE: &str = "surreal_meta.json";

/// Schema version, bound to the release minor exactly like `MEMORY_SCHEMA_VER`.
/// A bump wipes and rebuilds the SurrealDB tables.
pub const SURREAL_SCHEMA_VER: u32 = crate::version::RELEASE_MINOR as u32;

/// Configuration for connecting to a SurrealDB instance.
#[derive(Debug, Clone)]
pub struct SurrealConfig {
    pub endpoint: String,
    pub namespace: String,
    pub database: String,
    pub username: String,
    pub password: String,
}

impl Default for SurrealConfig {
    fn default() -> Self {
        Self {
            endpoint: "http://127.0.0.1:8765".to_string(),
            namespace: "basemind".to_string(),
            database: "basemind".to_string(),
            username: "root".to_string(),
            password: "root".to_string(),
        }
    }
}

/// SurrealDB-backed vector store. Cheap to clone (internal Arc).
#[derive(Clone)]
pub struct SurrealStore {
    inner: Arc<SurrealStoreInner>,
}

struct SurrealStoreInner {
    /// Owned tokio runtime for async SurrealDB calls. Taken in `Drop` to avoid
    /// "cannot drop runtime in a context where blocking is not allowed" panics.
    runtime: Option<Runtime>,
    /// The SurrealDB client. Connected to a specific namespace + database.
    db: Surreal<Client>,
    dim: u16,
    embedding_model: String,
    /// Local directory used for the meta.json file (for GC / cache stats).
    /// Mirrors the LanceStore's `dir` field — the `.basemind/lance/` directory
    /// is repurposed (or `.basemind/surreal/` is used) for the local sidecar.
    dir: PathBuf,
}

impl SurrealStoreInner {
    fn rt(&self) -> &Runtime {
        self.runtime
            .as_ref()
            .expect("SurrealStore runtime is present until drop")
    }
}

impl Drop for SurrealStoreInner {
    fn drop(&mut self) {
        if let Some(runtime) = self.runtime.take() {
            runtime.shutdown_background();
        }
    }
}

/// Serde structs for SurrealDB record operations.

#[derive(Debug, Serialize, Deserialize)]
struct DocumentRecord {
    scope: String,
    path: String,
    chunk_idx: u32,
    mime_type: String,
    text: String,
    byte_start: u32,
    byte_end: u32,
    embedding: Vec<f32>,
}

#[derive(Debug, Serialize, Deserialize)]
struct MemoryRecord {
    scope: String,
    key: String,
    value: String,
    tags: Vec<String>,
    visibility: String,
    agent_id: String,
    embedding: Vec<f32>,
    created_at: i64,
    updated_at: i64,
}

/// A search hit from the documents table, as returned by SurrealDB.
#[derive(Debug, Deserialize)]
struct DocumentSearchResult {
    path: String,
    chunk_idx: u32,
    text: String,
    mime_type: String,
    byte_start: u32,
    byte_end: u32,
    /// SurrealDB's `vector::distance::knn()` function returns the distance.
    distance: Option<f32>,
}

/// A search hit from the memory table, as returned by SurrealDB.
#[derive(Debug, Deserialize)]
struct MemorySearchResult {
    key: String,
    value: String,
    tags: Vec<String>,
    distance: Option<f32>,
}

/// Strip the scheme from an endpoint URL for the surrealdb HTTP engine.
///
/// The `surrealdb` crate's `IntoEndpoint<Http>` impl prepends `http://` to the
/// input string, so passing `"http://127.0.0.1:8765"` results in
/// `"http://http://127.0.0.1:8765"`. We strip any existing scheme so the
/// final URL is well-formed.
fn strip_scheme(endpoint: &str) -> &str {
    endpoint
        .strip_prefix("http://")
        .or_else(|| endpoint.strip_prefix("https://"))
        .unwrap_or(endpoint)
}

impl SurrealStore {
    /// Open (or initialise) a SurrealDB-backed vector store.
    ///
    /// `dir` is a local directory used for the meta.json sidecar (same pattern as
    /// LanceStore). The actual vector data lives in SurrealDB tables.
    pub fn open(dir: &Path, dim: u16, embedding_model: &str, config: &SurrealConfig) -> Result<Self> {
        std::fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
        let meta_path = dir.join(META_FILE);
        let expected = SurrealMeta {
            dim,
            embedding_model: embedding_model.to_string(),
            schema_ver: SURREAL_SCHEMA_VER,
        };
        wipe_on_mismatch(dir, &meta_path, &expected, config)?;

        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .context("build tokio runtime for SurrealStore")?;

        let db = runtime.block_on(async {
            let db = Surreal::new::<Http>(strip_scheme(&config.endpoint))
                .await
                .map_err(|e| anyhow!("connect to SurrealDB at {}: {e}", config.endpoint))?;
            // Authenticate as root user (SurrealDB 2.x+ requires auth for queries).
            db.signin(Root {
                username: config.username.clone(),
                password: config.password.clone(),
            })
            .await
            .map_err(|e| anyhow!("signin to SurrealDB: {e}"))?;
            db.use_ns(&config.namespace)
                .use_db(&config.database)
                .await
                .map_err(|e| anyhow!("use ns/db: {e}"))?;
            Ok::<_, anyhow::Error>(db)
        })?;

        // Ensure both tables exist with HNSW indexes.
        runtime.block_on(async {
            ensure_tables(&db, dim).await?;
            anyhow::Ok(())
        })?;

        if !meta_path.exists() {
            let body = serde_json::to_vec_pretty(&expected).context("serialize surreal meta.json")?;
            std::fs::write(&meta_path, body)
                .with_context(|| format!("write {}", meta_path.display()))?;
        }

        Ok(Self {
            inner: Arc::new(SurrealStoreInner {
                runtime: Some(runtime),
                db,
                dim,
                embedding_model: embedding_model.to_string(),
                dir: dir.to_path_buf(),
            }),
        })
    }
}

impl VectorStore for SurrealStore {
    fn dim(&self) -> u16 {
        self.inner.dim
    }

    fn embedding_model(&self) -> &str {
        &self.inner.embedding_model
    }

    fn dir(&self) -> &Path {
        &self.inner.dir
    }

    fn replace_document(&self, scope: &str, path: &str, rows: Vec<DocumentRow>) -> Result<()> {
        self.inner.rt().block_on(async {
            // Delete existing rows for this (scope, path) pair.
            let sql = "DELETE FROM documents WHERE scope = $scope AND path = $path";
            self.inner
                .db
                .query(sql)
                .bind(("scope", scope.to_string()))
                .bind(("path", path.to_string()))
                .await
                .context("delete existing document rows")?;

            if rows.is_empty() {
                return Ok(());
            }

            // Insert new rows.
            for row in &rows {
                if row.embedding.len() != usize::from(self.inner.dim) {
                    return Err(anyhow!(
                        "documents row embedding dim {} does not match store dim {}",
                        row.embedding.len(),
                        self.inner.dim
                    ));
                }
                let record = DocumentRecord {
                    scope: row.scope.clone(),
                    path: row.path.clone(),
                    chunk_idx: row.chunk_idx,
                    mime_type: row.mime_type.clone(),
                    text: row.text.clone(),
                    byte_start: row.byte_start,
                    byte_end: row.byte_end,
                    embedding: row.embedding.clone(),
                };
                self.inner.db.create::<Option<serde_json::Value>>("documents").content(serde_json::to_value(&record)?)
                    .await
                    .context("insert document row")?;
            }
            Ok(())
        })
    }

    fn upsert_memory(&self, row: MemoryRow) -> Result<()> {
        self.inner.rt().block_on(async {
            // Delete existing row with the same key in this namespace.
            let sql = "DELETE FROM memory WHERE scope = $scope AND visibility = $visibility AND agent_id = $agent_id AND key = $key";
            self.inner
                .db
                .query(sql)
                .bind(("scope", row.scope.clone()))
                .bind(("visibility", row.visibility.clone()))
                .bind(("agent_id", row.agent_id.clone()))
                .bind(("key", row.key.clone()))
                .await
                .context("delete previous memory entry")?;

            if row.embedding.len() != usize::from(self.inner.dim) {
                return Err(anyhow!(
                    "memory row embedding dim {} does not match store dim {}",
                    row.embedding.len(),
                    self.inner.dim
                ));
            }

            let record = MemoryRecord {
                scope: row.scope.clone(),
                key: row.key.clone(),
                value: row.value.clone(),
                tags: row.tags.clone(),
                visibility: row.visibility.clone(),
                agent_id: row.agent_id.clone(),
                embedding: row.embedding.clone(),
                created_at: row.created_at,
                updated_at: row.updated_at,
            };
            self.inner.db.create::<Option<serde_json::Value>>("memory").content(serde_json::to_value(&record)?)
                .await
                .context("insert memory row")?;
            Ok(())
        })
    }

    fn delete_memory(
        &self,
        scope: &str,
        visibility: &str,
        agent_id: &str,
        key: &str,
    ) -> Result<u64> {
        self.inner.rt().block_on(async {
            let sql = "DELETE FROM memory WHERE scope = $scope AND visibility = $visibility AND agent_id = $agent_id AND key = $key RETURN BEFORE";
            let mut result = self
                .inner
                .db
                .query(sql)
                .bind(("scope", scope.to_string()))
                .bind(("visibility", visibility.to_string()))
                .bind(("agent_id", agent_id.to_string()))
                .bind(("key", key.to_string()))
                .await
                .context("delete memory entry")?;

            // SurrealDB v3: count from the statement output array.
            let deleted: Vec<serde_json::Value> = result.take(0).unwrap_or_default();
            Ok(deleted.len() as u64)
        })
    }

    fn search_documents(
        &self,
        scope: &str,
        query: Vec<f32>,
        limit: usize,
        mime_type_filter: Option<&str>,
    ) -> Result<Vec<DocumentHit>> {
        if query.len() != usize::from(self.inner.dim) {
            return Err(anyhow!(
                "query vector dim {} does not match store dim {}",
                query.len(),
                self.inner.dim
            ));
        }

        self.inner.rt().block_on(async {
            let limit_u32 = u32::try_from(limit).unwrap_or(u32::MAX);
            let sql = if mime_type_filter.is_some() {
                format!(
                    "SELECT path, chunk_idx, text, mime_type, byte_start, byte_end, vector::distance::knn() AS distance \
                     FROM documents \
                     WHERE scope = $scope AND mime_type = $mime \
                     AND embedding <|{limit_u32},COSINE|> $query \
                     ORDER BY distance \
                     LIMIT {limit_u32}"
                )
            } else {
                format!(
                    "SELECT path, chunk_idx, text, mime_type, byte_start, byte_end, vector::distance::knn() AS distance \
                     FROM documents \
                     WHERE scope = $scope \
                     AND embedding <|{limit_u32},COSINE|> $query \
                     ORDER BY distance \
                     LIMIT {limit_u32}"
                )
            };

            let mut q = self
                .inner
                .db
                .query(sql)
                .bind(("scope", scope.to_string()))
                .bind(("query", query.clone()));

            if let Some(mime) = mime_type_filter {
                q = q.bind(("mime", mime.to_string()));
            }

            let mut result = q.await.context("run document search")?;
            let hits: Vec<DocumentSearchResult> = result.take::<Vec<serde_json::Value>>(0).context("parse document search results")?
                .into_iter()
                .filter_map(|v| serde_json::from_value(v).ok())
                .collect();

            Ok(hits
                .into_iter()
                .map(|h| DocumentHit {
                    path: h.path,
                    chunk_idx: h.chunk_idx,
                    text: h.text,
                    mime_type: h.mime_type,
                    byte_start: h.byte_start,
                    byte_end: h.byte_end,
                    distance: h.distance.unwrap_or(0.0),
                })
                .collect())
        })
    }

    fn search_memory(
        &self,
        scope: &str,
        visibility: &str,
        agent_id: &str,
        query: Vec<f32>,
        limit: usize,
        tag_filter: Option<&str>,
    ) -> Result<Vec<MemoryHit>> {
        if query.len() != usize::from(self.inner.dim) {
            return Err(anyhow!(
                "query vector dim {} does not match store dim {}",
                query.len(),
                self.inner.dim
            ));
        }

        self.inner.rt().block_on(async {
            let limit_u32 = u32::try_from(limit).unwrap_or(u32::MAX);
            let sql = format!(
                "SELECT key, value, tags, vector::distance::knn() AS distance \
                 FROM memory \
                 WHERE scope = $scope AND visibility = $visibility AND agent_id = $agent_id \
                 AND embedding <|{limit_u32},COSINE|> $query \
                 ORDER BY distance \
                 LIMIT {limit_u32}"
            );

            let mut result = self
                .inner
                .db
                .query(sql)
                .bind(("scope", scope.to_string()))
                .bind(("visibility", visibility.to_string()))
                .bind(("agent_id", agent_id.to_string()))
                .bind(("query", query.clone()))
                .await
                .context("run memory search")?;

            let mut hits: Vec<MemorySearchResult> =
                result.take::<Vec<serde_json::Value>>(0).context("parse memory search results")?
                    .into_iter()
                    .filter_map(|v| serde_json::from_value(v).ok())
                    .collect();

            // Post-filter by tag (same as LanceStore).
            if let Some(tag) = tag_filter {
                hits.retain(|h| h.tags.iter().any(|t| t == tag));
            }

            Ok(hits
                .into_iter()
                .map(|h| MemoryHit {
                    key: h.key,
                    value: h.value,
                    tags: h.tags,
                    distance: h.distance.unwrap_or(0.0),
                })
                .collect())
        })
    }
}

// ─── Schema management ──────────────────────────────────────────────────────

async fn ensure_tables(db: &Surreal<Client>, dim: u16) -> Result<()> {
    let dim_str = dim.to_string();
    let documents_sql = format!(
        "DEFINE TABLE documents;
         DEFINE FIELD scope ON documents TYPE string;
         DEFINE FIELD path ON documents TYPE string;
         DEFINE FIELD chunk_idx ON documents TYPE int;
         DEFINE FIELD mime_type ON documents TYPE string;
         DEFINE FIELD text ON documents TYPE string;
         DEFINE FIELD byte_start ON documents TYPE int;
         DEFINE FIELD byte_end ON documents TYPE int;
         DEFINE FIELD embedding ON documents TYPE array<float>;
         DEFINE INDEX hnsw_documents ON documents FIELDS embedding HNSW DIMENSION {dim_str};"
    );

    let memory_sql = format!(
        "DEFINE TABLE memory;
         DEFINE FIELD scope ON memory TYPE string;
         DEFINE FIELD key ON memory TYPE string;
         DEFINE FIELD value ON memory TYPE string;
         DEFINE FIELD tags ON memory TYPE array<string>;
         DEFINE FIELD visibility ON memory TYPE string;
         DEFINE FIELD agent_id ON memory TYPE string;
         DEFINE FIELD embedding ON memory TYPE array<float>;
         DEFINE FIELD created_at ON memory TYPE int;
         DEFINE FIELD updated_at ON memory TYPE int;
         DEFINE INDEX hnsw_memory ON memory FIELDS embedding HNSW DIMENSION {dim_str};"
    );

    // Run both schema definitions. `DEFINE` statements are idempotent in SurrealDB.
    db.query(&documents_sql).await.context("define documents table")?;
    db.query(&memory_sql).await.context("define memory table")?;

    Ok(())
}

/// Wipe the SurrealDB tables if the local meta.json reports a different
/// `(dim, embedding_model, schema_ver)` triple. Mirrors `wipe_on_mismatch`
/// from the LanceDB module.
fn wipe_on_mismatch(
    dir: &Path,
    meta_path: &Path,
    expected: &SurrealMeta,
    config: &SurrealConfig,
) -> Result<()> {
    if !meta_path.exists() {
        // Even with no local meta, the remote tables might exist from a
        // previous run with different dims. We can't know, so we just proceed —
        // `ensure_tables` with HNSW will fail if the dimension mismatches, and
        // the caller should handle that. For now, return Ok.
        return Ok(());
    }
    let bytes =
        std::fs::read(meta_path).with_context(|| format!("read {}", meta_path.display()))?;
    let actual: SurrealMeta =
        serde_json::from_slice(&bytes).with_context(|| format!("parse {}", meta_path.display()))?;
    if actual == *expected {
        return Ok(());
    }

    tracing::warn!(
        old_dim = actual.dim,
        new_dim = expected.dim,
        old_model = %actual.embedding_model,
        new_model = %expected.embedding_model,
        old_schema_ver = actual.schema_ver,
        new_schema_ver = expected.schema_ver,
        "surreal store dim/model/schema mismatch — dropping tables and wiping meta"
    );

    // Drop the remote tables so they can be recreated with the new schema.
    // We use a short-lived runtime for this since `open` hasn't built one yet.
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .context("build temp runtime for wipe")?;
    runtime.block_on(async {
        let db = Surreal::new::<Http>(strip_scheme(&config.endpoint))
            .await
            .map_err(|e| anyhow!("connect for wipe: {e}"))?;
        db.signin(Root {
            username: config.username.clone(),
            password: config.password.clone(),
        })
        .await
        .map_err(|e| anyhow!("signin for wipe: {e}"))?;
        db.use_ns(&config.namespace)
            .use_db(&config.database)
            .await
            .map_err(|e| anyhow!("use ns/db for wipe: {e}"))?;
        db.query("REMOVE TABLE documents;")
            .await
            .context("drop documents table")?;
        db.query("REMOVE TABLE memory;")
            .await
            .context("drop memory table")?;
        Ok::<_, anyhow::Error>(())
    })?;

    // Remove every file/dirs under `dir` but keep the dir itself.
    for entry in std::fs::read_dir(dir).with_context(|| format!("read_dir {}", dir.display()))? {
        let entry = entry.context("entry")?;
        let p = entry.path();
        if p.is_dir() {
            std::fs::remove_dir_all(&p).with_context(|| format!("remove {}", p.display()))?;
        } else {
            std::fs::remove_file(&p).with_context(|| format!("remove {}", p.display()))?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn meta_roundtrip() {
        let meta = SurrealMeta {
            dim: 384,
            embedding_model: "balanced".to_string(),
            schema_ver: SURREAL_SCHEMA_VER,
        };
        let json = serde_json::to_vec(&meta).unwrap();
        let back: SurrealMeta = serde_json::from_slice(&json).unwrap();
        assert_eq!(meta, back);
    }

    #[test]
    fn pre_schema_meta_defaults_to_zero() {
        let json = br#"{"dim":384,"embedding_model":"balanced"}"#;
        let meta: SurrealMeta = serde_json::from_slice(json).unwrap();
        assert_eq!(meta.schema_ver, 0);
        assert_ne!(meta.schema_ver, SURREAL_SCHEMA_VER, "must trigger wipe");
    }

    #[test]
    fn default_config_has_sensible_values() {
        let cfg = SurrealConfig::default();
        assert!(cfg.endpoint.starts_with("http://"));
        assert!(!cfg.namespace.is_empty());
        assert!(!cfg.database.is_empty());
    }
}
