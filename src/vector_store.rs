//! Trait-abstracted vector storage for document RAG and shared agent memory.
//!
//! The [`VectorStore`] trait defines the operations a vector backend must support:
//! document chunk insert/replace, memory upsert/delete, and KNN search for both
//! document and memory tables. Two backends implement this trait:
//!
//! - [`crate::lance::LanceStore`] — the original LanceDB backend (local Arrow files).
//! - [`crate::surreal::SurrealStore`] — a SurrealDB adapter that stores vectors in
//!   SurrealDB tables with HNSW indexes, unifying vector storage with the rest of
//!   the ORION memory fabric.
//!
//! Backend selection is driven by `[vector] backend = "lance" | "surreal"` in
//! `basemind.toml`. The default is `"lance"` for backward compatibility.

use std::path::Path;

use anyhow::Result;

use crate::lance::{DocumentHit, DocumentRow, MemoryHit, MemoryRow};

/// Vector store operations abstracted over the backend (LanceDB or SurrealDB).
///
/// All methods are synchronous to match the existing call pattern: the MCP server
/// wraps every call in `tokio::task::spawn_blocking`. Backends that are natively
/// async (SurrealDB) own a private tokio runtime and `block_on` internally, exactly
/// as `LanceStore` does.
pub trait VectorStore: Send + Sync {
    /// The embedding dimension this store was opened with.
    fn dim(&self) -> u16;

    /// The embedding model identifier (e.g. `"balanced"`).
    fn embedding_model(&self) -> &str;

    /// The on-disk directory backing this store (for GC / cache stats).
    fn dir(&self) -> &Path;

    /// Replace all document rows for the given `(scope, path)` pair and insert
    /// the supplied rows. Used by the scanner during incremental re-extract.
    fn replace_document(&self, scope: &str, path: &str, rows: Vec<DocumentRow>) -> Result<()>;

    /// Insert / upsert one memory row keyed by `(scope, visibility, agent_id, key)`.
    /// Existing rows with the same key are removed first.
    fn upsert_memory(&self, row: MemoryRow) -> Result<()>;

    /// Delete one memory entry by `(scope, visibility, agent_id, key)`. Returns
    /// the number of rows actually deleted (`0` when no row matched).
    fn delete_memory(
        &self,
        scope: &str,
        visibility: &str,
        agent_id: &str,
        key: &str,
    ) -> Result<u64>;

    /// KNN over the documents table for one scope.
    fn search_documents(
        &self,
        scope: &str,
        query: Vec<f32>,
        limit: usize,
        mime_type_filter: Option<&str>,
    ) -> Result<Vec<DocumentHit>>;

    /// KNN over the memory table for one `(scope, visibility, agent_id)` namespace.
    fn search_memory(
        &self,
        scope: &str,
        visibility: &str,
        agent_id: &str,
        query: Vec<f32>,
        limit: usize,
        tag_filter: Option<&str>,
    ) -> Result<Vec<MemoryHit>>;
}
