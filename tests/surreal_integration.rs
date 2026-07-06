//! Integration tests for the SurrealDB vector store backend.
//!
//! These tests require a live SurrealDB instance accessible at
//! `ws://localhost:8765` with root credentials. They create a dedicated
//! `basemind_test` namespace/database to avoid clobbering production data.
//!
//! Run with:
//! ```sh
//! cargo test --features memory,surreal --test surreal_integration -- --test-threads=1
//! ```

#![cfg(all(feature = "memory", feature = "surreal"))]

use std::time::{SystemTime, UNIX_EPOCH};

use basemind::lance::{DocumentRow, MemoryRow};
use basemind::surreal::{SurrealConfig, SurrealStore};
use basemind::vector_store::VectorStore;
use tempfile::TempDir;

/// Real SurrealDB credentials from the ORION environment.
fn test_config() -> SurrealConfig {
    SurrealConfig {
        endpoint: "http://127.0.0.1:8765".to_string(),
        namespace: "basemind_test".to_string(),
        database: "basemind_test".to_string(),
        username: "root".to_string(),
        password: "tyXU0Ps0mIkHxfI5x3lPNC0wM9ALr1MN".to_string(),
    }
}

/// Unique scope per test run to avoid collisions between parallel test runs.
fn unique_scope() -> String {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    format!("test_{ts}")
}

fn micros_now() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_micros() as i64
}

/// Open a SurrealStore with a temp dir for the meta.json sidecar.
fn open_store(dir: &TempDir, dim: u16) -> SurrealStore {
    SurrealStore::open(dir.path(), dim, "balanced", &test_config())
        .expect("failed to open SurrealStore against live SurrealDB")
}

// ─── Document operations ─────────────────────────────────────────────────────

#[test]
fn test_document_insert_and_search() {
    let dir = TempDir::new().unwrap();
    let store = open_store(&dir, 4);
    let scope = unique_scope();

    let rows = vec![
        DocumentRow {
            scope: scope.clone(),
            path: "src/main.rs".to_string(),
            chunk_idx: 0,
            mime_type: "text/rust".to_string(),
            text: "fn main() {}".to_string(),
            byte_start: 0,
            byte_end: 12,
            embedding: vec![1.0, 0.0, 0.0, 0.0],
        },
        DocumentRow {
            scope: scope.clone(),
            path: "src/main.rs".to_string(),
            chunk_idx: 1,
            mime_type: "text/rust".to_string(),
            text: "println!()".to_string(),
            byte_start: 12,
            byte_end: 23,
            embedding: vec![0.9, 0.1, 0.0, 0.0],
        },
        DocumentRow {
            scope: scope.clone(),
            path: "src/lib.rs".to_string(),
            chunk_idx: 0,
            mime_type: "text/rust".to_string(),
            text: "pub fn lib() {}".to_string(),
            byte_start: 0,
            byte_end: 15,
            embedding: vec![0.0, 1.0, 0.0, 0.0],
        },
    ];

    store
        .replace_document(&scope, "src/main.rs", rows[..2].to_vec())
        .expect("insert document rows");

    store
        .replace_document(&scope, "src/lib.rs", vec![rows[2].clone()])
        .expect("insert lib.rs rows");

    // Search for vectors closest to [1.0, 0.0, 0.0, 0.0]
    let hits = store
        .search_documents(&scope, vec![1.0, 0.0, 0.0, 0.0], 3, None)
        .expect("search documents");

    assert!(!hits.is_empty(), "should find at least one document");
    assert_eq!(hits[0].path, "src/main.rs");
    assert_eq!(hits[0].chunk_idx, 0);
    assert!(hits[0].distance < 0.01, "exact match should have ~0 distance");
}

#[test]
fn test_document_replace_deletes_old() {
    let dir = TempDir::new().unwrap();
    let store = open_store(&dir, 4);
    let scope = unique_scope();

    // Insert initial rows.
    store
        .replace_document(
            &scope,
            "file.rs",
            vec![DocumentRow {
                scope: scope.clone(),
                path: "file.rs".to_string(),
                chunk_idx: 0,
                mime_type: "text/rust".to_string(),
                text: "old content".to_string(),
                byte_start: 0,
                byte_end: 11,
                embedding: vec![1.0, 0.0, 0.0, 0.0],
            }],
        )
        .unwrap();

    // Replace with different content.
    store
        .replace_document(
            &scope,
            "file.rs",
            vec![DocumentRow {
                scope: scope.clone(),
                path: "file.rs".to_string(),
                chunk_idx: 0,
                mime_type: "text/rust".to_string(),
                text: "new content".to_string(),
                byte_start: 0,
                byte_end: 11,
                embedding: vec![0.0, 1.0, 0.0, 0.0],
            }],
        )
        .unwrap();

    // Search for the old embedding — should still find the record but with new text.
    let hits = store
        .search_documents(&scope, vec![0.0, 1.0, 0.0, 0.0], 10, None)
        .expect("search documents");

    let our_hits: Vec<_> = hits.into_iter().filter(|h| h.path == "file.rs").collect();
    assert_eq!(our_hits.len(), 1, "should have exactly one row for file.rs");
    assert_eq!(our_hits[0].text, "new content");
}

#[test]
fn test_document_mime_type_filter() {
    let dir = TempDir::new().unwrap();
    let store = open_store(&dir, 4);
    let scope = unique_scope();

    store
        .replace_document(
            &scope,
            "a.py",
            vec![DocumentRow {
                scope: scope.clone(),
                path: "a.py".to_string(),
                chunk_idx: 0,
                mime_type: "text/python".to_string(),
                text: "print()".to_string(),
                byte_start: 0,
                byte_end: 7,
                embedding: vec![1.0, 0.0, 0.0, 0.0],
            }],
        )
        .unwrap();

    store
        .replace_document(
            &scope,
            "b.rs",
            vec![DocumentRow {
                scope: scope.clone(),
                path: "b.rs".to_string(),
                chunk_idx: 0,
                mime_type: "text/rust".to_string(),
                text: "println!()".to_string(),
                byte_start: 0,
                byte_end: 10,
                embedding: vec![0.99, 0.01, 0.0, 0.0],
            }],
        )
        .unwrap();

    // Search with mime_type filter.
    let rust_hits = store
        .search_documents(&scope, vec![1.0, 0.0, 0.0, 0.0], 10, Some("text/rust"))
        .expect("search documents with mime filter");

    assert!(
        rust_hits.iter().all(|h| h.mime_type == "text/rust"),
        "all hits should be rust files"
    );
    assert!(!rust_hits.is_empty());
}

#[test]
fn test_document_scope_isolation() {
    let dir = TempDir::new().unwrap();
    let store = open_store(&dir, 4);
    let scope_a = format!("{}_a", unique_scope());
    let scope_b = format!("{}_b", unique_scope());

    store
        .replace_document(
            &scope_a,
            "file.rs",
            vec![DocumentRow {
                scope: scope_a.clone(),
                path: "file.rs".to_string(),
                chunk_idx: 0,
                mime_type: "text/rust".to_string(),
                text: "scope a".to_string(),
                byte_start: 0,
                byte_end: 7,
                embedding: vec![1.0, 0.0, 0.0, 0.0],
            }],
        )
        .unwrap();

    store
        .replace_document(
            &scope_b,
            "file.rs",
            vec![DocumentRow {
                scope: scope_b.clone(),
                path: "file.rs".to_string(),
                chunk_idx: 0,
                mime_type: "text/rust".to_string(),
                text: "scope b".to_string(),
                byte_start: 0,
                byte_end: 7,
                embedding: vec![1.0, 0.0, 0.0, 0.0],
            }],
        )
        .unwrap();

    let hits_a = store
        .search_documents(&scope_a, vec![1.0, 0.0, 0.0, 0.0], 10, None)
        .unwrap();
    let hits_b = store
        .search_documents(&scope_b, vec![1.0, 0.0, 0.0, 0.0], 10, None)
        .unwrap();

    assert_eq!(hits_a.len(), 1);
    assert_eq!(hits_a[0].text, "scope a");
    assert_eq!(hits_b.len(), 1);
    assert_eq!(hits_b[0].text, "scope b");
}

// ─── Memory operations ───────────────────────────────────────────────────────

#[test]
fn test_memory_upsert_and_search() {
    let dir = TempDir::new().unwrap();
    let store = open_store(&dir, 4);
    let scope = unique_scope();
    let now = micros_now();

    store
        .upsert_memory(MemoryRow {
            scope: scope.clone(),
            key: "preference".to_string(),
            value: "user prefers dark mode".to_string(),
            tags: vec!["ui".to_string(), "preference".to_string()],
            visibility: "group".to_string(),
            agent_id: String::new(),
            embedding: vec![1.0, 0.0, 0.0, 0.0],
            created_at: now,
            updated_at: now,
        })
        .expect("upsert memory");

    store
        .upsert_memory(MemoryRow {
            scope: scope.clone(),
            key: "note".to_string(),
            value: "remember to deploy".to_string(),
            tags: vec!["ops".to_string()],
            visibility: "group".to_string(),
            agent_id: String::new(),
            embedding: vec![0.0, 1.0, 0.0, 0.0],
            created_at: now,
            updated_at: now,
        })
        .expect("upsert memory");

    let hits = store
        .search_memory(&scope, "group", "", vec![1.0, 0.0, 0.0, 0.0], 10, None)
        .expect("search memory");

    assert!(!hits.is_empty());
    assert_eq!(hits[0].key, "preference");
    assert!(hits[0].distance < 0.01);
}

#[test]
fn test_memory_upsert_replaces_existing() {
    let dir = TempDir::new().unwrap();
    let store = open_store(&dir, 4);
    let scope = unique_scope();
    let now = micros_now();

    // Insert initial memory.
    store
        .upsert_memory(MemoryRow {
            scope: scope.clone(),
            key: "setting".to_string(),
            value: "old value".to_string(),
            tags: vec![],
            visibility: "group".to_string(),
            agent_id: String::new(),
            embedding: vec![1.0, 0.0, 0.0, 0.0],
            created_at: now,
            updated_at: now,
        })
        .unwrap();

    // Upsert with same key — should replace, not duplicate.
    store
        .upsert_memory(MemoryRow {
            scope: scope.clone(),
            key: "setting".to_string(),
            value: "new value".to_string(),
            tags: vec![],
            visibility: "group".to_string(),
            agent_id: String::new(),
            embedding: vec![1.0, 0.0, 0.0, 0.0],
            created_at: now,
            updated_at: now,
        })
        .unwrap();

    let hits = store
        .search_memory(&scope, "group", "", vec![1.0, 0.0, 0.0, 0.0], 10, None)
        .unwrap();

    let setting_hits: Vec<_> = hits.into_iter().filter(|h| h.key == "setting").collect();
    assert_eq!(setting_hits.len(), 1, "upsert should replace, not duplicate");
    assert_eq!(setting_hits[0].value, "new value");
}

#[test]
fn test_memory_delete() {
    let dir = TempDir::new().unwrap();
    let store = open_store(&dir, 4);
    let scope = unique_scope();
    let now = micros_now();

    store
        .upsert_memory(MemoryRow {
            scope: scope.clone(),
            key: "to_delete".to_string(),
            value: "temporary".to_string(),
            tags: vec![],
            visibility: "group".to_string(),
            agent_id: String::new(),
            embedding: vec![1.0, 0.0, 0.0, 0.0],
            created_at: now,
            updated_at: now,
        })
        .unwrap();

    let deleted = store
        .delete_memory(&scope, "group", "", "to_delete")
        .expect("delete memory");
    assert_eq!(deleted, 1, "should delete exactly one row");

    // Deleting again should return 0.
    let deleted_again = store
        .delete_memory(&scope, "group", "", "to_delete")
        .expect("delete memory again");
    assert_eq!(deleted_again, 0, "should delete zero rows on second call");
}

#[test]
fn test_memory_tag_filter() {
    let dir = TempDir::new().unwrap();
    let store = open_store(&dir, 4);
    let scope = unique_scope();
    let now = micros_now();

    store
        .upsert_memory(MemoryRow {
            scope: scope.clone(),
            key: "tagged".to_string(),
            value: "has tag".to_string(),
            tags: vec!["important".to_string()],
            visibility: "group".to_string(),
            agent_id: String::new(),
            embedding: vec![1.0, 0.0, 0.0, 0.0],
            created_at: now,
            updated_at: now,
        })
        .unwrap();

    store
        .upsert_memory(MemoryRow {
            scope: scope.clone(),
            key: "untagged".to_string(),
            value: "no tag".to_string(),
            tags: vec!["other".to_string()],
            visibility: "group".to_string(),
            agent_id: String::new(),
            embedding: vec![0.99, 0.01, 0.0, 0.0],
            created_at: now,
            updated_at: now,
        })
        .unwrap();

    let filtered = store
        .search_memory(&scope, "group", "", vec![1.0, 0.0, 0.0, 0.0], 10, Some("important"))
        .unwrap();

    assert_eq!(filtered.len(), 1);
    assert_eq!(filtered[0].key, "tagged");
}

#[test]
fn test_memory_visibility_isolation() {
    let dir = TempDir::new().unwrap();
    let store = open_store(&dir, 4);
    let scope = unique_scope();
    let now = micros_now();

    // Group-tier memory.
    store
        .upsert_memory(MemoryRow {
            scope: scope.clone(),
            key: "group_key".to_string(),
            value: "group memory".to_string(),
            tags: vec![],
            visibility: "group".to_string(),
            agent_id: String::new(),
            embedding: vec![1.0, 0.0, 0.0, 0.0],
            created_at: now,
            updated_at: now,
        })
        .unwrap();

    // Individual-tier memory for agent "alice".
    store
        .upsert_memory(MemoryRow {
            scope: scope.clone(),
            key: "alice_key".to_string(),
            value: "alice memory".to_string(),
            tags: vec![],
            visibility: "individual".to_string(),
            agent_id: "alice".to_string(),
            embedding: vec![1.0, 0.0, 0.0, 0.0],
            created_at: now,
            updated_at: now,
        })
        .unwrap();

    // Search group tier — should only see group_key.
    let group_hits = store
        .search_memory(&scope, "group", "", vec![1.0, 0.0, 0.0, 0.0], 10, None)
        .unwrap();
    assert_eq!(group_hits.len(), 1);
    assert_eq!(group_hits[0].key, "group_key");

    // Search individual tier for alice — should only see alice_key.
    let alice_hits = store
        .search_memory(&scope, "individual", "alice", vec![1.0, 0.0, 0.0, 0.0], 10, None)
        .unwrap();
    assert_eq!(alice_hits.len(), 1);
    assert_eq!(alice_hits[0].key, "alice_key");
}

// ─── Edge cases ─────────────────────────────────────────────────────────────

#[test]
fn test_dimension_mismatch_errors() {
    let dir = TempDir::new().unwrap();
    let store = open_store(&dir, 4);
    let scope = unique_scope();

    let result = store.replace_document(
        &scope,
        "file.rs",
        vec![DocumentRow {
            scope: scope.clone(),
            path: "file.rs".to_string(),
            chunk_idx: 0,
            mime_type: "text/rust".to_string(),
            text: "wrong dim".to_string(),
            byte_start: 0,
            byte_end: 9,
            embedding: vec![1.0, 0.0, 0.0], // 3-dim, not 4
        }],
    );

    assert!(result.is_err(), "should reject wrong-dimension embedding");
}

#[test]
fn test_empty_document_replace() {
    let dir = TempDir::new().unwrap();
    let store = open_store(&dir, 4);
    let scope = unique_scope();

    // First insert a row.
    store
        .replace_document(
            &scope,
            "file.rs",
            vec![DocumentRow {
                scope: scope.clone(),
                path: "file.rs".to_string(),
                chunk_idx: 0,
                mime_type: "text/rust".to_string(),
                text: "content".to_string(),
                byte_start: 0,
                byte_end: 7,
                embedding: vec![1.0, 0.0, 0.0, 0.0],
            }],
        )
        .unwrap();

    // Then replace with empty rows — should delete the existing row.
    store
        .replace_document(&scope, "file.rs", vec![])
        .expect("empty replace should succeed");

    let hits = store
        .search_documents(&scope, vec![1.0, 0.0, 0.0, 0.0], 10, None)
        .unwrap();
    let our_hits: Vec<_> = hits.into_iter().filter(|h| h.path == "file.rs").collect();
    assert!(our_hits.is_empty(), "empty replace should delete existing rows");
}

#[test]
fn test_store_metadata() {
    let dir = TempDir::new().unwrap();
    let store = open_store(&dir, 384);

    assert_eq!(store.dim(), 384);
    assert_eq!(store.embedding_model(), "balanced");
    assert!(store.dir().exists(), "dir should exist after open");
}
