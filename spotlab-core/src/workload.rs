//! Workload-side core types: [`Release`] and its block identities [`BlockPath`].
//!
//! `to_il_request` (schemas §7, §1.4) needs IL types and therefore lives in
//! `spotlab::workload::blocks`; it consumes [`BlockPath::input_ids`] /
//! [`BlockPath::extension_ids`] and [`Release::ns`]. Neither type is `Clone` or serde (§7).

use std::sync::Arc;

use crate::error::CoreError;
use crate::types::{RequestId, Time, UnitId};

/// Per-session prefix trie of the session form (schemas §1.3), shared by all releases of a
/// session through an `Arc`.
///
/// Node `n` has parent `parents[n]` (−1 for a root) and source block id `block_ids[n]`. Parents
/// always precede children (`parents[n] < n`), which [`SessionTrie::new`] validates.
#[derive(Debug, PartialEq, Eq)]
pub struct SessionTrie {
    parents: Vec<i32>,
    block_ids: Vec<u64>,
}

impl SessionTrie {
    /// Validates and builds a trie from the file's `block_parents` / `block_ids`.
    pub fn new(parents: Vec<i32>, block_ids: Vec<u64>) -> Result<Self, CoreError> {
        if parents.len() != block_ids.len() {
            return Err(CoreError::invalid(
                "block_parents",
                format!(
                    "length {} != block_ids length {}",
                    parents.len(),
                    block_ids.len()
                ),
            ));
        }
        if parents.len() > i32::MAX as usize {
            return Err(CoreError::invalid("block_parents", "too many nodes"));
        }
        for (n, &p) in parents.iter().enumerate() {
            if p < -1 || (p >= 0 && p as usize >= n) {
                return Err(CoreError::invalid(
                    "block_parents",
                    format!("node {n} has parent {p}; parents must precede children"),
                ));
            }
        }
        Ok(SessionTrie { parents, block_ids })
    }

    pub fn len(&self) -> usize {
        self.parents.len()
    }

    pub fn is_empty(&self) -> bool {
        self.parents.is_empty()
    }

    /// Depth of node `n` (a root has depth 1 = path length).
    pub fn depth(&self, n: u32) -> usize {
        let mut d = 0;
        let mut cur = n as i32;
        while cur >= 0 {
            d += 1;
            cur = self.parents[cur as usize];
        }
        d
    }

    /// Source block ids on the path root → `leaf`, appended to `out`.
    pub fn path_ids_into(&self, leaf: u32, out: &mut Vec<u64>) {
        let start = out.len();
        let mut cur = leaf as i32;
        while cur >= 0 {
            out.push(self.block_ids[cur as usize]);
            cur = self.parents[cur as usize];
        }
        out[start..].reverse();
    }
}

/// Block identities of a release, at the source block size `b_in`.
///
/// Opaque to consumers other than the workload module: the request form holds an
/// `Arc<[u64]>` of source ids; the session form holds an `Arc` to the session trie plus the
/// request's `leaf_block` and optional `ext_leaf_block`. Hashing to IL block hashes is lazy
/// (§1.4 "Laziness").
#[derive(Debug)]
pub struct BlockPath {
    repr: Repr,
    b_in: u32,
}

#[derive(Debug)]
enum Repr {
    Request(Arc<[u64]>),
    Session {
        trie: Arc<SessionTrie>,
        leaf: Option<u32>,
        ext_leaf: Option<u32>,
    },
}

impl BlockPath {
    /// Request form: `blocks` of §1.2.
    pub fn request(blocks: Arc<[u64]>, b_in: u32) -> Self {
        BlockPath {
            repr: Repr::Request(blocks),
            b_in,
        }
    }

    /// Session form: path root → `leaf` (None = no input blocks), optional extension leaf.
    pub fn session(
        trie: Arc<SessionTrie>,
        leaf: Option<u32>,
        ext_leaf: Option<u32>,
        b_in: u32,
    ) -> Result<Self, CoreError> {
        for (what, n) in [("leaf_block", leaf), ("ext_leaf_block", ext_leaf)] {
            if let Some(n) = n {
                if n as usize >= trie.len() {
                    return Err(CoreError::invalid(
                        what,
                        format!("node {n} out of range ({} nodes)", trie.len()),
                    ));
                }
            }
        }
        Ok(BlockPath {
            repr: Repr::Session {
                trie,
                leaf,
                ext_leaf,
            },
            b_in,
        })
    }

    /// Source block size.
    pub fn b_in(&self) -> u32 {
        self.b_in
    }

    /// Source ids of the input blocks (root → leaf).
    pub fn input_ids(&self) -> Vec<u64> {
        match &self.repr {
            Repr::Request(ids) => ids.to_vec(),
            Repr::Session { trie, leaf, .. } => {
                let mut out = Vec::new();
                if let Some(l) = leaf {
                    trie.path_ids_into(*l, &mut out);
                }
                out
            }
        }
    }

    /// Source ids of the `ext_leaf_block` extension (nodes on the path to `ext_leaf` deeper than
    /// the input path). Empty for the request form or when absent. The caller ignores them when
    /// `input_tokens % b_kv != 0` (§1.3).
    pub fn extension_ids(&self) -> Vec<u64> {
        match &self.repr {
            Repr::Request(_) | Repr::Session { ext_leaf: None, .. } => Vec::new(),
            Repr::Session {
                trie,
                leaf,
                ext_leaf: Some(e),
            } => {
                let mut full = Vec::new();
                trie.path_ids_into(*e, &mut full);
                let n_in = leaf.map_or(0, |l| trie.depth(l));
                if full.len() > n_in {
                    full.split_off(n_in)
                } else {
                    Vec::new()
                }
            }
        }
    }
}

/// A request released by a workload source (schemas §7).
#[derive(Debug)]
pub struct Release {
    pub id: RequestId,
    pub unit: UnitId,
    pub thread: Option<String>,
    pub t: Time,
    pub input_tokens: u32,
    pub output_tokens: u32,
    pub model: Option<String>,
    pub streaming: bool,
    pub blocks: BlockPath,
    /// Hash namespace (§1.4).
    pub ns: u64,
    /// Arrived inside the counted window.
    pub counted: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trie_paths_and_extension() {
        // 0 -> 1 -> 2 -> 3 -> 4 ; 1 -> 5
        let trie = Arc::new(
            SessionTrie::new(vec![-1, 0, 1, 2, 3, 1], vec![10, 11, 12, 13, 14, 15]).unwrap(),
        );
        let bp = BlockPath::session(trie.clone(), Some(3), Some(4), 16).unwrap();
        assert_eq!(bp.input_ids(), vec![10, 11, 12, 13]);
        assert_eq!(bp.extension_ids(), vec![14]);
        let bp = BlockPath::session(trie.clone(), Some(5), None, 16).unwrap();
        assert_eq!(bp.input_ids(), vec![10, 11, 15]);
        assert!(bp.extension_ids().is_empty());
        assert!(SessionTrie::new(vec![-1, 2, 0], vec![0, 1, 2]).is_err());
        assert!(BlockPath::session(trie, Some(9), None, 16).is_err());
        let rq = BlockPath::request(Arc::from(vec![1u64, 2, 3]), 512);
        assert_eq!(rq.input_ids(), vec![1, 2, 3]);
        assert_eq!(rq.b_in(), 512);
    }
}
