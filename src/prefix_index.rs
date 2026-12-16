//! Lower bound over sorted 32-byte keys (e.g. Solana pubkeys), using an S-tree on key prefixes.

use std::array::from_fn;

use crate::SearchIndex;
use crate::node::MAX;
use crate::prefetch_index;
use crate::s_tree::STree16;

pub type Key = [u8; 32];

/// Top 31 bits of the key: order-preserving, and within the tree's signed key range.
fn prefix(key: &Key) -> u32 {
    u32::from_be_bytes([key[0], key[1], key[2], key[3]]) >> 1
}

pub struct PrefixIndex<'a> {
    keys: &'a [Key],
    tree: STree16,
}

impl<'a> PrefixIndex<'a> {
    pub fn new(keys: &'a [Key]) -> Self {
        assert!(keys.is_sorted());
        // The tree needs a MAX sentinel as its last value.
        let prefixes: Vec<u32> = keys.iter().map(prefix).chain([MAX]).collect();
        let tree = STree16::new(&prefixes);
        Self { keys, tree }
    }

    /// Bytes used on top of the key array.
    pub fn size(&self) -> usize {
        self.tree.size()
    }

    /// Index of the first key >= each query, or `keys.len()` if there is none.
    // The scan is linear in the number of keys sharing the query's 31-bit prefix.
    pub fn lower_bound<const P: usize>(&self, qs: &[Key; P]) -> [usize; P] {
        let ranks = self.tree.batch_rank(&qs.each_ref().map(prefix));
        for &rank in &ranks {
            prefetch_index(self.keys, rank);
        }
        from_fn(|i| {
            let mut rank = ranks[i];
            while rank < self.keys.len() && self.keys[rank] < qs[i] {
                rank += 1;
            }
            rank
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng, rngs::StdRng};

    // Half of the keys share one prefix, so equal prefixes span many tree nodes.
    #[test]
    fn matches_partition_point() {
        let mut rng = StdRng::seed_from_u64(1);
        for n in [0, 1, 16, 17, 5000] {
            let mut keys: Vec<Key> = (0..n)
                .map(|i| {
                    let mut key: Key = rng.r#gen();
                    if i % 2 == 0 {
                        key[..4].fill(7);
                    }
                    key
                })
                .collect();
            keys.sort_unstable();
            let index = PrefixIndex::new(&keys);

            // Hits, near misses sharing a prefix, random misses, and both extremes.
            let mut qs: Vec<Key> = (0..252)
                .map(|j| match j % 3 {
                    0 if n > 0 => keys[j * 7919 % n],
                    1 => {
                        let mut key: Key = rng.r#gen();
                        key[..4].fill(7);
                        key
                    }
                    _ => rng.r#gen(),
                })
                .collect();
            qs.extend([[0; 32], [0xff; 32], [7; 32], [8; 32]]);

            for chunk in qs.as_chunks::<128>().0 {
                let want = chunk.map(|q| keys.partition_point(|key| *key < q));
                assert_eq!(index.lower_bound(chunk), want, "n={n}");
            }
        }
    }
}
