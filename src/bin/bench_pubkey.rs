//! Single-threaded lookup benchmark for sorted 32-byte keys (e.g. Solana pubkeys).
//! Prints `size_bytes,keys,workload,scheme,extra_bytes,ns_per_query` as CSV.

use clap::Parser;
use fst::{IntoStreamer, Streamer};
use rand::Rng;
use static_search_tree::prefix_index::{Key, PrefixIndex};
use std::{collections::HashSet, hint::black_box, time::Instant};

#[derive(Parser)]
struct Args {
    /// log2 of the smallest key-array size in bytes.
    #[clap(short, long, default_value_t = 10)]
    from: usize,
    /// log2 of the largest key-array size in bytes.
    #[clap(short, long, default_value_t = 28)]
    to: usize,
    /// Number of queries, rounded up to a multiple of 128.
    #[clap(short, long, default_value_t = 1_000_000)]
    queries: usize,
    /// Timed repetitions per scheme; the fastest is reported.
    #[clap(long, default_value_t = 3)]
    runs: usize,
}

/// Fastest of `runs` executions, in nanoseconds per query. `f` returns a checksum.
fn time(runs: usize, queries: usize, f: impl Fn() -> usize) -> f64 {
    (0..runs)
        .map(|_| {
            let start = Instant::now();
            black_box(f());
            start.elapsed().as_nanos() as f64 / queries as f64
        })
        .fold(f64::INFINITY, f64::min)
}

fn main() {
    let args = Args::parse();
    let mut rng = rand::thread_rng();
    let queries = args.queries.next_multiple_of(128);

    println!("size_bytes,keys,workload,scheme,extra_bytes,ns_per_query");
    for size in (args.from..=args.to).map(|b| 1usize << b) {
        let n = size / size_of::<Key>();
        let mut keys: Vec<Key> = (0..n).map(|_| rng.r#gen()).collect();
        keys.sort_unstable();
        let index = PrefixIndex::new(&keys);
        let set: HashSet<Key> = keys.iter().copied().collect();
        // Approximate: one key plus one control byte per bucket; capacity is 7/8 of the buckets.
        let buckets = (set.capacity() * 8 / 7).next_power_of_two();
        let set_bytes = buckets * (size_of::<Key>() + 1);

        // Key -> rank, so a range query answers "first key >= q" like the other schemes.
        let fst = fst::Map::from_iter(keys.iter().zip(0u64..)).unwrap();
        let fst_rank = |q: &Key| {
            let mut stream = fst.range().ge(q).into_stream();
            stream.next().map_or(n, |(_, rank)| rank as usize)
        };

        let hits: Vec<Key> = (0..queries).map(|_| keys[rng.gen_range(0..n)]).collect();
        let misses: Vec<Key> = (0..queries).map(|_| rng.r#gen()).collect();

        for (workload, qs) in [("hit", &hits), ("miss", &misses)] {
            let report = |scheme: &str, extra: usize, ns: f64| {
                println!("{size},{n},{workload},{scheme},{extra},{ns:.3}");
            };
            let ns = time(args.runs, queries, || {
                qs.iter().map(|q| keys.partition_point(|key| key < q)).sum()
            });
            report("std binary search", 0, ns);
            let expected: usize = qs.iter().map(|q| keys.partition_point(|key| key < q)).sum();

            let ns = time(args.runs, queries, || {
                let chunks = qs.as_chunks::<1>().0;
                chunks.iter().map(|c| index.lower_bound(c)[0]).sum()
            });
            report("PrefixIndex one at a time", index.size(), ns);

            let ns = time(args.runs, queries, || {
                let chunks = qs.as_chunks::<128>().0;
                chunks
                    .iter()
                    .map(|c| index.lower_bound(c).iter().sum::<usize>())
                    .sum()
            });
            report("PrefixIndex batch<128>", index.size(), ns);

            // Membership only: a hash set cannot answer "first key >= q".
            let ns = time(args.runs, queries, || {
                qs.iter().filter(|q| set.contains(*q)).count()
            });
            report("std HashSet contains", set_bytes, ns);

            // The fst holds the keys itself, so its extra space is its size minus the key array.
            let fst_extra = fst
                .as_fst()
                .size()
                .saturating_sub(size_of_val(keys.as_slice()));
            assert_eq!(qs.iter().map(fst_rank).sum::<usize>(), expected);
            let ns = time(args.runs, queries, || qs.iter().map(fst_rank).sum());
            report("fst range (lower bound)", fst_extra, ns);

            let ns = time(args.runs, queries, || {
                qs.iter().filter(|q| fst.contains_key(q)).count()
            });
            report("fst contains", fst_extra, ns);
        }
    }
}
