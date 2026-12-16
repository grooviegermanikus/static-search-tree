//! Single-threaded benchmark of the S-tree and its partitioned variants, with binary search as baseline.
//! Prints `size_bytes,index,params,scheme,index_bytes,layers,ns_per_query` as CSV.

use clap::Parser;
use static_search_tree::{
    SearchIndex, SearchScheme, batched,
    binary_search::SortedVec,
    full,
    partitioned_s_tree::{
        PartitionedSTree16, PartitionedSTree16C, PartitionedSTree16L, PartitionedSTree16M,
        PartitionedSTree16O,
    },
    s_tree::{STree, STree15, STree16},
    util::{bench_scheme, gen_queries, gen_vals},
};

#[derive(Parser)]
struct Args {
    /// log2 of the smallest input size in bytes.
    #[clap(short, long, default_value_t = 10)]
    from: usize,
    /// log2 of the largest input size in bytes.
    #[clap(short, long, default_value_t = 28)]
    to: usize,
    /// Number of queries, rounded up to a multiple of 128.
    #[clap(short, long, default_value_t = 1_000_000)]
    queries: usize,
    /// Timed repetitions per scheme; the fastest is reported.
    #[clap(long, default_value_t = 3)]
    runs: usize,
    /// Prefix lengths in bits for the partitioned trees.
    #[clap(long, value_delimiter = ',', default_value = "4,8,12,16,20")]
    bits: Vec<usize>,
}

type Scheme<'a, I> = (&'a str, &'a dyn SearchScheme<I>);

/// Schemes that work on every STree layout and for both B=15 and B=16.
fn schemes<const B: usize>() -> Vec<(&'static str, Box<dyn SearchScheme<STree<B, 16>>>)> {
    vec![
        ("search", Box::new(STree::search)),
        ("batch<128>", Box::new(batched(STree::batch::<128>))),
        (
            "batch_prefetch<128>",
            Box::new(batched(STree::batch_prefetch::<128>)),
        ),
        (
            "batch_splat<128>",
            Box::new(batched(STree::batch_splat::<128>)),
        ),
        ("batch_ptr<128>", Box::new(batched(STree::batch_ptr::<128>))),
        (
            "batch_byte_ptr<128>",
            Box::new(batched(STree::batch_byte_ptr::<128>)),
        ),
        (
            "batch_final<128>",
            Box::new(batched(STree::batch_final::<128>)),
        ),
        (
            "batch_skip_prefetch_1<128>",
            Box::new(batched(STree::batch_skip_prefetch::<128, 1>)),
        ),
        (
            "batch_skip_prefetch_2<128>",
            Box::new(batched(STree::batch_skip_prefetch::<128, 2>)),
        ),
        (
            "batch_interleave_last<64;2>",
            Box::new(full(STree::batch_interleave_last::<64, 2>)),
        ),
        (
            "batch_interleave_all_128",
            Box::new(full(STree::batch_interleave_all_128)),
        ),
    ]
}

struct Bench<'a> {
    size: usize,
    qs: &'a [u32],
    runs: usize,
}

impl Bench<'_> {
    fn run<I: SearchIndex>(&self, name: &str, params: &str, index: &I, exps: &[Scheme<I>]) {
        for &(scheme_name, scheme) in exps {
            // Warm up, and skip schemes that return nothing for this tree height.
            if scheme.query(index, self.qs).len() != self.qs.len() {
                continue;
            }
            let ns = (0..self.runs)
                .map(|_| bench_scheme(index, scheme, self.qs))
                .fold(f64::INFINITY, f64::min);
            let (size, bytes, layers) = (self.size, index.size(), index.layers());
            println!("{size},{name},{params},{scheme_name},{bytes},{layers},{ns:.3}");
        }
    }

    /// Partitioned trees are skipped when their space overhead is too large.
    fn run_part<I: SearchIndex>(&self, name: &str, b: usize, index: Option<I>, exps: &[Scheme<I>]) {
        if let Some(index) = index {
            self.run(name, &format!("b={b}"), &index, exps);
        }
    }
}

fn main() {
    let args = Args::parse();
    let qs = gen_queries(args.queries.next_multiple_of(128));
    let all16 = schemes::<16>();
    let all16: Vec<Scheme<_>> = all16.iter().map(|(n, s)| (*n, s.as_ref())).collect();
    let all15 = schemes::<15>();
    let all15: Vec<Scheme<_>> = all15.iter().map(|(n, s)| (*n, s.as_ref())).collect();
    // The two fastest schemes (batch_final, batch_interleave_all), used to compare layouts.
    let best16 = [all16[6], all16[10]];
    let best15 = [all15[6], all15[10]];

    println!("size_bytes,index,params,scheme,index_bytes,layers,ns_per_query");
    for size in (args.from..=args.to).map(|b| 1usize << b) {
        let vals = gen_vals(size, true);
        let bench = Bench {
            size,
            qs: &qs,
            runs: args.runs,
        };

        // Baseline: plain binary search on the sorted array, one query at a time.
        let baseline: [Scheme<SortedVec>; 2] = [
            ("binary_search_std", &SortedVec::binary_search_std),
            ("binary_search", &SortedVec::binary_search),
        ];
        bench.run("SortedVec", "", &SortedVec::new(&vals), &baseline);

        bench.run("STree16", "", &STree16::new(&vals), &all16);
        let left_max = STree16::new_params(&vals, true, false, false);
        bench.run("STree16", "LeftMax", &left_max, &best16);
        let reverse = STree16::new_params(&vals, true, true, false);
        bench.run("STree16", "LeftMax+Reverse", &reverse, &best16);
        let full_layout = STree16::new_params(&vals, true, false, true);
        bench.run("STree16", "LeftMax+Full", &full_layout, &best16);
        // Only valid on the full layout.
        let final_full = batched(STree16::batch_final_full::<128>);
        bench.run(
            "STree16",
            "LeftMax+Full",
            &full_layout,
            &[("batch_final_full<128>", &final_full)],
        );
        let b15 = STree15::new_params(&vals, true, false, false);
        bench.run("STree15", "LeftMax", &b15, &best15);

        for &b in &args.bits {
            type S = PartitionedSTree16;
            let exps: [Scheme<S>; 2] = [
                ("search<128>", &batched(S::search::<128, false>)),
                ("search_prefetch<128>", &batched(S::search::<128, true>)),
            ];
            bench.run_part("Partitioned16/Simple", b, S::try_new(&vals, b), &exps);

            type C = PartitionedSTree16C;
            let exps: [Scheme<C>; 2] = [
                ("search<128>", &batched(C::search::<128, false>)),
                ("search_prefetch<128>", &batched(C::search::<128, true>)),
            ];
            bench.run_part("Partitioned16/Compact", b, C::try_new(&vals, b), &exps);

            type L = PartitionedSTree16L;
            let exps: [Scheme<L>; 1] = [("search<128>", &batched(L::search::<128, false>))];
            bench.run_part("Partitioned16/L1", b, L::try_new(&vals, b), &exps);

            type O = PartitionedSTree16O;
            let exps: [Scheme<O>; 1] = [("search<128>", &batched(O::search::<128, false>))];
            bench.run_part("Partitioned16/Overlapping", b, O::try_new(&vals, b), &exps);

            type M = PartitionedSTree16M;
            let exps: [Scheme<M>; 2] = [
                ("search_prefetch<128>", &batched(M::search::<128, true>)),
                ("search_interleave_128", &full(M::search_interleave_128)),
            ];
            bench.run_part("Partitioned16/Map", b, M::try_new(&vals, b), &exps);
        }
    }
}
