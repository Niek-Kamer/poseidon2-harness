//! Minimal cycle / instruction microbench for the three Poseidon2 dual_w8
//! layer fns, per tree. Runs outside criterion; JSON output suitable for
//! CI regression checks.
//!
//! Reported numbers are per-call (sample / batch). The bench goes through
//! the production path: `InternalLayer::permute_state` and
//! `ExternalLayer::permute_state_{initial,terminal}` on the
//! `(PackedGoldilocksNeon, 8)` impls.

#[cfg(not(all(feature = "pmu", target_os = "linux", target_arch = "aarch64")))]
fn main() -> std::process::ExitCode {
    eprintln!("cycle_bench: needs feature `pmu` + Linux + aarch64.");
    std::process::ExitCode::from(2)
}

#[cfg(all(feature = "pmu", target_os = "linux", target_arch = "aarch64"))]
#[path = "../../tests/common/mod.rs"]
mod common;

#[cfg(all(feature = "pmu", target_os = "linux", target_arch = "aarch64"))]
mod arch {
    use std::env;
    use std::hint::black_box;
    use std::process::ExitCode;

    use poseidon2_harness::cycle_counter::{CycleCounter, Sample};
    use rand::rngs::SmallRng;
    use rand::{RngExt, SeedableRng};

    use super::common::{HALF_FULL_ROUNDS, PARTIAL_ROUNDS_W8, RawConstants, gen_raw_constants};

    const P: u64 = 0xFFFF_FFFF_0000_0001;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Function {
        Internal,
        ExtInitial,
        ExtTerminal,
    }

    impl Function {
        fn parse(s: &str) -> Option<Self> {
            match s {
                "internal" => Some(Self::Internal),
                "external_initial" | "ext_initial" => Some(Self::ExtInitial),
                "external_terminal" | "ext_terminal" => Some(Self::ExtTerminal),
                _ => None,
            }
        }
        fn label(self) -> &'static str {
            match self {
                Self::Internal => "internal_permute_split_dual_w8",
                Self::ExtInitial => "external_initial_permute_dual_w8",
                Self::ExtTerminal => "external_terminal_permute_dual_w8",
            }
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Tree {
        Baseline,
        H1,
        Both,
    }

    impl Tree {
        fn parse(s: &str) -> Option<Self> {
            match s {
                "baseline" | "base" => Some(Self::Baseline),
                "h1" => Some(Self::H1),
                "both" => Some(Self::Both),
                _ => None,
            }
        }
    }

    pub struct Args {
        pub function: Function,
        pub tree: Tree,
        pub runs: usize,
        pub warmup: usize,
        pub batch: usize,
        pub seed: u64,
        pub json: bool,
    }

    pub fn parse_args() -> Result<Args, String> {
        let mut function: Option<Function> = None;
        let mut tree: Option<Tree> = None;
        let mut runs = 200usize;
        let mut warmup = 20usize;
        let mut batch = 64usize;
        let mut seed: u64 = 0x00C0_FFEE;
        let mut json = false;

        let argv: Vec<String> = env::args().skip(1).collect();
        let mut i = 0;
        while i < argv.len() {
            let arg = argv[i].clone();
            match arg.as_str() {
                "--fn" => {
                    i += 1;
                    let v = argv.get(i).cloned().ok_or("flag --fn requires a value")?;
                    function = Some(Function::parse(&v).ok_or_else(|| {
                        format!(
                            "unknown --fn {v}; want internal|external_initial|external_terminal"
                        )
                    })?);
                }
                "--tree" => {
                    i += 1;
                    let v = argv.get(i).cloned().ok_or("flag --tree requires a value")?;
                    tree = Some(
                        Tree::parse(&v)
                            .ok_or_else(|| format!("unknown --tree {v}; want baseline|h1|both"))?,
                    );
                }
                "--runs" => {
                    i += 1;
                    let v = argv.get(i).cloned().ok_or("flag --runs requires a value")?;
                    runs = v.parse().map_err(|e| format!("--runs: {e}"))?;
                }
                "--warmup" => {
                    i += 1;
                    let v = argv
                        .get(i)
                        .cloned()
                        .ok_or("flag --warmup requires a value")?;
                    warmup = v.parse().map_err(|e| format!("--warmup: {e}"))?;
                }
                "--batch" => {
                    i += 1;
                    let v = argv
                        .get(i)
                        .cloned()
                        .ok_or("flag --batch requires a value")?;
                    batch = v.parse().map_err(|e| format!("--batch: {e}"))?;
                }
                "--seed" => {
                    i += 1;
                    let v = argv.get(i).cloned().ok_or("flag --seed requires a value")?;
                    let stripped = v.strip_prefix("0x").unwrap_or(&v);
                    seed = u64::from_str_radix(stripped, 16)
                        .or_else(|_| v.parse::<u64>())
                        .map_err(|e| format!("--seed: {e}"))?;
                }
                "--json" => json = true,
                "-h" | "--help" => {
                    print_usage();
                    std::process::exit(0);
                }
                other => return Err(format!("unknown arg {other}")),
            }
            i += 1;
        }
        if batch == 0 {
            return Err("--batch must be > 0".into());
        }
        Ok(Args {
            function: function.ok_or("--fn is required")?,
            tree: tree.ok_or("--tree is required")?,
            runs,
            warmup,
            batch,
            seed,
            json,
        })
    }

    fn print_usage() {
        eprintln!(
            "cycle_bench --fn <internal|external_initial|external_terminal>\n            \
             --tree <baseline|h1|both> [--runs N=200] [--warmup N=20] [--batch K=64]\n            \
             [--seed HEX=0xC0FFEE] [--json]"
        );
    }

    #[derive(Clone, Copy, Debug)]
    pub struct Stats {
        pub median_cycles_per_iter: f64,
        pub mad_cycles_per_iter: f64,
        pub median_instr_per_iter: f64,
        pub median_ipc: f64,
        pub runs: usize,
    }

    fn stats_from_samples(samples: &[Sample], batch: usize) -> Stats {
        let cycles: Vec<f64> = samples
            .iter()
            .map(|s| s.cycles as f64 / batch as f64)
            .collect();
        let instrs: Vec<f64> = samples
            .iter()
            .map(|s| s.instructions as f64 / batch as f64)
            .collect();
        let median_c = median(&cycles);
        let mad_c = mad(&cycles, median_c);
        let median_i = median(&instrs);
        let ipcs: Vec<f64> = samples.iter().map(|s| s.ipc()).collect();
        let median_ipc = median(&ipcs);
        Stats {
            median_cycles_per_iter: median_c,
            mad_cycles_per_iter: mad_c,
            median_instr_per_iter: median_i,
            median_ipc,
            runs: samples.len(),
        }
    }

    fn median(xs: &[f64]) -> f64 {
        let mut v: Vec<f64> = xs.to_vec();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let n = v.len();
        if n == 0 {
            0.0
        } else if n % 2 == 1 {
            v[n / 2]
        } else {
            (v[n / 2 - 1] + v[n / 2]) / 2.0
        }
    }

    fn mad(xs: &[f64], m: f64) -> f64 {
        let abs: Vec<f64> = xs.iter().map(|x| (x - m).abs()).collect();
        median(&abs)
    }

    fn rand_canonical_lane(rng: &mut SmallRng) -> u64 {
        loop {
            let v: u64 = rng.random();
            if v < P {
                return v;
            }
        }
    }

    /// Closures hide the tree-specific types so this fn compiles once.
    #[inline(never)]
    fn run_loop<P, FBuild, FStep>(
        runs: usize,
        warmup: usize,
        batch: usize,
        seed: u64,
        build: FBuild,
        mut step: FStep,
    ) -> Vec<Sample>
    where
        FBuild: Fn(u64) -> [P; 8],
        FStep: FnMut(&mut [P; 8]),
    {
        let mut counter = match CycleCounter::open() {
            Ok(c) => c,
            Err(e) => {
                eprintln!(
                    "perf_event_open failed: {e}\n\
                     hint: needs kernel.perf_event_paranoid <= 1 (or root) for CPU_CYCLES."
                );
                std::process::exit(3);
            }
        };
        let total = warmup + runs;
        let mut samples = Vec::with_capacity(runs);
        for r in 0..total {
            let mut state = build(seed);
            counter.start().expect("perf start");
            for _ in 0..batch {
                step(black_box(&mut state));
                black_box(&state);
            }
            let s = counter.stop().expect("perf stop");
            if r >= warmup {
                samples.push(s);
            }
        }
        samples
    }

    macro_rules! tree_workload {
        ($g:ident, $f:ident, $p2:ident) => {{
            use $f::PrimeField64 as _;
            use $g::{
                Goldilocks, PackedGoldilocksNeon, Poseidon2ExternalLayerGoldilocksAsm,
                Poseidon2InternalLayerGoldilocksAsm,
            };
            use $p2::{
                ExternalLayer, ExternalLayerConstants, ExternalLayerConstructor, InternalLayer,
                InternalLayerConstructor,
            };
            let _ = Goldilocks::new(0).as_canonical_u64();

            let build_state = |seed: u64| -> [PackedGoldilocksNeon; 8] {
                let mut rng =
                    SmallRng::seed_from_u64(seed.wrapping_add(0xA5A5_5A5A_A5A5_5A5A));
                core::array::from_fn(|_| {
                    let a = rand_canonical_lane(&mut rng);
                    let b = rand_canonical_lane(&mut rng);
                    PackedGoldilocksNeon([Goldilocks::new(a), Goldilocks::new(b)])
                })
            };

            let internal_layer = |raw: &RawConstants<8>| -> Poseidon2InternalLayerGoldilocksAsm {
                let internal_g: Vec<Goldilocks> =
                    raw.internal.iter().map(|&v| Goldilocks::new(v)).collect();
                <Poseidon2InternalLayerGoldilocksAsm as InternalLayerConstructor<Goldilocks>>::new_from_constants(internal_g)
            };
            let external_layer =
                |raw: &RawConstants<8>| -> Poseidon2ExternalLayerGoldilocksAsm<8> {
                    let init: Vec<[Goldilocks; 8]> = raw
                        .initial
                        .iter()
                        .map(|row| core::array::from_fn(|i| Goldilocks::new(row[i])))
                        .collect();
                    let term: Vec<[Goldilocks; 8]> = raw
                        .terminal
                        .iter()
                        .map(|row| core::array::from_fn(|i| Goldilocks::new(row[i])))
                        .collect();
                    let consts = ExternalLayerConstants::<Goldilocks, 8>::new(init, term);
                    <Poseidon2ExternalLayerGoldilocksAsm<8> as ExternalLayerConstructor<
                        Goldilocks,
                        8,
                    >>::new_from_constants(consts)
                };

            Workload {
                run_internal: Box::new(move |raw, runs, warmup, batch, seed| {
                    let layer = internal_layer(raw);
                    run_loop(runs, warmup, batch, seed, build_state, |state: &mut [PackedGoldilocksNeon; 8]| {
                        <Poseidon2InternalLayerGoldilocksAsm as InternalLayer<
                            PackedGoldilocksNeon,
                            8,
                            7,
                        >>::permute_state(&layer, state);
                    })
                }),
                run_ext_initial: Box::new(move |raw, runs, warmup, batch, seed| {
                    let layer = external_layer(raw);
                    run_loop(runs, warmup, batch, seed, build_state, |state: &mut [PackedGoldilocksNeon; 8]| {
                        <Poseidon2ExternalLayerGoldilocksAsm<8> as ExternalLayer<
                            PackedGoldilocksNeon,
                            8,
                            7,
                        >>::permute_state_initial(&layer, state);
                    })
                }),
                run_ext_terminal: Box::new(move |raw, runs, warmup, batch, seed| {
                    let layer = external_layer(raw);
                    run_loop(runs, warmup, batch, seed, build_state, |state: &mut [PackedGoldilocksNeon; 8]| {
                        <Poseidon2ExternalLayerGoldilocksAsm<8> as ExternalLayer<
                            PackedGoldilocksNeon,
                            8,
                            7,
                        >>::permute_state_terminal(&layer, state);
                    })
                }),
            }
        }};
    }

    type RunFn = Box<dyn Fn(&RawConstants<8>, usize, usize, usize, u64) -> Vec<Sample>>;
    pub struct Workload {
        run_internal: RunFn,
        run_ext_initial: RunFn,
        run_ext_terminal: RunFn,
    }

    impl Workload {
        fn run(
            &self,
            f: Function,
            raw: &RawConstants<8>,
            runs: usize,
            warmup: usize,
            batch: usize,
            seed: u64,
        ) -> Vec<Sample> {
            match f {
                Function::Internal => (self.run_internal)(raw, runs, warmup, batch, seed),
                Function::ExtInitial => (self.run_ext_initial)(raw, runs, warmup, batch, seed),
                Function::ExtTerminal => (self.run_ext_terminal)(raw, runs, warmup, batch, seed),
            }
        }
    }

    fn baseline_workload() -> Workload {
        tree_workload!(
            p3_goldilocks_baseline,
            p3_field_baseline,
            p3_poseidon2_baseline
        )
    }
    fn h1_workload() -> Workload {
        tree_workload!(p3_goldilocks_h1, p3_field_h1, p3_poseidon2_h1)
    }

    pub fn main() -> ExitCode {
        let args = match parse_args() {
            Ok(a) => a,
            Err(e) => {
                eprintln!("error: {e}\n");
                print_usage();
                return ExitCode::from(2);
            }
        };

        let raw = gen_raw_constants::<8>(args.seed, PARTIAL_ROUNDS_W8);
        debug_assert_eq!(raw.initial.len(), HALF_FULL_ROUNDS);
        debug_assert_eq!(raw.terminal.len(), HALF_FULL_ROUNDS);

        if !args.json {
            println!(
                "# fn={} batch={} runs={} warmup={} seed=0x{:X}",
                args.function.label(),
                args.batch,
                args.runs,
                args.warmup,
                args.seed
            );
        }

        let report = |label: &str, stats: Stats| -> Stats {
            if args.json {
                println!(
                    "{{\"fn\":\"{}\",\"tree\":\"{}\",\"runs\":{},\"batch\":{},\
                     \"cycles_per_iter_median\":{:.3},\"cycles_per_iter_mad\":{:.3},\
                     \"instr_per_iter_median\":{:.3},\"ipc_median\":{:.4}}}",
                    args.function.label(),
                    label,
                    stats.runs,
                    args.batch,
                    stats.median_cycles_per_iter,
                    stats.mad_cycles_per_iter,
                    stats.median_instr_per_iter,
                    stats.median_ipc,
                );
            } else {
                println!(
                    "{label:>10} | cycles/call: {:>9.1} ±{:>6.1} (MAD) | instr/call: {:>9.1} | IPC: {:.3} | n={}",
                    stats.median_cycles_per_iter,
                    stats.mad_cycles_per_iter,
                    stats.median_instr_per_iter,
                    stats.median_ipc,
                    stats.runs,
                );
            }
            stats
        };

        match args.tree {
            Tree::Baseline => {
                let s = baseline_workload().run(
                    args.function,
                    &raw,
                    args.runs,
                    args.warmup,
                    args.batch,
                    args.seed,
                );
                report("baseline", stats_from_samples(&s, args.batch));
            }
            Tree::H1 => {
                let s = h1_workload().run(
                    args.function,
                    &raw,
                    args.runs,
                    args.warmup,
                    args.batch,
                    args.seed,
                );
                report("h1", stats_from_samples(&s, args.batch));
            }
            Tree::Both => {
                let s_base = baseline_workload().run(
                    args.function,
                    &raw,
                    args.runs,
                    args.warmup,
                    args.batch,
                    args.seed,
                );
                let stats_base = report("baseline", stats_from_samples(&s_base, args.batch));
                let s_h1 = h1_workload().run(
                    args.function,
                    &raw,
                    args.runs,
                    args.warmup,
                    args.batch,
                    args.seed,
                );
                let stats_h1 = report("h1", stats_from_samples(&s_h1, args.batch));
                if !args.json {
                    let ratio = stats_h1.median_cycles_per_iter / stats_base.median_cycles_per_iter;
                    let delta_pct = (ratio - 1.0) * 100.0;
                    let sign = if delta_pct < 0.0 { "" } else { "+" };
                    println!(
                        "     ratio | h1/baseline = {:.4}  ({}{:.2}% cycles)",
                        ratio, sign, delta_pct
                    );
                }
            }
        }

        ExitCode::SUCCESS
    }
}

#[cfg(all(feature = "pmu", target_os = "linux", target_arch = "aarch64"))]
fn main() -> std::process::ExitCode {
    arch::main()
}
