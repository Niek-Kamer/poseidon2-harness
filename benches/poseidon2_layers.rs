//! Criterion benches for the three Poseidon2 dual_w8 layer fns, per tree,
//! measured in CPU cycles via perf_event_open. Six benches total
//! (3 fns × 2 trees), grouped per fn so baseline and h1 sit side-by-side
//! in the criterion comparison report.

#[cfg(not(all(feature = "pmu", target_os = "linux", target_arch = "aarch64")))]
fn main() {
    eprintln!("poseidon2_layers bench: needs feature `pmu` + Linux + aarch64.");
}

#[cfg(all(feature = "pmu", target_os = "linux", target_arch = "aarch64"))]
#[path = "../tests/common/mod.rs"]
mod common;

#[cfg(all(feature = "pmu", target_os = "linux", target_arch = "aarch64"))]
mod arch {
    use std::hint::black_box;

    use criterion::measurement::{Measurement, ValueFormatter};
    use criterion::{Criterion, Throughput};
    use poseidon2_harness::cycle_counter::CycleCounter;
    use rand::rngs::SmallRng;
    use rand::{RngExt, SeedableRng};

    use super::common::{PARTIAL_ROUNDS_W8, RawConstants, gen_raw_constants};

    const P: u64 = 0xFFFF_FFFF_0000_0001;
    const SEED: u64 = 0x00C0_FFEE;
    const STATE_SEED: u64 = 0x5EED_5EED_5EED_5EED;

    // -------- Cycle measurement -----------------------------------------

    pub struct CycleMeasurement;

    impl Measurement for CycleMeasurement {
        type Intermediate = CycleCounter;
        type Value = f64;

        fn start(&self) -> CycleCounter {
            let mut c = CycleCounter::open().expect(
                "perf_event_open(CPU_CYCLES) failed; \
                 needs kernel.perf_event_paranoid <= 1 (or root).",
            );
            c.start().expect("perf start");
            c
        }
        fn end(&self, mut c: CycleCounter) -> f64 {
            c.stop().expect("perf stop").cycles as f64
        }
        fn add(&self, v1: &f64, v2: &f64) -> f64 {
            v1 + v2
        }
        fn zero(&self) -> f64 {
            0.0
        }
        fn to_f64(&self, value: &f64) -> f64 {
            *value
        }
        fn formatter(&self) -> &dyn ValueFormatter {
            &CycleFormatter
        }
    }

    struct CycleFormatter;
    impl ValueFormatter for CycleFormatter {
        fn format_value(&self, value: f64) -> String {
            format_cycles(value)
        }
        fn format_throughput(&self, _t: &Throughput, value: f64) -> String {
            format_cycles(value)
        }
        fn scale_values(&self, typical: f64, values: &mut [f64]) -> &'static str {
            scale(typical, values)
        }
        fn scale_throughputs(
            &self,
            typical: f64,
            _t: &Throughput,
            values: &mut [f64],
        ) -> &'static str {
            scale(typical, values)
        }
        fn scale_for_machines(&self, _values: &mut [f64]) -> &'static str {
            "cycles"
        }
    }

    fn format_cycles(value: f64) -> String {
        if value >= 1e9 {
            format!("{:.3} Gc", value / 1e9)
        } else if value >= 1e6 {
            format!("{:.3} Mc", value / 1e6)
        } else if value >= 1e3 {
            format!("{:.3} kc", value / 1e3)
        } else {
            format!("{:.0} c", value)
        }
    }

    fn scale(typical: f64, values: &mut [f64]) -> &'static str {
        let (factor, unit) = if typical >= 1e9 {
            (1e-9, "Gc")
        } else if typical >= 1e6 {
            (1e-6, "Mc")
        } else if typical >= 1e3 {
            (1e-3, "kc")
        } else {
            (1.0, "c")
        };
        for v in values.iter_mut() {
            *v *= factor;
        }
        unit
    }

    // -------- State helpers ---------------------------------------------

    fn rand_canonical_lane(rng: &mut SmallRng) -> u64 {
        loop {
            let v: u64 = rng.random();
            if v < P {
                return v;
            }
        }
    }

    // -------- Per-tree bench fns ----------------------------------------

    macro_rules! bench_internal_for {
        (
            $bench_name:ident,
            $tree_label:literal,
            $g:ident, $f:ident, $p2:ident
        ) => {
            fn $bench_name(group: &mut criterion::BenchmarkGroup<CycleMeasurement>) {
                use $f::PrimeField64 as _;
                use $g::{Goldilocks, PackedGoldilocksNeon, Poseidon2InternalLayerGoldilocksAsm};
                use $p2::{InternalLayer, InternalLayerConstructor};
                let _ = Goldilocks::new(0).as_canonical_u64();

                let raw: RawConstants<8> = gen_raw_constants(SEED, PARTIAL_ROUNDS_W8);
                let internal_g: Vec<Goldilocks> =
                    raw.internal.iter().map(|&v| Goldilocks::new(v)).collect();
                let layer = <Poseidon2InternalLayerGoldilocksAsm as InternalLayerConstructor<
                    Goldilocks,
                >>::new_from_constants(internal_g);

                let mut state: [PackedGoldilocksNeon; 8] = {
                    let mut rng = SmallRng::seed_from_u64(STATE_SEED);
                    core::array::from_fn(|_| {
                        let a = rand_canonical_lane(&mut rng);
                        let b = rand_canonical_lane(&mut rng);
                        PackedGoldilocksNeon([Goldilocks::new(a), Goldilocks::new(b)])
                    })
                };

                group.bench_function($tree_label, |b| {
                    b.iter(|| {
                        <Poseidon2InternalLayerGoldilocksAsm as InternalLayer<
                            PackedGoldilocksNeon,
                            8,
                            7,
                        >>::permute_state(&layer, &mut state);
                        black_box(&state);
                    });
                });
            }
        };
    }

    macro_rules! bench_external_for {
        (
            $bench_name:ident,
            $tree_label:literal,
            $g:ident, $f:ident, $p2:ident,
            $method:ident
        ) => {
            fn $bench_name(group: &mut criterion::BenchmarkGroup<CycleMeasurement>) {
                use $f::PrimeField64 as _;
                use $g::{Goldilocks, PackedGoldilocksNeon, Poseidon2ExternalLayerGoldilocksAsm};
                use $p2::{ExternalLayer, ExternalLayerConstants, ExternalLayerConstructor};
                let _ = Goldilocks::new(0).as_canonical_u64();

                let raw: RawConstants<8> = gen_raw_constants(SEED, PARTIAL_ROUNDS_W8);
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
                let layer = <Poseidon2ExternalLayerGoldilocksAsm<8> as ExternalLayerConstructor<
                    Goldilocks,
                    8,
                >>::new_from_constants(consts);

                let mut state: [PackedGoldilocksNeon; 8] = {
                    let mut rng = SmallRng::seed_from_u64(STATE_SEED);
                    core::array::from_fn(|_| {
                        let a = rand_canonical_lane(&mut rng);
                        let b = rand_canonical_lane(&mut rng);
                        PackedGoldilocksNeon([Goldilocks::new(a), Goldilocks::new(b)])
                    })
                };

                group.bench_function($tree_label, |b| {
                    b.iter(|| {
                        <Poseidon2ExternalLayerGoldilocksAsm<8> as ExternalLayer<
                            PackedGoldilocksNeon,
                            8,
                            7,
                        >>::$method(&layer, &mut state);
                        black_box(&state);
                    });
                });
            }
        };
    }

    bench_internal_for!(
        bench_internal_baseline,
        "baseline",
        p3_goldilocks_baseline,
        p3_field_baseline,
        p3_poseidon2_baseline
    );
    bench_internal_for!(
        bench_internal_h1,
        "h1",
        p3_goldilocks_h1,
        p3_field_h1,
        p3_poseidon2_h1
    );
    bench_external_for!(
        bench_ext_initial_baseline,
        "baseline",
        p3_goldilocks_baseline,
        p3_field_baseline,
        p3_poseidon2_baseline,
        permute_state_initial
    );
    bench_external_for!(
        bench_ext_initial_h1,
        "h1",
        p3_goldilocks_h1,
        p3_field_h1,
        p3_poseidon2_h1,
        permute_state_initial
    );
    bench_external_for!(
        bench_ext_terminal_baseline,
        "baseline",
        p3_goldilocks_baseline,
        p3_field_baseline,
        p3_poseidon2_baseline,
        permute_state_terminal
    );
    bench_external_for!(
        bench_ext_terminal_h1,
        "h1",
        p3_goldilocks_h1,
        p3_field_h1,
        p3_poseidon2_h1,
        permute_state_terminal
    );

    // -------- Criterion entry points ------------------------------------

    fn bench_internal(c: &mut Criterion<CycleMeasurement>) {
        let mut group = c.benchmark_group("internal_permute_split_dual_w8");
        bench_internal_baseline(&mut group);
        bench_internal_h1(&mut group);
        group.finish();
    }
    fn bench_external_initial(c: &mut Criterion<CycleMeasurement>) {
        let mut group = c.benchmark_group("external_initial_permute_dual_w8");
        bench_ext_initial_baseline(&mut group);
        bench_ext_initial_h1(&mut group);
        group.finish();
    }
    fn bench_external_terminal(c: &mut Criterion<CycleMeasurement>) {
        let mut group = c.benchmark_group("external_terminal_permute_dual_w8");
        bench_ext_terminal_baseline(&mut group);
        bench_ext_terminal_h1(&mut group);
        group.finish();
    }

    fn cycles() -> Criterion<CycleMeasurement> {
        Criterion::default().with_measurement(CycleMeasurement)
    }

    /// Can't use `criterion_main!`: it generates a private `fn main()`
    /// inside `mod arch` that the file-level `fn main()` can't reach.
    pub fn run_benches() {
        let mut c = cycles().configure_from_args();
        bench_internal(&mut c);
        bench_external_initial(&mut c);
        bench_external_terminal(&mut c);
        c.final_summary();
    }
}

#[cfg(all(feature = "pmu", target_os = "linux", target_arch = "aarch64"))]
fn main() {
    arch::run_benches()
}
