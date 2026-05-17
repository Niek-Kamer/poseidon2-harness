//! Shared scaffolding for the dual-tree poseidon2 oracles.
//!
//! Per-tree helpers are duplicated under `base` and `h1` because the
//! `Goldilocks`, `PackedGoldilocksNeon`, and `Poseidon2` types are
//! nominally distinct between the two crates — bodies are identical.

#![cfg(target_arch = "aarch64")]
#![allow(dead_code)] // not every test file uses every helper

use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};

pub const P: u64 = 0xFFFF_FFFF_0000_0001;

/// Half the number of full external rounds (the audit's
/// `GOLDILOCKS_POSEIDON2_HALF_FULL_ROUNDS`, which is 4 for Goldilocks
/// at any width). Total external = `2 * HALF_FULL_ROUNDS`.
pub const HALF_FULL_ROUNDS: usize = 4;

/// Number of partial rounds for Poseidon2 over Goldilocks. Per-width
/// values from `GOLDILOCKS_POSEIDON2_PARTIAL_ROUNDS_*`. Hard-coded here
/// so the harness doesn't depend on either tree's constant — both
/// trees must agree with this table or the layer-constants vec sizes
/// won't match.
pub const PARTIAL_ROUNDS_W8: usize = 22;
pub const PARTIAL_ROUNDS_W12: usize = 22;
pub const PARTIAL_ROUNDS_W16: usize = 22;
// W=20 has no upstream PARTIAL_ROUNDS constant; the audited fns
// (internal_permute_split_dual / external_*_permute_dual) accept a
// variable-length constants slice. Use 22 for parity with the other
// widths — both asm and generic see the same Vec length so the
// comparison is well-defined.
pub const PARTIAL_ROUNDS_W20: usize = 22;

#[derive(Clone, Debug)]
pub struct RawConstants<const W: usize> {
    pub initial: Vec<[u64; W]>,
    pub terminal: Vec<[u64; W]>,
    pub internal: Vec<u64>,
}

/// Generate canonical (`< P`) raw round constants from a seed. Both
/// trees feed off the same `RawConstants` so the comparison is byte
/// stable regardless of upstream RNG drift.
pub fn gen_raw_constants<const W: usize>(seed: u64, partial_rounds: usize) -> RawConstants<W> {
    let mut rng = SmallRng::seed_from_u64(seed);
    let mut sample_canonical = || loop {
        let v: u64 = rng.random();
        if v < P {
            return v;
        }
    };
    let initial: Vec<[u64; W]> = (0..HALF_FULL_ROUNDS)
        .map(|_| core::array::from_fn(|_| sample_canonical()))
        .collect();
    let terminal: Vec<[u64; W]> = (0..HALF_FULL_ROUNDS)
        .map(|_| core::array::from_fn(|_| sample_canonical()))
        .collect();
    let internal: Vec<u64> = (0..partial_rounds).map(|_| sample_canonical()).collect();
    RawConstants {
        initial,
        terminal,
        internal,
    }
}

/// Generate a canonical `[u64; W]` lane.
pub fn gen_lane<const W: usize>(rng: &mut SmallRng) -> [u64; W] {
    core::array::from_fn(|_| {
        loop {
            let v: u64 = rng.random();
            if v < P {
                return v;
            }
        }
    })
}

/// Generate an arbitrary (possibly non-canonical) `[u64; W]` lane.
pub fn gen_lane_arbitrary<const W: usize>(rng: &mut SmallRng) -> [u64; W] {
    core::array::from_fn(|_| rng.random::<u64>())
}

macro_rules! tree_helpers {
    ($mod:ident, $g:ident, $f:ident, $sym:ident, $p2:ident) => {
        #[allow(unused_imports)]
        pub mod $mod {
            use $f::PrimeField64 as _;
            use $g::{Goldilocks, PackedGoldilocksNeon};
            pub use $g::{
                Poseidon2ExternalLayerGoldilocks, Poseidon2ExternalLayerGoldilocksAsm,
                Poseidon2GoldilocksAsm, Poseidon2InternalLayerGoldilocks,
                Poseidon2InternalLayerGoldilocksAsm,
            };
            use $p2::ExternalLayerConstants;
            pub use $p2::{
                ExternalLayer, ExternalLayerConstructor, InternalLayer, InternalLayerConstructor,
                Poseidon2,
            };
            pub use $sym::Permutation;

            /// Constant-degree alias for the generic scalar Poseidon2 over Goldilocks.
            pub type Poseidon2GoldilocksGeneric<const W: usize> = Poseidon2<
                Goldilocks,
                Poseidon2ExternalLayerGoldilocks<W>,
                Poseidon2InternalLayerGoldilocks,
                W,
                7,
            >;

            pub fn external_constants<const W: usize>(
                initial: &[[u64; W]],
                terminal: &[[u64; W]],
            ) -> ExternalLayerConstants<Goldilocks, W> {
                let to_g = |row: &[u64; W]| -> [Goldilocks; W] {
                    core::array::from_fn(|i| Goldilocks::new(row[i]))
                };
                ExternalLayerConstants::new(
                    initial.iter().map(to_g).collect(),
                    terminal.iter().map(to_g).collect(),
                )
            }

            pub fn internal_constants(internal: &[u64]) -> Vec<Goldilocks> {
                internal.iter().map(|&x| Goldilocks::new(x)).collect()
            }

            pub fn lanes_from_packed<const W: usize>(
                state: &[PackedGoldilocksNeon; W],
            ) -> ([u64; W], [u64; W]) {
                let mut a = [0u64; W];
                let mut b = [0u64; W];
                for i in 0..W {
                    a[i] = state[i].0[0].as_canonical_u64();
                    b[i] = state[i].0[1].as_canonical_u64();
                }
                (a, b)
            }

            pub fn pack<const W: usize>(
                lane_a: &[u64; W],
                lane_b: &[u64; W],
            ) -> [PackedGoldilocksNeon; W] {
                core::array::from_fn(|i| {
                    PackedGoldilocksNeon([Goldilocks::new(lane_a[i]), Goldilocks::new(lane_b[i])])
                })
            }

            pub fn scalar_state<const W: usize>(lane: &[u64; W]) -> [Goldilocks; W] {
                core::array::from_fn(|i| Goldilocks::new(lane[i]))
            }

            pub fn scalar_canonical<const W: usize>(state: &[Goldilocks; W]) -> [u64; W] {
                core::array::from_fn(|i| state[i].as_canonical_u64())
            }

            /// Reinterpret `[PackedGoldilocksNeon; W]` (laid out as 2*W
            /// u64s via `repr(transparent)`) as a flat raw u64 slice.
            /// Used for *bitwise* (not canonical) comparison across
            /// trees where both ASM paths produce identical bit patterns.
            pub fn raw_lanes_packed<const W: usize, const N2: usize>(
                state: &[PackedGoldilocksNeon; W],
            ) -> [u64; N2] {
                assert_eq!(N2, W * 2);
                assert_eq!(core::mem::size_of_val(state), N2 * 8);
                unsafe { *(state as *const _ as *const [u64; N2]) }
            }
        }
    };
}

tree_helpers!(
    base,
    p3_goldilocks_baseline,
    p3_field_baseline,
    p3_symmetric_baseline,
    p3_poseidon2_baseline
);
tree_helpers!(
    h1,
    p3_goldilocks_h1,
    p3_field_h1,
    p3_symmetric_h1,
    p3_poseidon2_h1
);
