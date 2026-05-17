//! Three-way differential oracle (per tree, W=8).
//!
//! For each tree, the same Poseidon2 (built from identical raw round
//! constants) is run on three independent code paths and the canonical
//! u64 outputs must match across all three:
//!
//! 1. **Dual ASM** — `Poseidon2GoldilocksAsm<8>` on
//!    `[PackedGoldilocksNeon; 8]`. Goes through the audited
//!    `internal_permute_split_dual_w8` / `external_*_permute_dual_w8`
//!    functions (the H1 target).
//! 2. **Scalar ASM** — `Poseidon2GoldilocksAsm<8>` on `[Goldilocks; 8]`.
//!    Goes through `internal_permute_state_asm_w8` and the
//!    `external_*_permute_w8` (non-dual) scalar fns.
//! 3. **Scalar generic** — `Poseidon2<Goldilocks, …LayerGoldilocks…>`
//!    on `[Goldilocks; 8]`. Pure-Rust reference implementation; no asm.
//!
//! The dual path consumes both lanes; we run the scalar reference
//! twice (once per lane) and recompose for the comparison.
//!
//! Catches regressions that affect ONE asm path but not the other
//! (where H1 will live: the dual_w8 fns) AND regressions that affect
//! BOTH asm paths (versus the trusted generic reference). The cross-
//! tree oracle in `permute_oracle.rs` only catches the former; this is
//! the missing independent reference.

#![cfg(target_arch = "aarch64")]

mod common;

use common::{P, PARTIAL_ROUNDS_W8, gen_lane, gen_raw_constants};
use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};

const W: usize = 8;

/// Run all three paths on a single tree and return the three (lane_a,
/// lane_b) canonical outputs in stable order: (dual, scalar_asm,
/// generic).
macro_rules! tree_three_way {
    ($tree:ident, $rc:expr, $lane_a:expr, $lane_b:expr) => {{
        use common::$tree::*;

        let ec = external_constants::<W>(&$rc.initial, &$rc.terminal);
        let ic = internal_constants(&$rc.internal);

        let asm_p = Poseidon2GoldilocksAsm::<W>::new(ec.clone(), ic.clone());
        let gen_p = Poseidon2GoldilocksGeneric::<W>::new(ec, ic);

        // Dual asm path.
        let mut packed = pack::<W>($lane_a, $lane_b);
        asm_p.permute_mut(&mut packed);
        let (dual_a, dual_b) = lanes_from_packed::<W>(&packed);

        // Scalar asm path, lane A and lane B independently.
        let mut s_a = scalar_state::<W>($lane_a);
        let mut s_b = scalar_state::<W>($lane_b);
        asm_p.permute_mut(&mut s_a);
        asm_p.permute_mut(&mut s_b);
        let scalar_a = scalar_canonical::<W>(&s_a);
        let scalar_b = scalar_canonical::<W>(&s_b);

        // Scalar generic path, lane A and lane B independently.
        let mut g_a = scalar_state::<W>($lane_a);
        let mut g_b = scalar_state::<W>($lane_b);
        gen_p.permute_mut(&mut g_a);
        gen_p.permute_mut(&mut g_b);
        let generic_a = scalar_canonical::<W>(&g_a);
        let generic_b = scalar_canonical::<W>(&g_b);

        (
            (dual_a, dual_b),
            (scalar_a, scalar_b),
            (generic_a, generic_b),
        )
    }};
}

/// Run one trial across all three paths on both trees and assert
/// canonical equality across every pair.
fn assert_three_way(constants_seed: u64, lane_a: &[u64; W], lane_b: &[u64; W]) {
    let rc = gen_raw_constants::<W>(constants_seed, PARTIAL_ROUNDS_W8);

    let (base_dual, base_scalar, base_generic) = tree_three_way!(base, rc, lane_a, lane_b);
    let (h1_dual, h1_scalar, h1_generic) = tree_three_way!(h1, rc, lane_a, lane_b);

    // Within-tree: dual == scalar_asm == generic on lane A.
    assert_eq!(
        base_dual.0, base_scalar.0,
        "baseline dual_w8 != scalar_asm on lane A (seed {constants_seed:#x})"
    );
    assert_eq!(
        base_dual.0, base_generic.0,
        "baseline dual_w8 != generic on lane A (seed {constants_seed:#x})"
    );
    // Lane B.
    assert_eq!(
        base_dual.1, base_scalar.1,
        "baseline dual_w8 != scalar_asm on lane B (seed {constants_seed:#x})"
    );
    assert_eq!(
        base_dual.1, base_generic.1,
        "baseline dual_w8 != generic on lane B (seed {constants_seed:#x})"
    );

    // Same on h1.
    assert_eq!(
        h1_dual.0, h1_scalar.0,
        "h1 dual_w8 != scalar_asm on lane A (seed {constants_seed:#x})"
    );
    assert_eq!(
        h1_dual.0, h1_generic.0,
        "h1 dual_w8 != generic on lane A (seed {constants_seed:#x})"
    );
    assert_eq!(
        h1_dual.1, h1_scalar.1,
        "h1 dual_w8 != scalar_asm on lane B (seed {constants_seed:#x})"
    );
    assert_eq!(
        h1_dual.1, h1_generic.1,
        "h1 dual_w8 != generic on lane B (seed {constants_seed:#x})"
    );

    // Cross-tree (canonical, not bitwise — bitwise lives in
    // permute_oracle.rs which uses repr-transparent raw casts).
    assert_eq!(
        base_generic.0, h1_generic.0,
        "baseline vs h1 GENERIC diverged on lane A (seed {constants_seed:#x})"
    );
    assert_eq!(
        base_generic.1, h1_generic.1,
        "baseline vs h1 GENERIC diverged on lane B (seed {constants_seed:#x})"
    );
}

#[test]
fn zero_zero() {
    assert_three_way(0xC0FFEE, &[0; W], &[0; W]);
}

#[test]
fn zero_one() {
    let lane_a = [0u64; W];
    let lane_b = core::array::from_fn(|i| i as u64);
    assert_three_way(0xC0FFEE, &lane_a, &lane_b);
}

#[test]
fn boundary_pairs() {
    let lane_a: [u64; W] = [0, 1, P - 1, P - 2, P / 2, P / 2 + 1, 1 << 31, 1 << 62];
    let lane_b: [u64; W] = [P - 1, P - 2, 0, 1, 1 << 62, 1 << 31, P / 2 + 1, P / 2];
    assert_three_way(0xBADC0DE, &lane_a, &lane_b);
}

#[test]
fn random_canonical() {
    let mut rng = SmallRng::seed_from_u64(0xA5A5_A5A5);
    for _ in 0..32 {
        let lane_a: [u64; W] = gen_lane::<W>(&mut rng);
        let lane_b: [u64; W] = gen_lane::<W>(&mut rng);
        let seed: u64 = rng.random();
        assert_three_way(seed, &lane_a, &lane_b);
    }
}

#[test]
fn random_distinct_lanes_dont_alias() {
    let mut rng = SmallRng::seed_from_u64(0x1234_5678);
    for _ in 0..16 {
        let lane_a: [u64; W] = gen_lane::<W>(&mut rng);
        let mut lane_b: [u64; W] = gen_lane::<W>(&mut rng);
        lane_b[0] = lane_a[0].wrapping_add(1) % P;
        assert_three_way(rng.random(), &lane_a, &lane_b);
    }
}
