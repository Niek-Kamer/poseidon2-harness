//! Cross-tree bitwise + h1 asm-vs-generic full-permute oracles for
//! widths 12, 16, 20.
//!
//! `Poseidon2GoldilocksAsm<W>` exists for W ∈ {8, 12, 16, 20}. The W=8
//! path is the audit's primary target and is exhaustively covered by
//! `permute_oracle.rs`, `asm_vs_generic.rs`, `layer_oracles.rs`, and
//! `smoke.rs`. The wider widths matter because:
//!
//! 1. The `add_asm` / `sub_asm` / `mul_asm` atoms in `utils.rs` are
//!    width-agnostic. An H1 edit applied directly to those atoms (as
//!    opposed to introducing a new `add_canonical_asm` sibling) hits
//!    every width simultaneously.
//!
//! 2. `internal_permute_split_dual_w12`, `_w16`, and the W=20 generic
//!    `internal_permute_split_dual` use the same atom catalog as
//!    `_w8`. Same for the dual external paths.
//!
//! Coverage shape per width: cross-tree bitwise equality on
//! `[PackedGoldilocksNeon; W]` + h1 dual-asm vs h1 scalar generic
//! canonical equality.

#![cfg(target_arch = "aarch64")]

mod common;

use common::{
    PARTIAL_ROUNDS_W12, PARTIAL_ROUNDS_W16, PARTIAL_ROUNDS_W20, gen_lane, gen_raw_constants,
};
use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};

/// One trial at a fixed width. Builds asm + generic on each tree from
/// raw constants, runs both lanes through dual asm and generic
/// scalar (twice), and asserts cross-tree bitwise + h1
/// asm-vs-generic canonical.
macro_rules! width_trial {
    ($w:expr, $partial:expr, $seed:expr, $lane_a:expr, $lane_b:expr) => {{
        const W: usize = $w;
        let rc = gen_raw_constants::<W>($seed, $partial);

        // --- baseline tree: build asm Poseidon2, run dual permute ---
        let base_dual_packed = {
            use common::base::*;
            let ec = external_constants::<W>(&rc.initial, &rc.terminal);
            let ic = internal_constants(&rc.internal);
            let p = Poseidon2GoldilocksAsm::<W>::new(ec, ic);
            let mut packed = pack::<W>($lane_a, $lane_b);
            p.permute_mut(&mut packed);
            packed
        };

        // --- h1 tree: dual asm + scalar generic ---
        let (h1_dual_packed, h1_generic_a, h1_generic_b) = {
            use common::h1::*;
            let ec = external_constants::<W>(&rc.initial, &rc.terminal);
            let ic = internal_constants(&rc.internal);
            let asm_p = Poseidon2GoldilocksAsm::<W>::new(ec.clone(), ic.clone());
            let gen_p = Poseidon2GoldilocksGeneric::<W>::new(ec, ic);

            let mut packed = pack::<W>($lane_a, $lane_b);
            asm_p.permute_mut(&mut packed);

            let mut g_a = scalar_state::<W>($lane_a);
            let mut g_b = scalar_state::<W>($lane_b);
            gen_p.permute_mut(&mut g_a);
            gen_p.permute_mut(&mut g_b);

            (
                packed,
                scalar_canonical::<W>(&g_a),
                scalar_canonical::<W>(&g_b),
            )
        };

        // Cross-tree bitwise: same path on both trees, identical bits.
        let base_raw = common::base::raw_lanes_packed::<W, { $w * 2 }>(&base_dual_packed);
        let h1_raw = common::h1::raw_lanes_packed::<W, { $w * 2 }>(&h1_dual_packed);
        assert_eq!(
            base_raw, h1_raw,
            "W={} cross-tree bitwise (seed {:#x})",
            $w, $seed
        );

        // h1 asm-vs-generic canonical equality on each lane.
        let (h1_dual_a, h1_dual_b) = common::h1::lanes_from_packed::<W>(&h1_dual_packed);
        assert_eq!(
            h1_dual_a, h1_generic_a,
            "W={} h1 dual_asm != generic on lane A (seed {:#x})",
            $w, $seed
        );
        assert_eq!(
            h1_dual_b, h1_generic_b,
            "W={} h1 dual_asm != generic on lane B (seed {:#x})",
            $w, $seed
        );
    }};
}

#[test]
fn w12_zero() {
    width_trial!(12, PARTIAL_ROUNDS_W12, 0xC0FFEE, &[0; 12], &[0; 12]);
}

#[test]
fn w12_random() {
    let mut rng = SmallRng::seed_from_u64(0x12_AAAA);
    for _ in 0..8 {
        let a = gen_lane::<12>(&mut rng);
        let b = gen_lane::<12>(&mut rng);
        let seed = rng.random();
        width_trial!(12, PARTIAL_ROUNDS_W12, seed, &a, &b);
    }
}

#[test]
fn w16_zero() {
    width_trial!(16, PARTIAL_ROUNDS_W16, 0xC0FFEE, &[0; 16], &[0; 16]);
}

#[test]
fn w16_random() {
    let mut rng = SmallRng::seed_from_u64(0x16_AAAA);
    for _ in 0..8 {
        let a = gen_lane::<16>(&mut rng);
        let b = gen_lane::<16>(&mut rng);
        let seed = rng.random();
        width_trial!(16, PARTIAL_ROUNDS_W16, seed, &a, &b);
    }
}

#[test]
fn w20_zero() {
    width_trial!(20, PARTIAL_ROUNDS_W20, 0xC0FFEE, &[0; 20], &[0; 20]);
}

#[test]
fn w20_random() {
    let mut rng = SmallRng::seed_from_u64(0x20_AAAA);
    for _ in 0..8 {
        let a = gen_lane::<20>(&mut rng);
        let b = gen_lane::<20>(&mut rng);
        let seed = rng.random();
        width_trial!(20, PARTIAL_ROUNDS_W20, seed, &a, &b);
    }
}
