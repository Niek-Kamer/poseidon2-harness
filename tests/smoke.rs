//! Cheap properties that hold for any correct dual_w8 implementation.
//! These exist so an H1 edit that breaks one of them is caught the
//! moment we run `cargo test` — even if the bitwise oracle and the
//! three-way differential happen to agree by coincidence (e.g. an
//! impl that copies lane 0 into lane 1 uniformly would pass a
//! same-input-on-both-lanes test).
//!
//! Run on the h1 tree only — that's where edits land. Baseline is
//! covered by the cross-tree oracle.
//!
//! Properties:
//!
//! 1. **Determinism.** `permute_mut(x); permute_mut(y);` with `x == y`
//!    initially produces equal outputs.
//!
//! 2. **Lane independence.** Two runs that share lane A but differ in
//!    lane B produce identical lane-A output. Catches cross-lane
//!    contamination.
//!
//! 3. **Lane symmetry.** Swapping lane A and lane B at input swaps
//!    them at output. Catches an asymmetric canonicalize-drop.
//!
//! 4. **Composition.** `permute_mut(x)` (full Poseidon2) equals
//!    `external_initial then internal then external_terminal`
//!    composed manually. Validates the `Permutation` trait wiring
//!    isn't doing anything magical we don't expect.
//!
//! 5. **Distinct outputs for distinct inputs.** Running on N random
//!    inputs produces N distinct outputs. Catches catastrophic
//!    collapse-to-constant bugs.

#![cfg(target_arch = "aarch64")]

mod common;

use common::{PARTIAL_ROUNDS_W8, gen_lane, gen_lane_arbitrary, gen_raw_constants};
use rand::SeedableRng;
use rand::rngs::SmallRng;

const W: usize = 8;

fn build_h1_full(rc: &common::RawConstants<W>) -> common::h1::Poseidon2GoldilocksAsm<W> {
    use common::h1::*;
    let ec = external_constants::<W>(&rc.initial, &rc.terminal);
    let ic = internal_constants(&rc.internal);
    Poseidon2GoldilocksAsm::<W>::new(ec, ic)
}

fn build_h1_layers(
    rc: &common::RawConstants<W>,
) -> (
    common::h1::Poseidon2ExternalLayerGoldilocksAsm<W>,
    common::h1::Poseidon2InternalLayerGoldilocksAsm,
) {
    use common::h1::*;
    let ec = external_constants::<W>(&rc.initial, &rc.terminal);
    let ic = internal_constants(&rc.internal);
    let ext: Poseidon2ExternalLayerGoldilocksAsm<W> = <Poseidon2ExternalLayerGoldilocksAsm<W> as ExternalLayerConstructor<_, W>>::new_from_constants(ec);
    let int: Poseidon2InternalLayerGoldilocksAsm =
        <Poseidon2InternalLayerGoldilocksAsm as InternalLayerConstructor<_>>::new_from_constants(
            ic,
        );
    (ext, int)
}

#[test]
fn determinism() {
    use common::h1::*;
    let rc = gen_raw_constants::<W>(0xDEADBEEF, PARTIAL_ROUNDS_W8);
    let p = build_h1_full(&rc);

    let mut rng = SmallRng::seed_from_u64(0x1111);
    for _ in 0..16 {
        let lane_a = gen_lane::<W>(&mut rng);
        let lane_b = gen_lane::<W>(&mut rng);

        let mut s1 = pack::<W>(&lane_a, &lane_b);
        let mut s2 = pack::<W>(&lane_a, &lane_b);
        p.permute_mut(&mut s1);
        p.permute_mut(&mut s2);

        let l1 = lanes_from_packed::<W>(&s1);
        let l2 = lanes_from_packed::<W>(&s2);
        assert_eq!(l1, l2, "non-deterministic permute_mut");
    }
}

#[test]
fn lane_independence() {
    use common::h1::*;
    let rc = gen_raw_constants::<W>(0xFEEDFACE, PARTIAL_ROUNDS_W8);
    let p = build_h1_full(&rc);

    let mut rng = SmallRng::seed_from_u64(0x2222);
    for _ in 0..16 {
        let lane_a = gen_lane::<W>(&mut rng);
        let lane_b1 = gen_lane::<W>(&mut rng);
        let lane_b2 = gen_lane::<W>(&mut rng);

        let mut s1 = pack::<W>(&lane_a, &lane_b1);
        let mut s2 = pack::<W>(&lane_a, &lane_b2);
        p.permute_mut(&mut s1);
        p.permute_mut(&mut s2);

        let (out_a1, _) = lanes_from_packed::<W>(&s1);
        let (out_a2, _) = lanes_from_packed::<W>(&s2);
        assert_eq!(out_a1, out_a2, "lane A output depends on lane B");
    }
}

#[test]
fn lane_symmetry() {
    use common::h1::*;
    let rc = gen_raw_constants::<W>(0xCAFEBABE, PARTIAL_ROUNDS_W8);
    let p = build_h1_full(&rc);

    let mut rng = SmallRng::seed_from_u64(0x3333);
    for _ in 0..16 {
        let lane_a = gen_lane::<W>(&mut rng);
        let lane_b = gen_lane::<W>(&mut rng);

        let mut s_ab = pack::<W>(&lane_a, &lane_b);
        let mut s_ba = pack::<W>(&lane_b, &lane_a);
        p.permute_mut(&mut s_ab);
        p.permute_mut(&mut s_ba);

        let (a_from_ab, b_from_ab) = lanes_from_packed::<W>(&s_ab);
        let (a_from_ba, b_from_ba) = lanes_from_packed::<W>(&s_ba);

        // Swap input → swap output.
        assert_eq!(a_from_ab, b_from_ba, "lane symmetry broken (a-side)");
        assert_eq!(b_from_ab, a_from_ba, "lane symmetry broken (b-side)");
    }
}

#[test]
fn composition() {
    use common::h1::*;
    let rc = gen_raw_constants::<W>(0x1234_5678, PARTIAL_ROUNDS_W8);
    let p_full = build_h1_full(&rc);
    let (ext, int) = build_h1_layers(&rc);

    let mut rng = SmallRng::seed_from_u64(0x4444);
    for _ in 0..16 {
        let lane_a = gen_lane::<W>(&mut rng);
        let lane_b = gen_lane::<W>(&mut rng);

        // Path 1: full permute_mut.
        let mut s_full = pack::<W>(&lane_a, &lane_b);
        p_full.permute_mut(&mut s_full);
        let (a_full, b_full) = lanes_from_packed::<W>(&s_full);

        // Path 2: manual composition of the three layers.
        let mut s_manual = pack::<W>(&lane_a, &lane_b);
        <Poseidon2ExternalLayerGoldilocksAsm<W> as ExternalLayer<_, W, 7>>::permute_state_initial(
            &ext,
            &mut s_manual,
        );
        <Poseidon2InternalLayerGoldilocksAsm as InternalLayer<_, W, 7>>::permute_state(
            &int,
            &mut s_manual,
        );
        <Poseidon2ExternalLayerGoldilocksAsm<W> as ExternalLayer<_, W, 7>>::permute_state_terminal(
            &ext,
            &mut s_manual,
        );
        let (a_manual, b_manual) = lanes_from_packed::<W>(&s_manual);

        assert_eq!(
            (a_full, b_full),
            (a_manual, b_manual),
            "full permute != manual layer composition"
        );
    }
}

#[test]
fn distinct_inputs_distinct_outputs() {
    use common::h1::*;
    let rc = gen_raw_constants::<W>(0xABCDEF, PARTIAL_ROUNDS_W8);
    let p = build_h1_full(&rc);

    let mut rng = SmallRng::seed_from_u64(0x5555);
    let n = 64;
    let mut outputs = Vec::with_capacity(n);
    for i in 0..n {
        let mut lane_a = gen_lane::<W>(&mut rng);
        lane_a[0] = (lane_a[0] + i as u64) % common::P;
        let lane_b = gen_lane::<W>(&mut rng);

        let mut s = pack::<W>(&lane_a, &lane_b);
        p.permute_mut(&mut s);
        outputs.push(lanes_from_packed::<W>(&s));
    }

    for i in 0..outputs.len() {
        for j in (i + 1)..outputs.len() {
            assert_ne!(
                outputs[i], outputs[j],
                "permute output collision at trials {i} and {j}"
            );
        }
    }
}

#[test]
fn arbitrary_input_determinism() {
    use common::h1::*;
    let rc = gen_raw_constants::<W>(0x9999, PARTIAL_ROUNDS_W8);
    let p = build_h1_full(&rc);

    let mut rng = SmallRng::seed_from_u64(0x6666);
    for _ in 0..16 {
        let lane_a = gen_lane_arbitrary::<W>(&mut rng);
        let lane_b = gen_lane_arbitrary::<W>(&mut rng);

        let mut s1 = pack::<W>(&lane_a, &lane_b);
        let mut s2 = pack::<W>(&lane_a, &lane_b);
        p.permute_mut(&mut s1);
        p.permute_mut(&mut s2);

        let l1 = lanes_from_packed::<W>(&s1);
        let l2 = lanes_from_packed::<W>(&s2);
        assert_eq!(
            l1, l2,
            "non-deterministic permute_mut on non-canonical input"
        );
    }
}
