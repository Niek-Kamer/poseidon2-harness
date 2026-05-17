//! Permute-level dual-tree oracle for `Poseidon2GoldilocksAsm<8>`.
//!
//! Constructs the same `Poseidon2GoldilocksAsm<8>` instance from baseline
//! and h1 trees, runs `permute_mut` on identical `[PackedGoldilocksNeon; 8]`
//! states, and asserts bitwise equality of the resulting 16-lane u64 view.
//!
//! Why `Poseidon2GoldilocksAsm<8>` and not `Poseidon2GoldilocksFused<8>`:
//! the dual-w8 ASM (`internal_permute_split_dual_w8`,
//! `external_initial_permute_dual_w8`, `external_terminal_permute_dual_w8`)
//! is reached only through `Poseidon2GoldilocksAsm`'s
//! `Permutation<[PackedGoldilocksNeon; 8]>` impl — the `Fused` orchestrator
//! wires the non-dual scalar fns.

#![cfg(target_arch = "aarch64")]

use p3_goldilocks_baseline as base;
use p3_goldilocks_h1 as h1;
use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};

const W: usize = 8;
const N_LANES: usize = W * 2;
const P: u64 = 0xFFFF_FFFF_0000_0001;

/// Reinterpret `[PackedGoldilocksNeon; W]` (16 × u64, repr-transparent over
/// `[Goldilocks; 2]`, which is repr-transparent over `u64`) as a flat
/// `[u64; 16]`. Used to compare across trees, whose `PackedGoldilocksNeon`
/// types are nominally distinct but laid out identically.
#[inline]
fn lanes_base(state: &[base::PackedGoldilocksNeon; W]) -> [u64; N_LANES] {
    assert_eq!(core::mem::size_of_val(state), N_LANES * 8);
    unsafe { *(state as *const _ as *const [u64; N_LANES]) }
}

#[inline]
fn lanes_h1(state: &[h1::PackedGoldilocksNeon; W]) -> [u64; N_LANES] {
    assert_eq!(core::mem::size_of_val(state), N_LANES * 8);
    unsafe { *(state as *const _ as *const [u64; N_LANES]) }
}

fn build_state_base(lanes: &[u64; N_LANES]) -> [base::PackedGoldilocksNeon; W] {
    core::array::from_fn(|i| {
        base::PackedGoldilocksNeon([
            base::Goldilocks::new(lanes[2 * i]),
            base::Goldilocks::new(lanes[2 * i + 1]),
        ])
    })
}

fn build_state_h1(lanes: &[u64; N_LANES]) -> [h1::PackedGoldilocksNeon; W] {
    core::array::from_fn(|i| {
        h1::PackedGoldilocksNeon([
            h1::Goldilocks::new(lanes[2 * i]),
            h1::Goldilocks::new(lanes[2 * i + 1]),
        ])
    })
}

/// Run one `(constants_seed, input)` pair through both trees and assert
/// the resulting 16 u64 lanes match bit-for-bit.
fn assert_dual_tree_match(constants_seed: u64, input: &[u64; N_LANES]) {
    use p3_symmetric_baseline::Permutation as _;
    use p3_symmetric_h1::Permutation as _;

    // Two independently-seeded RNGs so each tree consumes the same byte
    // stream from a fresh state — `new_from_rng_128` mutates the rng.
    let mut rng_base = SmallRng::seed_from_u64(constants_seed);
    let p_base = base::Poseidon2GoldilocksAsm::<W>::new_from_rng_128(&mut rng_base);

    let mut rng_h1 = SmallRng::seed_from_u64(constants_seed);
    let p_h1 = h1::Poseidon2GoldilocksAsm::<W>::new_from_rng_128(&mut rng_h1);

    let mut state_base = build_state_base(input);
    let mut state_h1 = build_state_h1(input);

    p_base.permute_mut(&mut state_base);
    p_h1.permute_mut(&mut state_h1);

    let out_base = lanes_base(&state_base);
    let out_h1 = lanes_h1(&state_h1);

    assert_eq!(
        out_base, out_h1,
        "permute_mut output diverged (constants_seed={constants_seed:#x}, input={input:?})"
    );
}

#[test]
fn zero_input_matches() {
    assert_dual_tree_match(0xC0FFEE, &[0; N_LANES]);
}

#[test]
fn one_input_matches() {
    assert_dual_tree_match(0xC0FFEE, &core::array::from_fn(|i| i as u64));
}

#[test]
fn boundary_input_matches() {
    // Mix of canonical extremes: 0, P-1, P-2, small values.
    let mut input = [0u64; N_LANES];
    input[0] = 0;
    input[1] = 1;
    input[2] = P - 1;
    input[3] = P - 2;
    input[4] = 1 << 31;
    input[5] = 1 << 63;
    input[6] = u64::MAX;
    input[7] = (1u64 << 32) - 1;
    input[8] = 1u64 << 32;
    input[9] = (1u64 << 32) + 1;
    input[10] = P / 2;
    input[11] = P / 2 + 1;
    input[12] = 0xDEAD_BEEF_DEAD_BEEF;
    input[13] = 0x1234_5678_9ABC_DEF0;
    input[14] = 0xFFFF_0000_FFFF_0000;
    input[15] = 0x0000_FFFF_0000_FFFF;
    assert_dual_tree_match(0xBADC0DE, &input);
}

#[test]
fn random_canonical_inputs_match() {
    let mut rng = SmallRng::seed_from_u64(0xA5A5_A5A5);
    for trial in 0..32 {
        let input: [u64; N_LANES] = core::array::from_fn(|_| rng.random::<u64>() % P);
        let constants_seed = rng.random::<u64>();
        assert_dual_tree_match(constants_seed, &input);
        let _ = trial;
    }
}

#[test]
fn random_arbitrary_inputs_match() {
    let mut rng = SmallRng::seed_from_u64(0x5A5A_5A5A);
    for _ in 0..32 {
        let input: [u64; N_LANES] = core::array::from_fn(|_| rng.random::<u64>());
        let constants_seed = rng.random::<u64>();
        assert_dual_tree_match(constants_seed, &input);
    }
}
