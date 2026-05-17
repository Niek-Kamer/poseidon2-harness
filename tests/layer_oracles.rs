//! Per-layer oracles for the three audited dual_w8 ASM functions.
//!
//! Splits the full Poseidon2 permute into its three composing layers
//! and tests each in isolation:
//!
//! - **`external_initial_permute_dual_w8`** — via
//!   `<Poseidon2ExternalLayerGoldilocksAsm<8> as ExternalLayer<…>>
//!   ::permute_state_initial(&mut [PackedGoldilocksNeon; 8])`.
//! - **`internal_permute_split_dual_w8`** — via
//!   `<Poseidon2InternalLayerGoldilocksAsm as InternalLayer<…>>
//!   ::permute_state(&mut [PackedGoldilocksNeon; 8])`.
//! - **`external_terminal_permute_dual_w8`** — via
//!   `<Poseidon2ExternalLayerGoldilocksAsm<8> as ExternalLayer<…>>
//!   ::permute_state_terminal(&mut [PackedGoldilocksNeon; 8])`.
//!
//! For each layer: dual asm vs scalar asm vs scalar generic on the
//! same state, both trees. When the full-permute oracle fires, this
//! file says *which* layer broke without needing to bisect.

#![cfg(target_arch = "aarch64")]

mod common;

use common::{PARTIAL_ROUNDS_W8, gen_lane, gen_raw_constants};
use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};

const W: usize = 8;

/// Build the three layer instances (asm + generic) for a tree from
/// raw constants, then run each layer in isolation through dual asm,
/// scalar asm, and scalar generic. Returns the canonical (lane_a,
/// lane_b) outputs for each (layer, path) cell.
macro_rules! tree_layer_outputs {
    ($tree:ident, $rc:expr, $lane_a:expr, $lane_b:expr) => {{
        use common::$tree::*;

        let ec = external_constants::<W>(&$rc.initial, &$rc.terminal);
        let ic = internal_constants(&$rc.internal);

        // Layer instances. The generic layer uses owned constants
        // because `new_from_constants` consumes them; the asm side
        // owns its own copy of the same data via `clone()`.
        let ext_asm: Poseidon2ExternalLayerGoldilocksAsm<W> =
            <Poseidon2ExternalLayerGoldilocksAsm<W> as ExternalLayerConstructor<_, W>>::new_from_constants(ec.clone());
        let int_asm: Poseidon2InternalLayerGoldilocksAsm =
            <Poseidon2InternalLayerGoldilocksAsm as InternalLayerConstructor<_>>::new_from_constants(ic.clone());

        let ext_gen: Poseidon2ExternalLayerGoldilocks<W> =
            <Poseidon2ExternalLayerGoldilocks<W> as ExternalLayerConstructor<_, W>>::new_from_constants(ec);
        let int_gen: Poseidon2InternalLayerGoldilocks =
            <Poseidon2InternalLayerGoldilocks as InternalLayerConstructor<_>>::new_from_constants(ic);

        // === external_initial layer ===
        let mut packed = pack::<W>($lane_a, $lane_b);
        <Poseidon2ExternalLayerGoldilocksAsm<W> as ExternalLayer<_, W, 7>>::permute_state_initial(
            &ext_asm,
            &mut packed,
        );
        let init_dual = lanes_from_packed::<W>(&packed);

        let mut s_a = scalar_state::<W>($lane_a);
        let mut s_b = scalar_state::<W>($lane_b);
        <Poseidon2ExternalLayerGoldilocksAsm<W> as ExternalLayer<_, W, 7>>::permute_state_initial(
            &ext_asm, &mut s_a,
        );
        <Poseidon2ExternalLayerGoldilocksAsm<W> as ExternalLayer<_, W, 7>>::permute_state_initial(
            &ext_asm, &mut s_b,
        );
        let init_scalar = (scalar_canonical::<W>(&s_a), scalar_canonical::<W>(&s_b));

        let mut g_a = scalar_state::<W>($lane_a);
        let mut g_b = scalar_state::<W>($lane_b);
        <Poseidon2ExternalLayerGoldilocks<W> as ExternalLayer<_, W, 7>>::permute_state_initial(
            &ext_gen, &mut g_a,
        );
        <Poseidon2ExternalLayerGoldilocks<W> as ExternalLayer<_, W, 7>>::permute_state_initial(
            &ext_gen, &mut g_b,
        );
        let init_generic = (scalar_canonical::<W>(&g_a), scalar_canonical::<W>(&g_b));

        // === internal_permute_split layer ===
        // Run on the OUTPUT of the initial layer so the input distribution
        // matches what the actual fn sees in production.
        let mut packed = pack::<W>(&init_dual.0, &init_dual.1);
        <Poseidon2InternalLayerGoldilocksAsm as InternalLayer<_, W, 7>>::permute_state(
            &int_asm,
            &mut packed,
        );
        let internal_dual = lanes_from_packed::<W>(&packed);

        let mut s_a = scalar_state::<W>(&init_scalar.0);
        let mut s_b = scalar_state::<W>(&init_scalar.1);
        <Poseidon2InternalLayerGoldilocksAsm as InternalLayer<_, W, 7>>::permute_state(
            &int_asm, &mut s_a,
        );
        <Poseidon2InternalLayerGoldilocksAsm as InternalLayer<_, W, 7>>::permute_state(
            &int_asm, &mut s_b,
        );
        let internal_scalar = (scalar_canonical::<W>(&s_a), scalar_canonical::<W>(&s_b));

        let mut g_a = scalar_state::<W>(&init_generic.0);
        let mut g_b = scalar_state::<W>(&init_generic.1);
        <Poseidon2InternalLayerGoldilocks as InternalLayer<_, W, 7>>::permute_state(
            &int_gen, &mut g_a,
        );
        <Poseidon2InternalLayerGoldilocks as InternalLayer<_, W, 7>>::permute_state(
            &int_gen, &mut g_b,
        );
        let internal_generic = (scalar_canonical::<W>(&g_a), scalar_canonical::<W>(&g_b));

        // === external_terminal layer ===
        let mut packed = pack::<W>(&internal_dual.0, &internal_dual.1);
        <Poseidon2ExternalLayerGoldilocksAsm<W> as ExternalLayer<_, W, 7>>::permute_state_terminal(
            &ext_asm,
            &mut packed,
        );
        let term_dual = lanes_from_packed::<W>(&packed);

        let mut s_a = scalar_state::<W>(&internal_scalar.0);
        let mut s_b = scalar_state::<W>(&internal_scalar.1);
        <Poseidon2ExternalLayerGoldilocksAsm<W> as ExternalLayer<_, W, 7>>::permute_state_terminal(
            &ext_asm, &mut s_a,
        );
        <Poseidon2ExternalLayerGoldilocksAsm<W> as ExternalLayer<_, W, 7>>::permute_state_terminal(
            &ext_asm, &mut s_b,
        );
        let term_scalar = (scalar_canonical::<W>(&s_a), scalar_canonical::<W>(&s_b));

        let mut g_a = scalar_state::<W>(&internal_generic.0);
        let mut g_b = scalar_state::<W>(&internal_generic.1);
        <Poseidon2ExternalLayerGoldilocks<W> as ExternalLayer<_, W, 7>>::permute_state_terminal(
            &ext_gen, &mut g_a,
        );
        <Poseidon2ExternalLayerGoldilocks<W> as ExternalLayer<_, W, 7>>::permute_state_terminal(
            &ext_gen, &mut g_b,
        );
        let term_generic = (scalar_canonical::<W>(&g_a), scalar_canonical::<W>(&g_b));

        (
            (init_dual, init_scalar, init_generic),
            (internal_dual, internal_scalar, internal_generic),
            (term_dual, term_scalar, term_generic),
        )
    }};
}

fn assert_layers(constants_seed: u64, lane_a: &[u64; W], lane_b: &[u64; W]) {
    let rc = gen_raw_constants::<W>(constants_seed, PARTIAL_ROUNDS_W8);

    let (base_init, base_int, base_term) = tree_layer_outputs!(base, rc, lane_a, lane_b);
    let (h1_init, h1_int, h1_term) = tree_layer_outputs!(h1, rc, lane_a, lane_b);

    // === external_initial ===
    assert_eq!(
        base_init.0, base_init.1,
        "BASE external_initial dual != scalar_asm (seed {constants_seed:#x})"
    );
    assert_eq!(
        base_init.0, base_init.2,
        "BASE external_initial dual != generic (seed {constants_seed:#x})"
    );
    assert_eq!(
        h1_init.0, h1_init.1,
        "H1 external_initial dual != scalar_asm (seed {constants_seed:#x})"
    );
    assert_eq!(
        h1_init.0, h1_init.2,
        "H1 external_initial dual != generic (seed {constants_seed:#x})"
    );
    assert_eq!(
        base_init.0, h1_init.0,
        "external_initial diverged across trees (seed {constants_seed:#x})"
    );

    // === internal_permute_split ===
    assert_eq!(
        base_int.0, base_int.1,
        "BASE internal dual != scalar_asm (seed {constants_seed:#x})"
    );
    assert_eq!(
        base_int.0, base_int.2,
        "BASE internal dual != generic (seed {constants_seed:#x})"
    );
    assert_eq!(
        h1_int.0, h1_int.1,
        "H1 internal dual != scalar_asm (seed {constants_seed:#x})"
    );
    assert_eq!(
        h1_int.0, h1_int.2,
        "H1 internal dual != generic (seed {constants_seed:#x})"
    );
    assert_eq!(
        base_int.0, h1_int.0,
        "internal diverged across trees (seed {constants_seed:#x})"
    );

    // === external_terminal ===
    assert_eq!(
        base_term.0, base_term.1,
        "BASE external_terminal dual != scalar_asm (seed {constants_seed:#x})"
    );
    assert_eq!(
        base_term.0, base_term.2,
        "BASE external_terminal dual != generic (seed {constants_seed:#x})"
    );
    assert_eq!(
        h1_term.0, h1_term.1,
        "H1 external_terminal dual != scalar_asm (seed {constants_seed:#x})"
    );
    assert_eq!(
        h1_term.0, h1_term.2,
        "H1 external_terminal dual != generic (seed {constants_seed:#x})"
    );
    assert_eq!(
        base_term.0, h1_term.0,
        "external_terminal diverged across trees (seed {constants_seed:#x})"
    );
}

#[test]
fn zero_input_layers() {
    assert_layers(0xC0FFEE, &[0; W], &[0; W]);
}

#[test]
fn distinct_lanes_layers() {
    let lane_a: [u64; W] = core::array::from_fn(|i| i as u64);
    let lane_b: [u64; W] = core::array::from_fn(|i| (i as u64) + W as u64);
    assert_layers(0xBADC0DE, &lane_a, &lane_b);
}

#[test]
fn random_canonical_layers() {
    let mut rng = SmallRng::seed_from_u64(0xA5A5_A5A5);
    for _ in 0..16 {
        let lane_a = gen_lane::<W>(&mut rng);
        let lane_b = gen_lane::<W>(&mut rng);
        assert_layers(rng.random(), &lane_a, &lane_b);
    }
}
