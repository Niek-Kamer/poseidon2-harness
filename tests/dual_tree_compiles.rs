//! Sanity test: both trees' `p3-goldilocks` crates resolve and link
//! into the same binary. If this fails, the dual-path-dep mechanic
//! is unworkable and we need to re-think the approach (feature flag,
//! vendoring, etc.).

#[test]
fn both_trees_link() {
    use poseidon2_harness::{baseline, h1};

    let _ = baseline::Goldilocks::new(0);
    let _ = h1::Goldilocks::new(0);
}
