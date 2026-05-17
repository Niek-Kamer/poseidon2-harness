//! Resolves H1.r1 — round-constant canonicality.
//!
//! H1 ("drop redundant canonicalize-on-load") only applies to add_asm
//! sites whose `b` operand is provably canonical (`b < P`). The audit
//! flagged 2 sites in `internal_permute` and 16/round in the external
//! round body where `b = round_constant`. Those sites are H1-safe iff
//! round constants are < P.
//!
//! `Goldilocks::value` is documented as **non-canonical**, so the type
//! gives no guarantee. This test answers empirically by asserting the
//! actual production constants used at runtime are all < P.
//!
//! `Goldilocks` is `#[repr(transparent)]` over `u64` — same layout
//! `permute_mut` relies on for `&mut [Goldilocks; 8] as &mut [u64; 8]`.
//! We use the same cast to read the raw stored u64 from outside the
//! crate.
//!
//! Coverage runs against BOTH trees (`baseline` and `h1`).

const P: u64 = 0xFFFF_FFFF_0000_0001;

/// Read the raw u64 inside a `Goldilocks` (which is `repr(transparent)`).
///
/// Generic over the `Goldilocks` type so the same helper works for both
/// trees' distinct types.
#[inline]
fn raw<G: Copy>(g: &G) -> u64 {
    assert_eq!(
        core::mem::size_of::<G>(),
        core::mem::size_of::<u64>(),
        "Goldilocks must be repr(transparent) over u64"
    );
    unsafe { *(g as *const G as *const u64) }
}

mod baseline_check {
    use p3_goldilocks_baseline::{
        GOLDILOCKS_POSEIDON2_RC_8_EXTERNAL_FINAL, GOLDILOCKS_POSEIDON2_RC_8_EXTERNAL_INITIAL,
        GOLDILOCKS_POSEIDON2_RC_8_INTERNAL, Goldilocks,
    };

    use super::{P, raw};

    #[test]
    fn rc_internal_w8_canonical() {
        for (i, c) in GOLDILOCKS_POSEIDON2_RC_8_INTERNAL.iter().enumerate() {
            let v = raw(c);
            assert!(v < P, "baseline RC_8_INTERNAL[{i}] = {v:#x} not < P");
        }
    }

    #[test]
    fn rc_external_initial_w8_canonical() {
        for (r, row) in GOLDILOCKS_POSEIDON2_RC_8_EXTERNAL_INITIAL
            .iter()
            .enumerate()
        {
            for (i, c) in row.iter().enumerate() {
                let v = raw(c);
                assert!(
                    v < P,
                    "baseline RC_8_EXTERNAL_INITIAL[{r}][{i}] = {v:#x} not < P"
                );
            }
        }
    }

    #[test]
    fn rc_external_final_w8_canonical() {
        for (r, row) in GOLDILOCKS_POSEIDON2_RC_8_EXTERNAL_FINAL.iter().enumerate() {
            for (i, c) in row.iter().enumerate() {
                let v = raw(c);
                assert!(
                    v < P,
                    "baseline RC_8_EXTERNAL_FINAL[{r}][{i}] = {v:#x} not < P"
                );
            }
        }
    }

    #[test]
    fn rng_sampled_canonical() {
        use rand::SeedableRng;
        use rand::distr::{Distribution, StandardUniform};
        use rand::rngs::SmallRng;

        let mut rng = SmallRng::seed_from_u64(0xC0FFEE);
        for _ in 0..10_000 {
            let g: Goldilocks = StandardUniform.sample(&mut rng);
            let v = raw(&g);
            assert!(v < P, "baseline StandardUniform produced {v:#x}");
        }
    }
}

mod h1_check {
    use p3_goldilocks_h1::{
        GOLDILOCKS_POSEIDON2_RC_8_EXTERNAL_FINAL, GOLDILOCKS_POSEIDON2_RC_8_EXTERNAL_INITIAL,
        GOLDILOCKS_POSEIDON2_RC_8_INTERNAL, Goldilocks,
    };

    use super::{P, raw};

    #[test]
    fn rc_internal_w8_canonical() {
        for (i, c) in GOLDILOCKS_POSEIDON2_RC_8_INTERNAL.iter().enumerate() {
            let v = raw(c);
            assert!(v < P, "h1 RC_8_INTERNAL[{i}] = {v:#x} not < P");
        }
    }

    #[test]
    fn rc_external_initial_w8_canonical() {
        for (r, row) in GOLDILOCKS_POSEIDON2_RC_8_EXTERNAL_INITIAL
            .iter()
            .enumerate()
        {
            for (i, c) in row.iter().enumerate() {
                let v = raw(c);
                assert!(v < P, "h1 RC_8_EXTERNAL_INITIAL[{r}][{i}] = {v:#x} not < P");
            }
        }
    }

    #[test]
    fn rc_external_final_w8_canonical() {
        for (r, row) in GOLDILOCKS_POSEIDON2_RC_8_EXTERNAL_FINAL.iter().enumerate() {
            for (i, c) in row.iter().enumerate() {
                let v = raw(c);
                assert!(v < P, "h1 RC_8_EXTERNAL_FINAL[{r}][{i}] = {v:#x} not < P");
            }
        }
    }

    #[test]
    fn rng_sampled_canonical() {
        use rand::SeedableRng;
        use rand::distr::{Distribution, StandardUniform};
        use rand::rngs::SmallRng;

        let mut rng = SmallRng::seed_from_u64(0xC0FFEE);
        for _ in 0..10_000 {
            let g: Goldilocks = StandardUniform.sample(&mut rng);
            let v = raw(&g);
            assert!(v < P, "h1 StandardUniform produced {v:#x}");
        }
    }
}
