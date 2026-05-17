//! Poseidon2 Goldilocks dual-tree audit harness.
//!
//! Imports the same `p3-goldilocks` crate from two trees:
//! - `baseline`: `plonky3-1581/Plonky3` (audited, post-#1619, read-only)
//! - `h1`:       `plonky3-h1/Plonky3`   (writable, branch `audit/h1-experiment`)
//!
//! All cross-tree comparison goes through `[u64]`-shaped APIs, never
//! through `Goldilocks` (the type is distinct in each tree).

pub use p3_goldilocks_baseline as baseline;
pub use p3_goldilocks_h1 as h1;

#[cfg(all(feature = "pmu", target_os = "linux"))]
pub mod cycle_counter;
