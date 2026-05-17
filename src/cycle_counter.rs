//! Linux perf_event_open wrapper for hardware cycle + instruction counters.
//!
//! Why a group: cycles is the group leader; instructions joins the same group
//! so the kernel schedules both counters together. Without grouping, the kernel
//! is free to multiplex the PMU and the cycles/instr ratio drifts.

#![cfg(all(feature = "pmu", target_os = "linux"))]

use std::io;

use perf_event::events::Hardware;
use perf_event::{Builder, Counter, Group};

/// One PMU sample. `instructions` is paired with `cycles` for IPC.
#[derive(Clone, Copy, Debug, Default)]
pub struct Sample {
    pub cycles: u64,
    pub instructions: u64,
}

impl Sample {
    pub fn ipc(&self) -> f64 {
        if self.cycles == 0 {
            0.0
        } else {
            self.instructions as f64 / self.cycles as f64
        }
    }
}

/// Cycles + retired-instructions counter pair, owned together so the kernel
/// schedules them as a unit.
pub struct CycleCounter {
    group: Group,
    cycles: Counter,
    instructions: Counter,
}

impl CycleCounter {
    /// Open the counter group on the calling thread, all CPUs.
    pub fn open() -> io::Result<Self> {
        let mut group = Group::new()?;
        let cycles = Builder::new()
            .group(&mut group)
            .kind(Hardware::CPU_CYCLES)
            .build()?;
        let instructions = Builder::new()
            .group(&mut group)
            .kind(Hardware::INSTRUCTIONS)
            .build()?;
        Ok(Self {
            group,
            cycles,
            instructions,
        })
    }

    /// Reset counts to zero and start counting. Pair with [`Self::stop`].
    #[inline]
    pub fn start(&mut self) -> io::Result<()> {
        self.group.reset()?;
        self.group.enable()
    }

    /// Stop counting and return the deltas since the last `start`.
    #[inline]
    pub fn stop(&mut self) -> io::Result<Sample> {
        self.group.disable()?;
        Ok(Sample {
            cycles: self.cycles.read()?,
            instructions: self.instructions.read()?,
        })
    }

    /// Run `f` once with the counters running and return the sample.
    /// Convenience for ad-hoc measurements outside criterion's loop shape.
    #[inline]
    pub fn measure<R>(&mut self, f: impl FnOnce() -> R) -> io::Result<(R, Sample)> {
        self.start()?;
        let r = f();
        let s = self.stop()?;
        Ok((r, s))
    }
}
