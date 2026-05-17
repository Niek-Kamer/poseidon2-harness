#!/usr/bin/env bash
# Pi 5 microbench wrapper for the Poseidon2 dual_w8 layer fns. Pins to one
# core; sanity-checks cpufreq governor and perf_event_paranoid first.
#
# Usage:
#   ./scripts/bench-pi.sh quick         # cycle_bench, both trees, 3 fns
#   ./scripts/bench-pi.sh criterion     # full criterion run, both trees
#   ./scripts/bench-pi.sh both          # quick then criterion

set -euo pipefail

PIN_CORE=${PIN_CORE:-3}
RUNS=${RUNS:-200}
WARMUP=${WARMUP:-20}
BATCH=${BATCH:-64}
SEED=${SEED:-0xC0FFEE}

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

mode=${1:-both}

# ---- preflight -------------------------------------------------------------

note() { printf '[bench-pi] %s\n' "$*" >&2; }
warn() { printf '[bench-pi] WARN: %s\n' "$*" >&2; }

check_governor() {
  local gov_path="/sys/devices/system/cpu/cpu${PIN_CORE}/cpufreq/scaling_governor"
  if [[ -r "$gov_path" ]]; then
    local gov
    gov=$(cat "$gov_path")
    if [[ "$gov" != "performance" ]]; then
      warn "cpu${PIN_CORE} governor=$gov (want performance). Frequency scaling will add noise."
      warn "fix: echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor"
    else
      note "cpu${PIN_CORE} governor=performance ✓"
    fi
  else
    warn "cannot read cpufreq governor for cpu${PIN_CORE} (path: $gov_path)"
  fi
}

check_paranoid() {
  if [[ -r /proc/sys/kernel/perf_event_paranoid ]]; then
    local p
    p=$(cat /proc/sys/kernel/perf_event_paranoid)
    if (( p > 1 )); then
      warn "kernel.perf_event_paranoid=$p (need <= 1 to read CPU_CYCLES from userspace)."
      warn "fix: echo 1 | sudo tee /proc/sys/kernel/perf_event_paranoid"
    else
      note "perf_event_paranoid=$p ✓"
    fi
  fi
}

check_taskset() {
  if ! command -v taskset >/dev/null 2>&1; then
    warn "taskset not found; running without core pinning."
    PIN_PREFIX=()
  else
    PIN_PREFIX=(taskset -c "$PIN_CORE")
    note "pinning to core $PIN_CORE"
  fi
}

# ---- runners --------------------------------------------------------------

run_quick() {
  note "building cycle_bench (release)..."
  cargo build --release --bin cycle_bench >/dev/null
  local bin="target/release/cycle_bench"
  for fn in external_terminal internal external_initial; do
    note "cycle_bench --fn $fn --tree both"
    "${PIN_PREFIX[@]}" "$bin" \
      --fn "$fn" --tree both \
      --runs "$RUNS" --warmup "$WARMUP" --batch "$BATCH" --seed "$SEED"
  done
}

run_criterion() {
  note "criterion bench: poseidon2_layers"
  "${PIN_PREFIX[@]}" cargo bench --bench poseidon2_layers
  note "reports: target/criterion/"
}

# ---- main ----------------------------------------------------------------

check_governor
check_paranoid
check_taskset

case "$mode" in
  quick)     run_quick ;;
  criterion) run_criterion ;;
  both)      run_quick; run_criterion ;;
  *)
    echo "usage: $0 [quick|criterion|both]" >&2
    exit 2
    ;;
esac
