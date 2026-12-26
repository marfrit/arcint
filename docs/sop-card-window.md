# SOP — The Card Window

Procedure for any benchmark, sweep, or acceptance leg running on a GPU host. Host names, unit names, and credentials stay in git-ignored `CLAUDE.local.md`.

## 1. Memory Sampler & Watchdog

- Start the host-side sampler **before** the leg and abort if its log is not growing after 5 s.
- Record every 2 s: process `fdinfo` (`drm-resident-gtt`, `drm-resident-vram0`), `VmRSS`, physical host `MemAvailable` / `Shmem`, and ZFS `arcstats` size. Driver/USM host allocations charge the physical host outside container cgroups.
- Run a watchdog that `SIGKILL`s the leg if physical `MemAvailable` drops below 4 GiB.
- Anchor process matches to the exact binary/interpreter (`^/usr/bin/arcint `, `^/path/to/python3 tools/x.py`), never a bare substring that matches shell wrappers.

## 2. Card Identity (PCI ID, Never Bare Index)

Identify cards via `/sys/class/drm/cardN/device/{vendor,device}` and confirm OpenCL mapping from `arcint`'s load log or `clinfo -l`:

| DRM node | PCI ID | Card | `arcint` `--device` (OpenCL `plat:dev`) |
|---|---|---|---|
| `card0` | `8086:e211` | Arc Pro B60, 24 GiB | `GPU.0` / `B60` (`0:0`) |
| `card1` | `8086:e223` | Arc Pro B70, 32 GiB | `GPU.1` / `B70` (`0:1`) |

Both Battlemage cards share OpenCL platform `0`; select one explicitly via `--device B60|B70|GPU.N` or `ZE_AFFINITY_MASK`. Check contention via `fuser /dev/dri/*` and unit state rather than frequency sysfs nodes.

## 3. Checklist

**Before:**
- [ ] Target card idle (`fuser /dev/dri/*` empty, serving units stopped/released).
- [ ] Record timestamp, card name + PCI ID, tree/binary SHA-256 (`dpkg -V arcint` for packages), and ZFS ARC size (ARC is excluded from `MemAvailable`).

**During:**
- One process per leg; fresh process per cell where a prior fault could poison state.
- Hard `timeout -s KILL` on every leg; state the pass/fail gate before measuring.

**After:**
- [ ] Sweep stray processes **by PID** with `SIGKILL` (avoid `pkill -f` patterns matching the SSH command line).
- [ ] Confirm `/dev/dri/*` free, VRAM released, and production units restored.
- [ ] Every reported number names card, depth, KV precision, configuration, and binary.

**If the host freezes:** check the remote netconsole log first to distinguish `global_oom`, kernel panic, and silent hang.
