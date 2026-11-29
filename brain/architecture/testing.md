# Testing

`mise run test` builds the kernel, then runs pytest over `tests/`.

- **Host-tool tests** call the `token0` package directly.
- **Boot tests** (`tests/conftest.py`, `boot()`) start
  `qemu-system-x86_64 -kernel build/token0.bin -append <options>` with
  `-display none -serial stdio -no-reboot` and
  `-device isa-debug-exit,iobase=0xf4,iosize=4`, KVM and `-cpu host` when
  `/dev/kvm` is usable, `-cpu max` under TCG otherwise. COM1 is the test's
  stdout. The kernel ends the run through the debug-exit port, so a clean
  exit is status 1 and an exception is 255.
- **Tiny model** (Planned, M1): tests that need weights generate a random
  `.t0` with small dimensions, and check the kernel's tokens against the
  numpy reference on it. The real checkpoint is opt-in through
  `TOKEN0_MODEL`.

## Coverage

`scripts/coverage.sh` runs pytest under pytest-cov over `src/token0` with
branch coverage; `--check` fails below `TOKEN0_COVERAGE_FLOOR` (98).
The kernel is not measured yet ([TODO.md](../../TODO.md)).

## Sources

- `tests/`, `scripts/coverage.sh`, `mise.toml`
