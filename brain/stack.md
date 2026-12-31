# Stack

- **Kernel**: NASM 2.16 (`conda:nasm` through mise), one flat binary
  assembled from `kernel/token0.asm`, which includes the other files. No
  linker: `org 0x100000`, code and data in `.text`, zeroed state in `.bss`.
  Built with `-Werror` (minus the section-crossing relocation warnings a flat
  binary with a `.bss` always raises).
- **Host tools** use Blood and Clang to compile `host/` into `build/token0`.
- **Tests** use Blood with committed vectors. Only the optional generator uses
  uv, Python, NumPy and Hugging Face. The shared repository checks use their own Python tools.
- **Emulator**: `qemu-system-x86_64` from the system, KVM when available.

## Tasks

| Task | Does |
|---|---|
| `mise run build` | `build/token0` and `build/token0.bin` |
| `mise run test` | build and run the Blood suite, including QEMU boot tests |
| `mise run golden` | regenerate tiny model vectors with the locked oracle |
| `mise run fmt` | ruff format and fixes |
| `mise run coverage` | kcov and jq for the Blood CLI (`scripts/coverage.sh`) |
| `mise run iso MODEL.t0` | `build/token0.iso`, a bootable BIOS + UEFI image (`scripts/iso.sh`) |
| `mise run check` | repository checks, formatting, lint and build |
| `mise run gate` | committed branch checks including tests and coverage |

## CI

`.github/workflows/ci.yml` on GitHub Actions (`ubuntu-latest`): installs the
mise toolchain, QEMU, GRUB for BIOS and UEFI, xorriso, mtools and OVMF,
opens `/dev/kvm` to the runner user, builds kcov and runs `.repo/lint` and `.repo/test`.
The baseline and evidence workflows run separately.

## Sources

- [mise.toml](../mise.toml), [pyproject.toml](../pyproject.toml), [.python-version](../.python-version), [.github/workflows/ci.yml](../.github/workflows/ci.yml),
  [scripts/coverage.sh](../scripts/coverage.sh)
