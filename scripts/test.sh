#!/usr/bin/env bash
set -euo pipefail

export TOKEN0_ROOT="$PWD"
work=$(mktemp -d "$PWD/build/test.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
export TOKEN0_TEST_DIR="$work"
build/token0 tiny "$work/checkpoint" --seed 3
build/token0 convert "$work/checkpoint" -o "$work/tiny.t0" --ctx 128

flags=()
if [[ -n ${TOKEN0_MODEL:-} ]]; then
  TOKEN0_MODEL=$(realpath -e "$TOKEN0_MODEL")
else
  flags+=(--skip-tag real)
fi
has_iso_tools() {
  local tool
  for tool in grub-file grub-mkrescue xorriso mformat; do
    command -v "$tool" >/dev/null || return 1
  done
}
find_ovmf() {
  local code
  for code in "${TOKEN0_OVMF:-}" /usr/share/edk2/x64/OVMF_CODE.4m.fd \
      /usr/share/OVMF/OVMF_CODE_4M.fd /usr/share/OVMF/OVMF_CODE.fd; do
    if [[ -f $code && -f ${code/CODE/VARS} ]]; then
      export TOKEN0_OVMF="$code"
      return 0
    fi
  done
  return 1
}
if ! has_iso_tools || ! find_ovmf; then
  if [[ ${TOKEN0_REQUIRE_ISO:-} == 1 ]]; then
    echo "The CI boot tests require GRUB, xorriso, mtools and OVMF" >&2
    exit 1
  fi
  has_iso_tools || flags+=(--skip-tag iso)
  flags+=(--skip-tag uefi)
fi
echo "Blood tests ${flags[*]} $*"
cd host
export BLOOD_CPU="${BLOOD_CPU:-native}" BLOOD_JOBS="${BLOOD_JOBS:-2}"
mise x -- blood test --release --timeout 360 "${flags[@]}" "$@"
