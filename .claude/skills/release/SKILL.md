---
name: release
description: Cut a token0 release, the whole shebang - docs sweep (CHANGELOG, README, ROADMAP ticks, brain), version bump in pyproject.toml, gate, commit, annotated tag, push, then a GitHub release carrying the kernel binary. Use when the user says "cut a release", "release", or "the whole release shebang".
---

# Release shebang

Everything between "the code is done" and "the release exists". There is no
release workflow yet: the kernel and the ISOs are built and attached by
hand.

## 1. Pre-flight

- Working tree clean, on `master`, up to date with origin.
- Find the previous version: `git describe --tags --abbrev=0` (tags are
  `vX.Y.Z`; the first release has none, diff against the root commit).
- Pick the next semver. While token0 is 0.x: minor for a milestone or a
  user-visible feature, patch for fix-only.

## 2. Docs sweep (review everything against `git diff v<last>..HEAD`)

- **CHANGELOG.md `[Unreleased]`** must cover every user-visible change since the
  last tag. Keep a Changelog categories: Added / Changed / Fixed / Removed.
- **README.md**: the status line, the usage examples, the command line options.
- **ROADMAP.md**: tick the items this release ships (`- [x]`), keeping their
  decision notes.
- **brain/**: every shipped feature has its doc and index rows (the **brain**
  skill); no shipped subsystem is still marked `(Planned)`.
- Commit the docs sweep as `[master] docs(release): ...`.

## 3. Bump, gate, tag

```bash
v=<x.y.z>
sed -i "s/^version = \".*\"/version = \"$v\"/" pyproject.toml
uv lock
# CHANGELOG: rename [Unreleased] to "## [$v] - $(date +%F)" and open a new empty [Unreleased]
mise run check
grep -a -o "token0 $v" build/token0.bin
git commit -am "[master] chore(release): $v"
git tag -a "v$v" -m "token0 $v"
git push origin master --follow-tags
```

If the gate fails, `git checkout -- pyproject.toml uv.lock CHANGELOG.md`, fix
the cause, start again.

## 4. Publish

Releases live on GitHub (the push mirror). Wait for the mirror to carry the tag
(`gh api repos/Arzaroth/token0/git/refs/tags/v$v`), then:

```bash
cp build/token0.bin "build/token0-$v.bin"
awk -v v="$v" '$0 ~ "^## \\[" v "\\]" {f=1; next} /^## \[/ {f=0} f' CHANGELOG.md > build/notes.md
for m in 0.6b 1.7b; do
  scripts/iso.sh "models/qwen3-$m.t0" -o "build/token0-$v-qwen3-$m.iso"
done
(cd build && sha256sum "token0-$v.bin" token0-$v-qwen3-*.iso > SHA256SUMS)
gh release create "v$v" -R Arzaroth/token0 -t "token0 $v" -F build/notes.md \
  "build/token0-$v.bin" build/token0-$v-qwen3-*.iso build/SHA256SUMS
```

The ISOs need the converted models in `models/` (`token0 convert`) and the
ISO tools (see `scripts/iso.sh --help`). Each is under GitHub's 2 GiB asset
limit. Boot each one before publishing: it reaches the chat prompt and
answers a question.

## 5. Verify

- `git tag -l 'v*' | tail -1` and the `version` in `pyproject.toml` agree.
- `gh release view "v$v" -R Arzaroth/token0` lists the binary, both ISOs and
  `SHA256SUMS`.
- The binary boots: `qemu-system-x86_64 -enable-kvm -cpu host -kernel build/token0-$v.bin -append exit -display none -serial stdio -device isa-debug-exit,iobase=0xf4,iosize=4` prints `token0 $v`.
