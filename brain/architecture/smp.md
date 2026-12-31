# Every core

`kernel/smp.asm`. Runs before the model loads, so buffers can be sized per
worker.

## Start-up

1. The BSP reads MSR `0x1B`: it sets the APIC's global enable if firmware
   left it off, keeps x2APIC mode if firmware chose it (or switches to it
   with `x2apic` when CPUID has it), and otherwise uses the MMIO base
   (mapped uncached with the rest of 3-4 GiB). It software-enables its APIC
   (spurious vector `0xFF`), allocates 64 AP stacks of 32 KiB and the done
   flags (zeroed), and copies the trampoline to `0x8000`. In x2APIC mode
   the ICR, EOI and spurious registers are MSRs `0x830`, `0x80B`, `0x80F`,
   and every AP switches its own APIC to x2APIC too.
2. It works out how many cores to expect (`expected_cpus`): the enabled
   local APIC and x2APIC entries of the ACPI MADT (`kernel/acpi.asm`: the
   RSDP GRUB handed over through Multiboot2, else the one in the EBDA's
   first KiB or `0xE0000-0xFFFFF`, then the RSDT or
   XSDT, every table checksummed and bounds-checked), capped at 64. As in
   Linux, x2APIC entries below ID `0xFF` are ignored when there are local
   APIC entries (some firmware lists those processors twice), and invalid
   IDs never count. Without
   a MADT (QEMU's `-kernel` under UEFI firmware, or a Multiboot 1 loader
   there) it falls back to
   CPUID leaf 1's `EBX[23:16]`, trusted only when HTT is set and it is above
   1; that counts one package only.
3. It starts PIT channel 2 as a running clock (`pit_start`, then
   `pit_clock` reads the latched count, accumulated over wraps, with the
   TSC bracketing the latch), broadcasts INIT to all but itself, waits,
   broadcasts STARTUP (vector 8, so `0x8000`), waits, sends a second
   STARTUP. The waits follow Linux's `smp_set_init_udelay()`: none after
   INIT and 20 us between the STARTUPs on Intel family 6+, AMD 0xF+ and
   Hygon 0x18+; 10 ms and 200 us on anything older (`sipi_delays`).
4. It polls the clock and the online count until every expected core has
   checked in, at most 100 ms. With only CPUID's count, or none, the wait
   also ends once the count has not moved for 10 ms; with CPUID's count
   those 10 ms start only once the first AP has checked in, since a vCPU
   on a busy host can take longer than that to run at all (with the INIT
   delay gone, the window used to start right after STARTUP and some UEFI
   boots came up on one core). Either way it lasts at
   least 2 ms, the TSC calibration window (see Timing). `cpus` = APs
   online + 1; `n_workers` = `cpus`, capped by `threads=`. The clock polls
   give up after 2^24, for boards with the 8254 gated off.
5. **Trampoline** (real mode at `0x8000`): loads the kernel's GDT through a
   pointer inside the trampoline, loads CR0 = PE|ET (so caches are on
   whatever the firmware left in CD/NW), far-jumps to 32-bit code
   (selector `0x18`), enables PAE, loads the kernel's PML4, sets EFER.LME and
   PG, far-jumps to `ap_entry64` in the kernel.
6. **ap_entry64**: takes an id with `lock xadd`, its stack, SIMD state
   (`cpu_enable_simd`), the IDT, enables its APIC, counts itself online, then
   waits for the BSP to publish `n_workers`. An AP whose worker number
   (id + 1) is not below `n_workers` halts for good.

Cores are found by broadcast INIT-SIPI alone; the MADT only says how many
to wait for ([decisions](../decisions/README.md)). On a loaded host a vCPU can
first run 5-20 ms after the STARTUP, which is why a known count is waited
for in full rather than trusting a quiet spell.

## Jobs

- `dispatch(fn)`: stores `fn`, `lock inc job_gen`, sends the wake IPI if any
  worker sleeps, runs `fn(0, n)` itself, then waits until every worker's
  done flag (64 bytes apart) equals the new generation.
- A worker spins on `job_gen` with `pause`; when it changes, it runs
  `fn(worker, n)` and stores the generation in its done flag.
- After about a million idle spins (a few ms) a worker counts itself in
  `sleepers`, checks `job_gen` once more, and halts with interrupts on. The
  wake IPI (vector `0x40`, broadcast) brings it back; the handler only
  writes the APIC EOI. The check after counting closes the race with a
  dispatch that read `sleepers` too early. So a chat waiting for input does
  not keep every host core busy.
- While `warm_on` is set (the BSP waits for a key in `read_line`), an idle
  worker claims 64 KiB of the model at a time from `warm_next` and reads one
  byte of each 4 KiB page, checking `job_gen` between chunks, so a dispatch
  waits at most one chunk. `warm_begin` wakes sleepers for it.
- `share(worker, n, total)` gives `[total * w / n, total * (w + 1) / n)`.

## What is split

| Job | Split | Per worker |
|---|---|---|
| `job_matvec` (the matmuls of a single token, the LM head included) | output rows | nothing: activations are quantised once by the BSP |
| `job_matmat` (the batched matmuls of a prompt block) | output rows | nothing: every token's activations are quantised by the BSP |
| `job_attend` | kv heads, each with its group of query heads for every token of the block, so no two cores read the same cache rows | a scores row (`scores_stride` bytes apart) |

Each output element is computed by exactly one worker with the same
instructions in the same order, so the logits are bit-identical for any
core count (`host/kernel_tests.blood`). RMSNorm, RoPE, the f16 KV store and the
activation quantisation stay on the BSP: they are a few microseconds per
layer.

## Timing

There is no separate calibration: the PIT clock runs from just before the
INIT to the end of the wait for the cores (2 ms at least), and `smp_init`
sets `tsc_hz` = TSC ticks x 1193182 / PIT ticks over that window. Under KVM
on the development machine it lands within 0.03% of the host's refined TSC
calibration. If OUT2 (port `0x61` bit 5) is high when the window closes,
65536 ticks have passed since `pit_start` and a wrap may have gone unseen
(the host descheduled the BSP for more than 55 ms), so the TSC is
calibrated again over a fresh 2 ms window, up to four times.
`put_ms` and `put_rate` print ticks as milliseconds and counts per second.
The boot line reports the TSC (which starts at reset) and the TSC since
`entry32`.

## Sources

- [kernel/smp.asm](../../kernel/smp.asm), [kernel/acpi.asm](../../kernel/acpi.asm), [kernel/boot.asm](../../kernel/boot.asm), [kernel/math.asm](../../kernel/math.asm),
  [kernel/forward.asm](../../kernel/forward.asm), [host/kernel_tests.blood](../../host/kernel_tests.blood)
