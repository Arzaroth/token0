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
2. Broadcast INIT to all but itself, 10 ms, broadcast STARTUP (vector 8, so
   `0x8000`), 200 us, a second STARTUP. Delays are PIT channel 2 one-shots
   (`pit_wait`).
3. It waits, 1 ms at a time and at most 100 ms, until as many cores as
   CPUID leaf 1 reports (`EBX[23:16]`, trusted only when HTT is set and it
   is above 1) have checked in, or until the count has not moved for 10 ms.
   `cpus` = APs online + 1; `n_workers` = `cpus`, capped by `threads=`.
   PIT waits give up after 2^24 polls, for boards with the 8254 gated off.
4. **Trampoline** (real mode at `0x8000`): loads the kernel's GDT through a
   pointer inside the trampoline, loads CR0 = PE|ET (so caches are on
   whatever the firmware left in CD/NW), far-jumps to 32-bit code
   (selector `0x18`), enables PAE, loads the kernel's PML4, sets EFER.LME and
   PG, far-jumps to `ap_entry64` in the kernel.
5. **ap_entry64**: takes an id with `lock xadd`, its stack, SIMD state
   (`cpu_enable_simd`), the IDT, enables its APIC, counts itself online, then
   waits for the BSP to publish `n_workers`. An AP whose worker number
   (id + 1) is not below `n_workers` halts for good.

Broadcast INIT-SIPI needs no ACPI parsing and works under QEMU and on most
boards; the MADT would give the exact list ([decisions](../decisions.md)).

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
- `share(worker, n, total)` gives `[total * w / n, total * (w + 1) / n)`.

## What is split

| Job | Split | Per worker |
|---|---|---|
| `job_matvec` (every matmul, the LM head included) | output rows | nothing: activations are quantised once by the BSP |
| `job_attend` | query heads | a scores row (`scores_stride` bytes apart) |

Each output element is computed by exactly one worker with the same
instructions in the same order, so the logits are bit-identical for any
core count (`tests/test_smp.py`). RMSNorm, RoPE, the KV copy and the
activation quantisation stay on the BSP: they are a few microseconds per
layer.

## Timing

`tsc_calibrate` counts TSC ticks over 10 ms of PIT channel 2.
`put_ms` and `put_rate` print ticks as milliseconds and counts per second.
The boot line reports the TSC (which starts at reset) and the TSC since
`entry32`.

## Sources

- `kernel/smp.asm`, `kernel/boot.asm`, `kernel/math.asm`, `kernel/forward.asm`,
  `tests/test_smp.py`
