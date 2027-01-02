(amdgpu-static-simulator)=

# AMDGPU Static Performance Simulator

## Introduction

AMDGPUSim is a standalone AMDGPU static performance simulator library. It
provides cycle-accurate simulation of instruction execution, tracking stalls
from various sources including functional unit contention, memory latencies,
and WMMA co-execution rules. Each function is simulated in a single pass over
its blocks in layout order.

### Enabling the Static Simulator

The `AMDGPUStaticSimulator` pass is off by default and can be enabled with
`-amdgpu-enable-static-simulator`. It currently supports only gfx1250.

```bash
# llc
llc -mtriple=amdgpu12.50 -amdgpu-enable-static-simulator kernel.ll -o kernel.s

# clang
clang ... -mllvm -amdgpu-enable-static-simulator

# Per-instruction trace (requires an assertions build)
llc -mtriple=amdgpu12.50 -amdgpu-enable-static-simulator \
    -amdgpu-static-sim-verbose -debug-only=amdgpu-static-simulator \
    kernel.ll -o kernel.s

# Run only the pass on MIR (the enable flag is not needed)
llc -mtriple=amdgpu12.50 -run-pass=amdgpu-static-simulator \
    -filetype=null kernel.mir
```

The simulator models expert scheduling mode. It emits a warning for functions
where expert scheduling mode is not enabled, because its estimates may be
overly optimistic.

### Expected Output

For each analyzed function, the pass prints a report to stderr in assembly
comment style:

- **Raw Metrics**: instruction, byte, cycle, and stall totals, the stall
  breakdown by source, wait counts, and WMMA co-execution utilization
- **Instruction Breakdown**: counts per instruction class
- **Derived Metrics**: compute IPC and stall ratio
- **Block Metrics**: the same counts and stalls for each block in layout order

For example, a kernel that loads two bf16 matrices and chains two WMMAs
reports:

```text
; ============================================================
; wmma_kernel - STATIC PERFORMANCE ESTIMATE (gfx1250)
; ============================================================
;
; === Raw Metrics (single layout-order traversal) ===
;   Instructions: 24
;   Bytes:        176
;   Cycles:       383
;   Stall:        359
;   FU:7 | DelayAlu:4 | Wait:311 | VaVdst:37
;   Waitcnts:     4
;   WMMA occupancy cycles: 16 | Co-executed: 1 (6%) | Blocked: 0
...
```

With the verbose options, each instruction also prints its class, unit,
latency, stall breakdown, and WMMA window state. See Verbose Logging below.

## Architecture

```text
+--------------------------------------------------------------------+
|                         User Code (Pass/Tool)                      |
+--------------------------------------------------------------------+
|                                                                    |
|                 +------------------+                               |
|                 | MachineInstrInfo |                               |
|                 |  (MIR Adapter)   |                               |
|                 +--------+---------+                               |
|                          |                                         |
|                          |  implements SimInstInfo                 |
|                          v                                         |
|              +-----------------------+                             |
|              |     SimInstInfo       | <-- Abstract Interface      |
|              |  (property queries)   |                             |
|              +-----------+-----------+                             |
|                          |                                         |
|                          v                                         |
|  +--------------------------------------------------------------+  |
|  |                     Simulator Class                          |  |
|  |  +---------+  +----------+  +-----------+  +--------------+  |  |
|  |  | SimInst |  | HWModel  |  |GPUSimState|  | simulateInst |  |  |
|  |  +---------+  +----------+  +-----------+  +--------------+  |  |
|  |                    owns GPUSimState                          |  |
|  +--------------------------------------------------------------+  |
|                                                                    |
+--------------------------------------------------------------------+
```

## Core Library

The core library, `LLVMAMDGPUSim`, contains the simulator logic with no
dependencies on LLVM CodeGen or MC layers.

### Simulator Interface

- **`SimInst`**: a lightweight handle on one source instruction, carrying the
  few properties the simulator reads most often.
- **`SimInstInfo`**: the interface through which the simulator learns about
  an instruction: how long it occupies its unit, what it waits on, and how it
  can co-execute with WMMA. The simulator never inspects instructions
  directly, so a new instruction source only needs a new implementation of
  this interface.
- **`HWModel`**: per-target hardware limits, such as memory queue depths.
- **`GPUSimState`**: the simulation state owned by `Simulator`, such as the
  current cycle, busy units, pending memory operations, and the active WMMA
  window. Tools can read it but not change it.
- **`InstrSimInfo`**: the result for one instruction: its stall cycles, the
  main reason, and how the stall splits across sources.
- **`Simulator`**: runs the simulation. It is fed one instruction at a time,
  advances its internal state, and reports how long the instruction stalled
  and why.
- **`MachineInstrInfo`**: the MIR adapter, which implements `SimInstInfo` for
  `MachineInstr`. It lives in the AMDGPU backend rather than the core library,
  and draws on the backend's own instruction information, scheduling model,
  and WMMA co-execution rules, so the simulator and the backend scheduler
  share one description of the hardware.

## Static Simulator Pass

`AMDGPUStaticSimulator`, in `AMDGPUStaticSimulator.h` and
`AMDGPUStaticSimulator.cpp`, is a MachineFunction pass added after
branch relaxation in `AMDGPUPassConfig::addPreEmitPass()` when
`-amdgpu-enable-static-simulator` is set. For each function it:
1. skips subtargets without `hasGFX1250Insts()`
2. warns when expert scheduling mode is not enabled
3. creates a `MachineInstrInfo` adapter, a `GFX1250HWModel` from
   `createHWModel()`, and one `Simulator`, then walks the blocks once in
   layout order. Each instruction is passed to `simulateInst()`, with the
   next instruction as lookahead for `s_set_vgpr_msb`
4. aggregates `StaticSimulatorBlockMetrics` per block and for the function
5. prints the `StaticSimulatorReport` to stderr

The pass does not modify the function.

## Stall Reasons

The simulator tracks these stall sources:

| Reason | Description |
|--------|-------------|
| `FU_BUSY` | A functional unit or VALU resource is unavailable |
| `COEXEC_BLOCKED` | A WMMA co-execution window or scaled WMMA `ld_scale` slot blocks issue |
| `LONG_LAT_VALU` | A long-latency VALU waits for the active WMMA window to end |
| `LOLVALU_TRANS_HAZARD` | A TRANS or long-latency VALU must keep two cycles of issue spacing |
| `VA_SSRC_STALL` | A SALU waits for an active VALU or WMMA SGPR read |
| `VA_VDST_WAIT` | The VA_VDST count exceeds the requested `s_waitcnt_depctr` target |
| `WAITCNT` | A wait counter other than VA_VDST has not reached its threshold |
| `DELAY_ALU` | A current or deferred `s_delay_alu` dependency is not ready |
| `MEM_FIFO` | A DS, VMEM, or TDM issue queue is full |
| `MSB_SET_EXPOSED` | An `s_set_vgpr_msb` that is neither fused nor masked costs one cycle |

## Build Configuration

The simulator is built if the AMDGPU backend is enabled with
`LLVM_TARGETS_TO_BUILD`. When the simulator is enabled, a detailed report
containing cycle information prints by default, but the per-instruction trace
(`-amdgpu-static-sim-verbose`) requires an assertions build
(`LLVM_ENABLE_ASSERTIONS`).

## Verbose Logging

With `-amdgpu-static-sim-verbose -debug-only=amdgpu-static-simulator` in an
assertions build, the simulator core prints:

- **Stall result**: `AMDGPU static simulator instruction 18 stall 7`
- **Unit state**: `-> LastVALUCycle = 2`

The pass adds its own logging for:
- Instruction header (cycle, opcode, class, unit, latency):
  `Class: VALU | Unit: VALU | Latency: 5 | ResourceCycles: 1 | Size: 4 bytes`
- Stall breakdown: `Stalls: FU=7 -> Total: 7`
- WMMA occupancy: `Class: WMMA | Unit: XDL | Occupancy: 8 | Window: 9`
- WMMA pattern: `-> WMMA pattern: 0EIIEEIIV`
- WMMA window stage: `-> WMMA[1/9] E OK`
- Active WMMA: `-> ActiveWMMA: cycles 346-355 [back-to-back]`
- Cycle advance: `-> Advancing cycle: 339 -> 346`
- MSB_SET fusion and exposure
- Block and function summaries

## Design Benefits

1. **Clean Separation**: core simulator doesn't know about MachineInstr
2. **Lazy Evaluation**: properties computed on demand, not upfront
3. **Extensibility**: easy to add new instruction sources (e.g., external
   tools)
4. **Small SimInst**: only caches frequently used fields (Class, Latency, Unit)
5. **Minimal Dependencies**: core library only depends on LLVM Support
6. **Encapsulated State**: `Simulator` class owns `GPUSimState`, and users
   inspect it via const ref
7. **Configurable Logging**: simulator verbose output is controlled by
   `SimulatorConfig`, and the pass adds its own per-instruction and summary
   logging

## Future Work

- MC layer support through an `MCInstInfo` adapter
- Per-target latencies: move the target-independent defaults among the
  `GFX1250` constants into a base class, with per-target subclasses such as
  `GFX1250Latency` overriding the values that differ. `getLatencyForClass`
  then becomes a member accessor on that hierarchy.
