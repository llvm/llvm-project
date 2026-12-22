(wave-transform)=

# AMDGPU Wave Transform

## Introduction

In a diamond CFG (`A -> B -> D`, `A -> C -> D`) with a 4-lane wave
(`L0, L1, L2, L3`), a branch at `A` is *divergent* if lanes take different
paths—for example, `L0, L1` take `B` while `L2, L3` take `C`.

```text
Thread-level CFG                         Wave-level CFG

       A  [L0,L1,L2,L3]                      A  [L0,L1,L2,L3]
      / \                                    |\
[L0,L1] [L2,L3]                              | B  [L0,L1]
    /     \                                  |/
   B       C                ===>             X  [L0,L1,L2,L3]  (flow)
    \     /                                  |\
     \   /                                   | C  [L2,L3]
      \ /                                    |/
       D  [L0,L1,L2,L3]                      D  [L0,L1,L2,L3]
```

AMDGPU hardware executes a wave's lanes in lockstep with a single program
counter, so the wave cannot follow `B` and `C` simultaneously. Instead, it
steps through one path at a time with `EXEC` masking out lanes not on that
path, and relies on *reconvergence points* where masked-out lanes are restored
so the wave can execute `C` and rejoin at `D`.

The AMDGPU Wave Transform (`AMDGPUWaveTransform`) rewrites a thread-level CFG
into this wave-level CFG in three parts:

- **Reconvergence:** restructures the CFG so every divergent branch has a
reconvergence point ({ref}`wave-reconverging-algo`).
- **Lane mask creation:** emits scalar lane masks and `EXEC` updates to
activate the right lanes on each path ({ref}`wave-lane-mask-creation`).
- **Liveness fixes:** restores dominating definitions and physical-register liveness
after CFG rewiring ({ref}`wave-liveness-fixes`).

The terms *uniform* and *divergent* follow {doc}`ConvergenceAndUniformity`.

## Terminology

```text
Reconverging pattern in a wave-level CFG:

  Divergent Pred
       |\
       | \
       |  PrimSucc
       | /
       |/
    SecSucc
```

Thread-level CFG
: Control flow is per lane; different lanes can take different successors at a
  divergent branch.

Wave-level CFG
: Control flow is per wave; all lanes follow the same branch together, similar
  to a scalar (CPU-like) CFG. Also called a *reconverged CFG*.

Lane mask accumulator
: A scalar register with one bit per lane in the wave.

`EXEC`
: The lane mask of currently active lanes. Instructions affect only lanes whose
  bit is set in `EXEC`.

Divergent block
: A block terminated by a divergent conditional branch (`SI_BRCOND` or
  `SI_BRCOND_Z` in the input).

Uniform block
: A block that is not divergent. Its conditional branches, if any, evaluate to
  the same outcome for all lanes in the wave.

Primary successor (`PrimSucc`)
: The successor of a divergent block in a wave-level CFG taken when at least
  one lane follows it.

Secondary successor (`SecSucc`)
: The other successor of a divergent block in a wave-level CFG. It
  post-dominates the block and serves as its reconvergence point: lanes that do
  not take `PrimSucc` are saved in its rejoin accumulator and restored to
  `EXEC` upon reaching `SecSucc`.

Flow node / flow block
: A block inserted by the transform with no counterpart in the input. Flow
  nodes provide a secondary successor for divergent branches or a single entry
  or exit point for cycles.

Primary accumulator
: The lane mask accumulator holding the lanes moving from `Divergent Pred` to
  `PrimSucc`. It is written to `EXEC` at the end of `Divergent Pred`.

Rejoin accumulator
: The lane mask accumulator holding the lanes that do not move from
  `Divergent Pred` to `PrimSucc`. It is OR-ed back into `EXEC` at the start of
  `SecSucc`.

## Inputs and Outputs

The pass requires:

1. A machine function in thread-level form, with `SI_BRCOND` and `SI_BRCOND_Z`
   terminators for divergent branches and the uniform branch opcodes described
   in {ref}`wave-lane-mask-creation`.
2. A machine dominator tree and machine cycle information for the function.

On completion, the pass guarantees:

- The CFG is in wave-level form and satisfies the reconverging property
  ({ref}`wave-reconvergence-property`).
- Terminators are replaced by wave-level branches, and `EXEC` is managed as
  described in {ref}`wave-lane-mask-creation`.
- Dominating definitions and physical-register liveness are consistent with the new CFG
  ({ref}`wave-liveness-fixes`).
- The dominator tree and cycle information reflect the new CFG.
- The `WaveCFG` property is set in the machine function info.

If the function has at most one block, the pass leaves the CFG unchanged and
sets the `WaveCFG` property.

(wave-reconvergence-property)=

## The Reconverging Property

The transform establishes the following property:

> Every divergent block has exactly two successors; one of them post-dominates
> the block and is called the *secondary successor*.

Once a wave splits at a divergent block, it is guaranteed to reach the
secondary successor, where the lanes saved in the rejoin accumulator are
restored to `EXEC`.

## Pipeline Stages

The pass runs the following stages in order:

| Stage | Responsibility | Spec |
| --- | --- | --- |
| 1. Reconverging CFG construction | Build the wave-level graph and insert flow nodes | {ref}`wave-reconverging-algo` |
| 2. Lane origin analysis | Record, for each block, which lanes reach it and under which condition | {ref}`wave-lane-mask-creation` |
| 3. Flow block materialization | Create machine blocks for flow nodes, update successors, and recompute cycle information | {ref}`wave-reconverging-algo` |
| 4. Terminator rewrite and lane mask creation | Replace terminators and emit lane mask instructions | {ref}`wave-lane-mask-creation` |
| 5. Liveness repairs | Restore dominating definitions and physical-register liveness | {ref}`wave-liveness-fixes` |

Stages 1 and 2 modify only the wave-level graph. Stage 3 materializes those
changes into the machine function's blocks, and Stages 4 and 5 operate on the
rewired function.

## Debugging

- The `amdgpu-wave-transform-print-final` option prints the final wave-level CFG.
- The `amdgpu-wave-transform` debug type enables debug output.
