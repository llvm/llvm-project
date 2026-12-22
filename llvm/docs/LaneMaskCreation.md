(wave-lane-mask-creation)=

# Lane Mask Creation

## Scope

This document specifies how terminators are rewritten for the wave-level CFG, and
how the lane masks written to `EXEC` are computed. The wave-level CFG itself is
specified in {ref}`wave-reconverging-algo`.

The work is split into two phases:

1. **Lane origin analysis** (`ControlFlowRewriter::prepareWaveCfg`) records where
   the lanes of each block come from. It runs before flow blocks are created in
   the machine function.
2. **Rewrite** (`ControlFlowRewriter::rewrite`) replaces terminators and emits
   lane mask instructions. It runs after the wave graph is applied to the
   machine function.

Common terms are defined in {ref}`wave-transform`.

## Example

This is the diamond from {ref}`wave-reconverging-algo`. `A` branches to `B` if
`cond` is true, and to `C` otherwise. `X` is a flow block.

```text
A:  prim_B   = cond & EXEC
    prim_C   = prim_B ^ EXEC
    rejoin_X = EXEC ^ prim_B
    EXEC     = prim_B
    if EXEC == 0 goto X, else goto B

B:  ...
    goto X

X:  EXEC     = EXEC | rejoin_X
    rejoin_D = EXEC ^ prim_C
    EXEC     = prim_C
    if EXEC == 0 goto D, else goto C

C:  ...
    goto D

D:  EXEC     = EXEC | rejoin_D
```

`prim_C` is computed in `A`, where the condition is known, and used in `X`, where
the wave branches to `C`.

## Definitions

Lane target
: An original block that lanes branch to in the thread-level CFG.

Origin
: A node from which lanes leave for a lane target, together with the condition
  under which they do. In the example, `A` is the origin of both `B` and `C`.

Origin branch
: A node whose wave-level branch leads to a lane target. In the example, `A` is
  the origin branch of `B`, and `X` is the origin branch of `C`.

Implicit condition
: A condition given by a branch opcode, such as `S_CBRANCH_SCC1`,
  `S_CBRANCH_VCCNZ`, or `S_CBRANCH_EXECZ`.

Explicit condition
: A condition held in a lane mask register.

Initialization block
: The block where an accumulator is first set to zero. It is the nearest common
  dominator of all blocks that use the accumulator. If that block is in a cycle,
  a dominating block outside the outermost cycle is used instead.

## Phase 1: Lane Origin Analysis

### Rule 1.1: Divergent nodes

A divergent node with two successors is a divergent origin branch of the lane
target that it reaches through its primary successor.

### Rule 1.2: Origins

A node is recorded as an origin of each of its lane targets:

| Original branch | Condition |
| --- | --- |
| Unconditional branch or fall-through | None: all active lanes |
| `SI_BRCOND` | The register for the branch target, and its inverse for the other target |
| `SI_BRCOND_Z` | The inverse of the register for the branch target, and the register for the other target |
| Uniform conditional branch | The implicit condition of the opcode |
| `INLINEASM_BR` | None: conservatively all active lanes |

Uniform nodes that still have two successors follow Rule 1.3 instead.

### Rule 1.3: Uniform nodes with two successors

Such a node is a uniform origin branch of both lane targets. Each of its lane
edges is handled as follows:

- **Direct edge to the lane target:** no origin is needed.
- **Edge to a flow node with several lane successors:** the edge is split with a
  new flow node, which becomes the origin. The new node is reached only by lanes
  headed for that target.
- **Edge to any other flow node:** that flow node becomes the origin.

## Phase 2: Terminator Rewrite

### Rule 2.1: Remove original terminators

Terminators are removed from the end of every block that is not an exit block.
Removal stops at the first terminator that must be kept:

- terminators that manage `EXEC`,
- hardware-managed branches (`S_SUBVECTOR_LOOP_BEGIN`, `S_SUBVECTOR_LOOP_END`),
- kill terminators, which a later pass lowers.

New branches reuse the debug location of the original branch.

### Rule 2.2: Emit new branches

| Node | Emitted branches |
| --- | --- |
| One successor | `S_BRANCH`, unless the block ends in a kept `EXEC` terminator |
| Two successors, hardware-managed branch | None: the original branch is kept |
| Two successors, uniform | The original conditional branch, then `S_BRANCH` to the other successor |
| Two successors, divergent | Emitted with the `EXEC` update (Rule 3.4) |

### Rule 2.3: `INLINEASM_BR`

`INLINEASM_BR` is not a terminator, so it is not removed. If its indirect target
is no longer a successor of the block, it is redirected to the wave successor
that leads to that target. The indirect-target flags of both blocks are updated.

(wave-lane-mask-instr)=

## Phase 2: Lane Masks

Every lane target with at least one divergent origin branch gets a primary
accumulator. Every secondary node gets a rejoin accumulator.

### Rule 3.1: Primary accumulator

- **Written** at each origin, with the lanes that leave for the target.
- **Read** at each divergent origin branch, where it is copied to `EXEC`.

### Rule 3.2: Contribution of an origin

An origin contributes the active lanes for which its condition holds. Masking
with `EXEC` is skipped when the condition is known to be a subset of `EXEC`:

| Condition relative to `EXEC` | Contribution | If inverted |
| --- | --- | --- |
| Equal to `EXEC` | `EXEC` | `0` |
| Zero | `0` | `EXEC` |
| Subset of `EXEC` | `cond` | `cond ^ EXEC` |
| Unknown | `cond & EXEC` | `(cond & EXEC) ^ EXEC` |

An implicit condition is the same for all lanes, so it contributes either `EXEC`
or `0`. `SCC` and `VCC` conditions select between the two at run time.

The contribution is OR-ed into the accumulator if the accumulator may already
hold lanes at that point. Otherwise, it overwrites the accumulator.

### Rule 3.3: Accumulator resets

An accumulator must not carry lanes over from an earlier use, such as a previous
cycle iteration. It can be reset to zero at these points:

| Accumulator | Reset points |
| --- | --- |
| Primary | Start of the initialization block, start of the lane target, end of each divergent origin branch |
| Rejoin | Start of the initialization block, start of the secondary node |

A dataflow analysis (`ResetUpdater`) finds which writes reach each read. A reset
is emitted only if it reaches a read that a non-zero write can also reach. If
only resets reach a read, the value there is known to be zero, and the
instructions are simplified instead.

No resets are needed in these cases:

- **Primary:** the target has a single origin, which is outside all cycles and
  dominates every divergent origin branch.
- **Rejoin:** the secondary node has a single divergent predecessor that
  dominates it, and both are outside all cycles or in the same reducible cycle
  that has no parent or child cycles.

### Rule 3.4: `EXEC` update at a divergent branch

At the end of each divergent origin branch:

1. Copy the primary accumulator to `EXEC`.
2. If `EXEC` is zero, branch to the secondary successor.
3. Otherwise, branch to the primary successor.

If the accumulator is known to be zero, `EXEC` is set to zero directly.

If the accumulator must also be reset here, it is copied to a temporary register
first, and `EXEC` is set from the temporary.

### Rule 3.5: Rejoin at a secondary node

1. Each divergent predecessor for which the node is the secondary successor adds
   `EXEC ^ primary accumulator` to the rejoin accumulator. These are the active
   lanes that do not take the primary successor. This happens before the
   predecessor updates `EXEC`.
2. At its start, the secondary node ORs the rejoin accumulator into `EXEC`. This
   is skipped if the accumulator is known to be zero.

## Instruction Placement

Instructions are placed in each block in this order:

| Position | Instructions |
| --- | --- |
| Block start, after PHIs | 1. Restore `EXEC` from the rejoin accumulator |
| | 2. Reset accumulators |
| Block end | 3. Contributions to primary accumulators, implicit conditions first |
| | 4. Contributions to rejoin accumulators |
| | 5. `EXEC` update and branches |

The order matters:

- `EXEC` is restored before the rejoin accumulator is reset.
- Contributions use the value of `EXEC` from before the update.
- Implicit conditions that depend on `SCC` are read before any instruction
  overwrites `SCC`.

When a contribution is a plain copy, the register allocation hints of its source
are passed on to the accumulator, if the accumulator has a single definition.

## Invariants

- This stage writes `EXEC` only at the start of secondary nodes and at the end of
  divergent nodes.
- On entry to a primary successor from its divergent predecessor, `EXEC` is
  non-zero and equals the primary accumulator.
- After the restore, a secondary node has regained every lane that its divergent
  predecessors set aside.
