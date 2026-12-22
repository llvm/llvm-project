(wave-liveness-fixes)=

# Liveness Fixes

## Scope

Rewiring the CFG creates new paths between blocks. This can invalidate register
definitions and liveness information that were correct for the thread-level CFG.
This document specifies the three fixes that run, in order, after terminators are
rewritten and lane masks are created:

1. Add missing dominating definitions of virtual registers.
2. Recompute block live-ins.
3. Repair physical registers clobbered by register masks.

The function is not in SSA form at this point: a virtual register can have
several definitions.

## Example

`v` is defined in both `B` and `C`, and used in `D`.

```text
Thread-level CFG            Wave-level CFG

      A                           A   v = IMPLICIT_DEF   (added)
     / \                          |\
    B   C   v = ...               | B   v = ...
     \ /                          |/
      D     use v                 X   (flow)
                                  |\
                                  | C   v = ...
                                  |/
                                  D   use v
```

In the thread-level CFG, every path to `D` defines `v`. In the wave-level CFG, the
path `A -> X -> D` bypasses both definitions. Fix 1 adds a definition in `A`.

## Fix 1: Missing Dominating Definitions

**Requirement:** every use of a virtual register is dominated by at least one of
its definitions. Uses marked `undef`, debug uses, and registers without any
definition are exempt.

**Fix:** if a register has a use that violates the requirement:

1. Find the nearest common dominator of all blocks that define the register and
   all blocks with a violating use.
2. Insert an `IMPLICIT_DEF` of the register before the first terminator of that
   block.

`IMPLICIT_DEF` produces an undefined value. One definition is enough for all
violating uses of the register.

:::{note}
The undefined value is expected to be harmless, because lanes that bypass the
original definition should not be active at the use. The source does not state
this rationale, so it still needs to be confirmed.
:::

## Fix 2: Live-In Recomputation

**Requirement:** the physical-register live-ins of every block match the rewired
CFG.

**Fix:** recompute the live-ins of all blocks in post-order, and repeat until
nothing changes. Blocks whose live-ins changed are recorded for Fix 3.

## Fix 3: Registers Clobbered by Register Masks

A register mask, typically on a call, lists the physical registers that the
instruction clobbers. After rewiring, a register can be live across such an
instruction even though the instruction clobbers it.

**Requirement:** a register that is live after an instruction with a register
mask is either preserved by the mask or defined by that instruction.

**Fix:** only blocks whose live-ins changed in Fix 2, and their predecessors, are
checked. For each such block that contains a register mask:

1. Start with the registers that are live out of the block, and track liveness
   backward up to the first register mask.
2. At each register mask, collect the live registers that violate the
   requirement. Reserved registers are ignored.
3. Drop every register that has a super-register in the collected set.
4. Insert an `IMPLICIT_DEF` of each remaining register before the first
   terminator of the block, in register-number order.

The new definition ends the live range that crossed the register mask.

## Result

After the three fixes:

- Every non-exempt use of a virtual register has a dominating definition.
- Physical-register liveness is consistent with the wave-level CFG.
