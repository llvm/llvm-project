(wave-reconverging-algo)=

# Reconverging Algorithm

## Scope

This document specifies how a thread-level CFG is transformed into a wave-level CFG that  
satisfies the reconverging property ({ref}`wave-reconvergence-property`). It
covers graph construction (`ReconvergeCFGHelper::run`) and the creation of
machine blocks for flow nodes.

Common terms are defined in {ref}`wave-transform`.

## Example

`A` ends in a divergent branch. The node order is `A, B, C, D`.

```text
Thread-level CFG            Wave-level CFG

      A                           A
     / \                          |\
    B   C          ===>           | B
     \ /                          |/
      D                           X  (flow)
                                  |\
                                  | C
                                  |/
                                  D
```

1. `B` is the first successor of `A` in the order, so `B` is the primary  
successor of `A`.
2. At `C`, the edge `B -> D` bypasses `C`. Flow node `X` is inserted, and the
edges `A -> C` and `B -> D` are rerouted through it.
3. `X` is the secondary successor of `A`. `X` is itself divergent, with primary
successor `C` and secondary successor `D`.

## Definitions

Wave node
: A node of the wave-level graph. It is either an *original node*, which mirrors
  an input block, or a *flow node*.

Wave edge
: An edge between two wave nodes. Wave edges form the wave-level CFG.

Lane edge
: A pair that maps an original successor (or predecessor) of a node to the
  adjacent wave node through which it is now reached. Lane edges preserve the
  thread-level control flow while wave edges change.

Node order
: The order in which nodes are processed. An edge is *backward* if its target
  does not come after its source in this order.

Open edge
: For a bound node `N`, an edge from a node before `N` to `N` or to a node after
  `N`.

Open set
: For a node `P` before `N`, the nodes that have an open edge and are reachable
  from `P` through nodes before `N`. `P` itself can be in the set.

Reroute
: To redirect a set of edges through a flow node. The sources branch to the flow
  node, and the flow node branches to the original targets.

Cycle-contiguous DFS post-order
: A DFS post-order traversal of reachable blocks from the function entry with
  three properties: the blocks of every cycle are contiguous with the cycle
  header first, out-of-cycle successors are postponed until the current cycle
  finishes, and successors are pushed onto the DFS stack in reverse so forward
  successor order is preserved. Reversing this order gives the node order used
  for construction and determines each divergent block's default primary
  successor (the successor that comes first in the order).

## Construction

### Step 1: Mirror the input

1. Create one wave node per reachable input block in node order, tagged with
   its cycle. Unreachable blocks are ignored.
2. Mark a node divergent iff its first terminator is `SI_BRCOND` or
   `SI_BRCOND_Z`.
3. For each CFG edge, create a wave edge and a matching lane edge (initially
   1:1).

### Step 2: Prepare cycle boundaries

Walk the nodes in order, tracking the current cycle, and insert preparatory
flow nodes at cycle boundaries. Step 4 removes any that turn out to be
unnecessary.

**Leaving a cycle.** Applies only to the outermost cycle for a header (nested
cycles sharing the same header are handled by the enclosing cycle):

1. Collect all edges from nodes in the cycle targeting the header or any node
   before the header in the order.
2. For each distinct target (processed in descending order), insert one flow
   node right after the cycle and reroute the collected edges to that target
   through it.

This forces lanes to reconverge before taking a backward edge.

**Entering a cycle.** For each entry node of the cycle that has out-of-cycle
predecessors, insert a pre-entry flow node in the parent cycle right before the
header, and reroute all out-of-cycle incoming edges to that entry through it.
This prevents unrelated control flow from being routed through the cycle during
Step 3.

### Step 3: Establish the reconverging property

Assign fresh order indices, then process each node `N` in order:

1. **Classify each predecessor `P` of `N`:**
   - Skip `P` if it is not divergent or if `P -> N` is a backward edge.
   - If `P` has no successor earlier than `N`, `N` is `P`'s primary successor:
     rotate `N` to the front of `P`'s successor list and skip.
   - Otherwise, compute the open set of `P` with bound `N` (using
     `LatestPostDom` links to skip already-reconverged subgraphs).
2. **Group candidates:** place open-set nodes reached by the same predecessor
   into one equivalence class, merging classes that share a node.
3. **Check for bypassing edges:** if every open edge leads to `N`, no flow node
   is needed (`N` already post-dominates these predecessors).
4. **Insert a secondary flow node `F`:** if any open edge bypasses `N` (targets
   a node after `N`), insert `F` in `N`'s cycle right before `N`:
   - Combine all equivalence classes that contain a bypassing edge.
   - Reroute every edge from those candidates targeting `N` or later through
     `F`, updating both wave and lane edges.
   - Mark `F` divergent and secondary, and rotate `N` to the front of `F`'s
     successor list (making `N` its primary successor).
   - Record `F` as `LatestPostDom` for the rerouted root predecessors.
5. **Mark secondary targets:** for each remaining divergent predecessor `P` of
   `N` (excluding `F`), if `P`'s other successor comes before `N`, mark `N`
   secondary and record `N` as `P`'s `LatestPostDom`.

### Step 4: Clean up

Iteratively remove every flow node `F` that has exactly one wave successor `S`:

- Redirect all predecessors' wave and lane edges from `F` to `S` (deduplicating
  if `S` is already a successor).
- Update `S`'s lane predecessors to bypass `F`.
- If `F` is secondary, mark `S` secondary.
- Update any `LatestPostDom` pointers referencing `F` to point to `S`.

Repeat until a fixed point (no single-successor flow nodes remain).

## Applying the Wave Graph

Lane origin analysis ({ref}`wave-lane-mask-creation`) runs between construction
and this step, and can add more flow nodes. This step then applies the graph to
the machine function:

1. Create an empty machine block for each flow node, placed before the block of
the next node in the order.
2. Update the successors of each block to match its wave edges.
3. Update the dominator tree.
4. Recompute cycle information.

## Invariants

After construction:

- Every divergent node with two successors has its primary successor first and
its secondary successor second.
- No flow node has exactly one successor.
- Every lane edge refers to a wave node that is adjacent to its owner.

After this step, the machine CFG and the wave-level graph have the same  
nodes and edges.
