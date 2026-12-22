(wave-reconverging-algo)=

# Reconverging Algorithm

## Scope

This document specifies how a thread-level CFG becomes a wave-level CFG that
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

## Node Order

Nodes are processed in a reverse post-order with two extra guarantees:

- The blocks of every cycle are contiguous.
- The header of a cycle comes before all other blocks of that cycle.

The order decides the primary successor: it is the successor of a divergent node
that comes first in the order.

## Construction

### Step 1: Mirror the input

1. Create one wave node per input block, in node order.
2. Mark a node divergent if its first terminator is `SI_BRCOND` or
   `SI_BRCOND_Z`.
3. For each CFG edge, create a wave edge and a matching lane edge.

### Step 2: Prepare cycles

This step adds flow nodes at cycle boundaries. Step 4 removes the ones that turn
out to be unnecessary.

**Entering a cycle.** For each entry of the cycle that has predecessors outside
the cycle, insert a flow node before the header. Reroute the edges from those
predecessors to the entry through it. This keeps control flow that is unrelated
to the cycle from being routed through the cycle.

**Leaving a cycle.** If several nested cycles share a header, this applies only
to the outermost one.

1. Collect the edges from the cycle's nodes to the header, or to a node before
   the header.
2. For each distinct target, insert one flow node after the cycle's last node.
   Reroute the collected edges to that target through it.

This makes lanes reconverge before they take a backward edge.

### Step 3: Establish the reconverging property

Process each node `N` in order.

1. Examine each predecessor `P` of `N`:
   - Skip `P` if it is not divergent, or if `P -> N` is a backward edge.
   - If no successor of `P` comes before `N`, make `N` the primary successor of
     `P`. Nothing else is needed for `P`.
   - Otherwise, compute the open set of `P` with bound `N`.
2. Merge open sets that share a node into one group.
3. If every open edge found leads to `N`, no flow node is needed: `N` already
   post-dominates these predecessors.
4. Otherwise, some open edge bypasses `N`. Insert a flow node `F` directly before
   `N`:
   - Combine all groups that contain a bypassing edge.
   - Reroute every open edge of the combined group through `F`.
   - Mark `F` divergent and secondary, with `N` as its primary successor.
5. Mark `N` secondary if it is the later successor of a divergent predecessor.

### Step 4: Clean up

Remove each flow node that has exactly one successor, and connect its
predecessors directly to that successor. If the removed node was secondary, its
successor becomes secondary. Repeat until no such flow node remains.

## Flow Node Materialization

Lane origin analysis ({ref}`wave-lane-mask-creation`) runs between construction
and materialization, and can add more flow nodes. Materialization then applies
the graph to the machine function:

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

After materialization, the machine CFG and the wave-level graph have the same
nodes and edges.

## Limitations

- A divergent node whose two successors are the same block is not handled.
- Cycle preparation does not handle nodes that are reachable without passing
  through the cycle header and that have two backward edges.
