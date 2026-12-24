# 'xegpu' Dialect

The XeGPU dialect models the parts of the Intel Xe GPU instruction set that
matter for high-performance tensor kernels and that the generic dialects do not
cover, such as systolic matrix multiply (DPAS), 2D block load and store, and
structured access to shared local memory (SLM). It is a bridge dialect: it
operates on `memref` and `vector` values, is used together with the `arith`,
`math`, `vector`, `scf` and `gpu` dialects, and lowers to the
[`xevm`](XeVMDialect.md) dialect.

This document explains the design of the operations and of the layout
attributes, which let the same operations describe a computation at workgroup,
subgroup or lane level. The reference for each operation, attribute and type
[follows](#operations).

[TOC]

## Programming Levels

XeGPU operations can be used at three levels. They differ in whose data a
`vector` value represents:

| Level | A `vector` value holds | Distribution is described by |
|-------|------------------------|------------------------------|
| Workgroup | the data of the whole workgroup | `sg_layout`, `sg_data` |
| Subgroup | the data of one subgroup | `inst_data`, `lane_layout`, `lane_data` |
| Lane (work-item) | the data of one lane | nothing, the IR is already distributed |

A producer chooses the level at which it enters the dialect, depending on how
much of the distribution it wants to delegate. The lowering then moves the IR
down one level at a time:

```
Vector dialect
    |  convert-vector-to-xegpu
    v
Workgroup level
    |  xegpu-wg-to-sg-distribute     uses sg_layout, sg_data
    v
Subgroup level
    |  xegpu-blocking                uses inst_data
    |  xegpu-sg-to-lane-distribute   uses lane_layout, lane_data
    v
Lane level
    |  convert-xegpu-to-xevm
    v
XeVM
```

A producer that emits the `vector` dialect can use `convert-vector-to-xegpu` to
enter XeGPU. The pass converts memory accesses such as `vector.transfer_read`
and `vector.gather`, and matrix multiplications written as `vector.contract`, to
XeGPU operations. Other `vector` operations stay as they are.

Before each distribution step, `xegpu-propagate-layout` completes the layouts
that the step needs. The `gpu-lower-to-xevm-pipeline` pipeline runs the whole
sequence. Its `xegpu-op-level` option selects the entry level, and
`enable-vector-to-xegpu` adds the conversion from the `vector` dialect, which is
off by default.

### Workgroup Level

At workgroup level, the producer writes the computation on large vectors, as if
a single thread executed it, and attaches layouts that say how the data is
divided among subgroups. In this example, 32 subgroups together update one
256x256 tile of C:

```mlir
#a = #xegpu.layout<sg_layout = [8, 4], sg_data = [32, 32], inst_data = [8, 16]>
#b = #xegpu.layout<sg_layout = [8, 4], sg_data = [32, 64], inst_data = [16, 16]>
#c = #xegpu.layout<sg_layout = [8, 4], sg_data = [32, 64], inst_data = [8, 16]>

%ta = xegpu.create_nd_tdesc %A
  : memref<256x256xf16> -> !xegpu.tensor_desc<256x32xf16>
%tb = xegpu.create_nd_tdesc %B
  : memref<256x256xf16> -> !xegpu.tensor_desc<32x256xf16>
%tc = xegpu.create_nd_tdesc %C
  : memref<256x256xf32> -> !xegpu.tensor_desc<256x256xf32>

%a = xegpu.load_nd %ta[0, 0] <{layout = #a}>
  : !xegpu.tensor_desc<256x32xf16> -> vector<256x32xf16>
%b = xegpu.load_nd %tb[0, 0] <{layout = #b}>
  : !xegpu.tensor_desc<32x256xf16> -> vector<32x256xf16>
%c = xegpu.load_nd %tc[0, 0] <{layout = #c}>
  : !xegpu.tensor_desc<256x256xf32> -> vector<256x256xf32>

// %d = %a * %b + %c
%d = xegpu.dpas %a, %b, %c <{layout_a = #a, layout_b = #b, layout_cd = #c}>
  : vector<256x32xf16>, vector<32x256xf16>, vector<256x256xf32>
    -> vector<256x256xf32>
xegpu.store_nd %d, %tc[0, 0] <{layout = #c}>
  : vector<256x256xf32>, !xegpu.tensor_desc<256x256xf32>
```

### Subgroup Level

At subgroup level, the vectors are the tiles of one subgroup, and the layouts
describe how a tile is split into instructions and lanes. There is no
`sg_layout`. This is the part of the workgroup-level example that one subgroup
executes, where `%i` and `%j` are the offsets of its tile of C:

```mlir
#a = #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [1, 1]>
#b = #xegpu.layout<inst_data = [16, 16], lane_layout = [1, 16], lane_data = [2, 1]>
#c = #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [1, 1]>

%a = xegpu.load_nd %ta[%i, 0] <{layout = #a}>
  : !xegpu.tensor_desc<32x32xf16> -> vector<32x32xf16>
// %b and %c are loaded in the same way.
%d = xegpu.dpas %a, %b, %c <{layout_a = #a, layout_b = #b, layout_cd = #c}>
  : vector<32x32xf16>, vector<32x64xf16>, vector<32x64xf32>
    -> vector<32x64xf32>
```

`xegpu-blocking` splits this `dpas` into 32 instructions, each of which updates
an 8x16 block of C from an 8x16 block of A and a 16x16 block of B. Each of the
16 lanes then owns one column of every block. For B, `lane_data = [2, 1]` keeps
pairs of rows together, as DPAS requires for 16-bit types.

### Lane Level

A producer that already does its own distribution can emit lane-level XeGPU
directly. Layouts are not used. Each vector is the fragment owned by one lane.
The producer also selects hardware features itself, for example by setting
`packed` or `transpose` on `xegpu.load_nd`. At the higher levels, the lowering
pipeline makes these choices.

```mlir
// Each of the 16 lanes receives one column of the 8x16 block.
%0 = xegpu.load_nd %tdesc[0, 0]
  : !xegpu.tensor_desc<8x16xf32> -> vector<8xf32>

// Load with VNNI packing, as needed by the B operand of DPAS.
%1 = xegpu.load_nd %tdesc_b[0, 0] <{packed}>
  : !xegpu.tensor_desc<16x16xf16> -> vector<16xf16>
```

`packed` and `transpose` are only valid at lane level. At the higher levels,
write a plain load, followed by `vector.transpose` if the data must be
transposed.

Compared with emitting XeVM directly, lane-level XeGPU keeps memory descriptors
and native element types such as `f4E2M1FN`, where XeVM works on pointers and
integer storage types.

## Operation Design

### Memory Descriptors

Block accesses go through a descriptor, which separates *what* memory is
accessed from *which part* of it an operation reads or writes. There are two
descriptor types, because global memory and SLM are accessed by different
instructions and need different information:

*   `!xegpu.tensor_desc`, created by `xegpu.create_nd_tdesc`, describes a block
    of global memory that is accessed by the block load, store and prefetch
    instructions. It is used by `load_nd`, `store_nd` and `prefetch_nd`.
*   `!xegpu.mem_desc`, created by `xegpu.create_mem_desc`, describes a matrix
    held in SLM. Its optional `#xegpu.mem_layout` gives the `stride` and `block`
    with which the matrix is arranged in the buffer. It is used by `load_matrix`
    and `store_matrix`.

### Anchor Operations

Only some operations accept a layout from the producer. They are called *anchor
operations* and implement `AnchorLayoutInterface`. The layouts of all other
values are derived from them.

| Anchor operation | Layout attributes | Purpose |
|------------------|-------------------|---------|
| `dpas` | `layout_a`, `layout_b`, `layout_cd` | Matrix multiply-accumulate |
| `dpas_mx` | as `dpas`, plus `layout_a_scale`, `layout_b_scale` | Matrix multiply-accumulate on microscaling (MX) types |
| `load_nd`, `store_nd`, `prefetch_nd` | `layout` | Block access to global memory |
| `load`, `store`, `prefetch` | `layout` | Gather, scatter and scattered prefetch |
| `load_matrix`, `store_matrix` | `layout` | Block access to SLM |
| `atomic_rmw` | `layout` | Atomic read-modify-write |
| `convert_layout` | `input_layout`, `target_layout` | Change, or pin, the layout of a value |

Operations that are not anchors can be used at workgroup and subgroup level as
well. The producer does not give them a layout. Instead, layout propagation
derives one from the anchors and attaches it to the operation temporarily, for
the distribution passes to use. This applies to `create_nd_tdesc`, whose layout
is recorded in the result type, and to operations from other dialects, such as
`arith`, `math` and `vector`. Operations that do not produce distributed data,
such as `fence` and the named barrier operations, need no layout.

### Layout Propagation

`xegpu-propagate-layout` walks the IR backward, from the users of a value to its
definition. An anchor requests a layout for its operands, and each operation in
between translates the layout of its result into layouts for its operands:
elementwise operations pass it through, `vector.transpose` permutes it, and
`vector.multi_reduction` and `vector.broadcast` add or remove dimensions.

This has two consequences for producers:

*   Elementwise, `vector` and descriptor creation operations need no layout
    annotation.
*   A value gets its layout from its users, so a chain of operations should end
    in an anchor.

A layout that the producer specifies on an anchor is honored. Propagation only
fills in the parameters that are missing.

If the producer specifies no layouts at all, as in the output of
`convert-vector-to-xegpu`, propagation picks them automatically. This gives a
working starting point, but producers are expected to tune the layouts to get
the best performance, see [Tuning Knobs](#tuning-knobs).

When assigning layouts by hand, start from `dpas`, which has the tightest
constraints. Then choose layouts for the loads and stores that match it.
Prefetches produce no value, so their layout can differ from that of the
matching load, for example to split the prefetched block evenly among all
subgroups.

## Layout Attributes

A layout describes how an n-D vector is divided among compute units. There are
two layout attributes: `#xegpu.layout` and `#xegpu.slice`. When a value is
needed with a different layout than it has, its data has to be
[redistributed](#redistributing-data).

### `#xegpu.layout`

```mlir
#xegpu.layout<
  sg_layout   = [8, 4],    // Arrangement of the subgroups in the workgroup.
  sg_data     = [32, 32],  // Shape of the tile owned by a subgroup.
  inst_data   = [8, 16],   // Shape processed by one instruction.
  lane_layout = [1, 16],   // Arrangement of the lanes in the subgroup.
  lane_data   = [1, 1],    // Shape of the unit distributed to a lane.
  order       = [1, 0]     // Dimensions from fastest to slowest varying id.
>
```

Each parameter has one entry per vector dimension. All of them are optional,
with these restrictions: `sg_layout` and `sg_data` must be given together, as
must `lane_layout` and `lane_data`, and `order` requires `sg_layout` or
`lane_layout`. The presence of `sg_layout` marks the layout as workgroup level.

#### Distribution

For each dimension `i` of a workgroup-level vector, `shape[i]`, `sg_layout[i]`
and `sg_data[i]` determine how that dimension is distributed:

| Condition | Distribution |
|-----------|--------------|
| `shape[i] == sg_layout[i] * sg_data[i]` | Even: each subgroup owns one tile. |
| `shape[i]` is a larger multiple of `sg_layout[i] * sg_data[i]` | Round-robin: each subgroup owns several tiles. |
| `shape[i] == sg_data[i]`, with `sg_layout[i] > 1` | Replicated: all subgroups along the dimension hold a copy of the same data. |

Other combinations are invalid. The dimensions are independent of each other. In
the example in [Workgroup Level](#workgroup-level), `%a` has shape 256x32 and
layout `sg_layout = [8, 4], sg_data = [32, 32]`. Dimension 0 is distributed
evenly, since 256 = 8 * 32. Dimension 1 is replicated: the four subgroups in
each row of the `sg_layout` grid load the same 32x32 tile of A, which each of
them multiplies with a different part of B.

`lane_layout` and `lane_data` distribute the data of a subgroup, or of one
`inst_data` block, among lanes by the same rules.

#### Order

`order` relates the n-D position of a subgroup in `sg_layout` to its linear
`gpu.subgroup_id`, and the position of a lane in `lane_layout` to its linear
`gpu.lane_id`. It lists the dimensions from the fastest to the slowest varying.
The default is row-major, `[1, 0]` in the 2D case. For `sg_layout = [2, 4]`, the
subgroup ids are arranged as follows:

```
order = [1, 0] (default)        order = [0, 1]
id = row * 4 + col              id = col * 2 + row

  0  1  2  3                      0  2  4  6
  4  5  6  7                      1  3  5  7
```

`order` is what makes it possible to transpose a distributed value without
moving data. Transposing the vector permutes every parameter of its layout,
including the dimensions listed in `order`:

```mlir
#before = #xegpu.layout<sg_layout = [2, 4], sg_data = [16, 32], order = [1, 0]>
#after  = #xegpu.layout<sg_layout = [4, 2], sg_data = [32, 16], order = [0, 1]>

// %0 has layout #before, and %1 has layout #after.
%1 = vector.transpose %0, [1, 0] : vector<32x128xf32> to vector<128x32xf32>
```

Subgroup 2 is at position [0, 2] in `#before` and owns rows 0-15 and columns
64-95 of `%0`. In `#after` it is at position [2, 0] and owns rows 64-95 and
columns 0-15 of `%1`, which are the same elements. Layout propagation derives
one layout from the other, so the producer only needs to emit
`vector.transpose`.

### `#xegpu.slice`

A reduction result or a broadcast source has fewer dimensions than the data
around it, and is replicated across all compute units along the missing
dimensions. `#xegpu.slice` describes this by removing dimensions from a parent
layout:

```mlir
#input   = #xegpu.layout<sg_layout = [8, 4], sg_data = [32, 32]>
#reduced = #xegpu.slice<#input, dims = [0]>

// %input has layout #input, and %sum has layout #reduced.
%sum = vector.multi_reduction <add>, %input, %acc [0]
  : vector<256x128xf32> to vector<128xf32>
```

Here `%sum` is divided into four tiles of 32 elements, one per column of the
`sg_layout` grid. The eight subgroups in a column all hold the same tile.

A slice also keeps the subgroup numbering of its parent, which a lower-rank
`#xegpu.layout` cannot always express. For example, reducing dimension 1 instead
gives eight tiles, one per row of the grid, and the four subgroups in a row all
hold the same tile. A plain layout with `sg_layout = [8]` also describes eight
tiles, but gives consecutive subgroups different tiles. Such a layout only
defines the tiles of subgroups 0 to 7. As an implementation choice, the current
lowering wraps around after that, so subgroup 8 holds tile 0 again:

| Layout | Subgroups 0-3 | Subgroups 4-7 | Subgroups 8-11 | ... |
|--------|---------------|---------------|----------------|-----|
| `#xegpu.slice<#input, dims = [1]>` | all tile 0 | all tile 1 | all tile 2 | ... |
| `#xegpu.layout<sg_layout = [8], sg_data = [32]>` | tiles 0, 1, 2, 3 | tiles 4, 5, 6, 7 | tiles 0, 1, 2, 3 | ... |

### Redistributing Data

Sometimes a value is produced with one layout and needed with another. The data
then has to move between subgroups, or between the lanes of a subgroup. There
are two ways to express this.

#### With `convert_layout`

`convert_layout` is the simplest way. The producer states the two layouts, and
the lowering decides how to move the data:

```mlir
#from = #xegpu.layout<sg_layout = [4, 8], sg_data = [32, 16]>
#to   = #xegpu.layout<sg_layout = [8, 4], sg_data = [16, 32]>

%1 = xegpu.convert_layout %0 <{input_layout = #from, target_layout = #to}>
  : vector<128x128xf16>
```

Data moves between subgroups through SLM, and between lanes through SLM or lane
shuffles. Layout propagation also inserts `convert_layout` where the layout of a
value conflicts with the layout that a user of the value needs. Moving data has
a cost, so choose matching layouts where possible.

#### With `store_matrix` and `load_matrix`

A producer can also write the exchange through SLM explicitly, by storing the
data with one layout and loading it with another. This gives the producer full
control when the code generated for `convert_layout` is not optimal for a
particular kernel. The conversion above can be written as:

```mlir
#store = #xegpu.layout<sg_layout = [4, 8], sg_data = [32, 16]>
#load  = #xegpu.layout<sg_layout = [8, 4], sg_data = [16, 32]>

%slm = memref.alloca() : memref<32768xi8, 3>
%m = xegpu.create_mem_desc %slm
  : memref<32768xi8, 3> -> !xegpu.mem_desc<128x128xf16>

xegpu.store_matrix %data, %m[0, 0] <{layout = #store}>
  : vector<128x128xf16>, !xegpu.mem_desc<128x128xf16>
gpu.barrier
%redistributed = xegpu.load_matrix %m[0, 0] <{layout = #load}>
  : !xegpu.mem_desc<128x128xf16> -> vector<128x128xf16>
```

Each subgroup writes a 32x16 tile and reads back a 16x32 tile that several
subgroups wrote. The producer is responsible for the synchronization:

*   A barrier is required between the store and the load, because a subgroup
    reads data that other subgroups wrote.
*   If the buffer is written again, for example in the next iteration of a loop,
    another barrier is needed between the load and that store.

## Tuning Knobs

XeGPU does not hide performance decisions inside the compiler. The choices that
affect performance most are visible in the IR, where a producer can set them by
hand or an autotuner can search over them:

*   the [workgroup tile size](#workgroup-tile-size),
*   the [layouts](#layouts) of the anchor operations, and of other operations by
    [pinning](#pinning-a-layout) them,
*   the [prefetch policy](#prefetching) of loads.

### Workgroup Tile Size

The workgroup tile size is the shape of the workgroup-level vectors. The
producer chooses it when it generates the IR for a given algorithm. For a given
number of subgroups, a larger workgroup tile means that each subgroup has to
keep more data in registers, and a tile that is too large causes register
spilling.

### Layouts

The most important layouts to tune are those of `dpas`, loads and reductions. A
reduction is not an anchor, so its layout has to be [pinned](#pinning-a-layout).

Within a layout, start with the parameters that affect performance most:

| Specified | What it controls |
|-----------|------------------|
| `sg_layout`, `sg_data` | How work is divided among subgroups. It usually has the largest effect, and is the recommended minimum. |
| + `inst_data` | How a subgroup's tile is split into instructions. For `load_nd`, choose a block size that best balances the bandwidth efficiency of the hardware loader against register pressure. |
| + `lane_layout`, `lane_data` | How each instruction is split among lanes. The defaults follow the hardware and rarely need to be changed. |

Specify `order` when the subgroup or lane numbering should not be row-major.

Layout propagation chooses values for whatever is not specified, based on the
target and on the layouts of the users. To choose `sg_layout`, it needs to know
the number of subgroups, so set the workgroup size on the `gpu.func` kernel, for
example `known_block_size = array<i32: 1, 32, 16>` for 512 lanes, which is 32
subgroups of 16 lanes. Each dimension must be a power of two, or propagation
cannot determine the number of subgroups. Launching the kernel with a different
workgroup size is undefined behavior.

### Pinning a Layout

Sometimes the producer needs to control the layout of an operation that is not
an anchor, for example to choose how a reduction is distributed. To do so,
insert a `convert_layout` on its result that specifies only the `target_layout`:

```mlir
#input   = #xegpu.layout<sg_layout = [8, 4], sg_data = [32, 32]>
#reduced = #xegpu.slice<#input, dims = [0]>

%sum = vector.multi_reduction <add>, %input, %acc [0]
  : vector<256x128xf32> to vector<128xf32>
%pinned = xegpu.convert_layout %sum <{target_layout = #reduced}>
  : vector<128xf32>
```

An omitted `input_layout` defaults to `target_layout`, so this moves no data.
As an anchor, `convert_layout` makes propagation assign `#reduced` to the
reduction. Later operations should use `%pinned` instead of `%sum`.

With an `input_layout` that differs from the `target_layout`, `convert_layout`
moves data instead, see [Redistributing Data](#redistributing-data).

### Prefetching

Loads in a loop often need their data prefetched to reach full performance. A
workgroup-level producer can write `prefetch_nd` operations by hand, or attach a
prefetch policy to the loop and let the `xegpu-insert-prefetch` pass insert the
prefetches for the `load_nd` operations in the loop body. A policy on a load
overrides individual fields of the loop's policy:

```mlir
scf.for %k = %c0 to %c256 step %c32 {
  // Inherits the policy of the loop.
  %a = xegpu.load_nd %ta[0, %k]
    : !xegpu.tensor_desc<256x32xf16> -> vector<256x32xf16>
  // Prefetches 3 iterations ahead, with its own layout.
  %b = xegpu.load_nd %tb[%k, 0] {xegpu.prefetch = #xegpu.prefetch_policy<
      distance = 3,
      layout = #xegpu.layout<sg_layout = [4, 8], sg_data = [8, 32]>>}
    : !xegpu.tensor_desc<32x256xf16> -> vector<32x256xf16>
  // ...
} {xegpu.prefetch = #xegpu.prefetch_policy<distance = 2>}
```

| Field | What it controls |
|-------|------------------|
| `distance` | How many iterations ahead to prefetch. The default is 1, and 0 disables prefetching. |
| `placement` | Where the prefetch goes in the loop body: right before its load (`near_load`, the default) or at the start of the body (`loop_start`). |
| `layout` | How the prefetched tile is divided among subgroups, independently of the layout of the load. It can only be set on a load. By default, layout propagation splits the tile across all subgroups. |

Start with `distance`, which must be large enough for the data to arrive before
it is loaded, but not so large that it is evicted from the cache before use.

## Examples

The integration tests contain complete kernels, most of them with the host code
that launches them:

*   [Workgroup level](https://github.com/llvm/llvm-project/tree/main/mlir/test/Integration/Dialect/XeGPU/WG):
    matrix multiplication on 2D and 3D data and on microscaling types.
    [`simple_gemm.mlir`](https://github.com/llvm/llvm-project/blob/main/mlir/test/Integration/Dialect/XeGPU/WG/simple_gemm.mlir)
    is a good starting point. It extends the example in
    [Workgroup Level](#workgroup-level) with a loop and prefetching.
*   [Subgroup level](https://github.com/llvm/llvm-project/tree/main/mlir/test/Integration/Dialect/XeGPU/SG)
    and
    [lane level](https://github.com/llvm/llvm-project/tree/main/mlir/test/Integration/Dialect/XeGPU/LANE):
    the same kind of kernel, entering at a lower level.

## Operations

[include "Dialects/XeGPUOps.md"]

## Attributes

[include "Dialects/XeGPUAttrs.md"]

## Types

[include "Dialects/XeGPUTypes.md"]

## Enums

[include "Dialects/XeGPUEnums.md"]
