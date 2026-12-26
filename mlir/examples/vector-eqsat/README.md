# Vector transpose exploration

Build the `vector-eqsat` target in an MLIR build with
`LLVM_INCLUDE_EXAMPLES=ON`. With the build's bin directory on PATH, run
these commands from this directory.

```sh
vector-eqsat --vector-eqsat vector-transpose.mlir | FileCheck vector-transpose.mlir
mlir-opt -test-vector-sink-patterns -canonicalize -cse vector-transpose.mlir
```

The second command runs the greedy baseline and requires MLIR test passes.
The FileCheck example is run manually.

The pass accepts single-block functions over fixed rank-two i32 vectors,
unflagged integer addition, axis swaps and a return. It skips unsupported
functions. Each pair of e-classes represents a value and its transpose.
Interning both layouts of every sum closes the graph under transpose
distribution and cancellation. This construction depends on the rank-two
swap being its own inverse.

Extraction searches all return values together. Each distinct selected
addition costs 1 and each transpose costs 10. The search can choose to
recompute a sum in both layouts. These weights are illustrative. The pass
keeps the input unless it finds a strictly cheaper plan. It limits each
function to 128 non-terminator operations, 128 classes, 128 returned values
and 50,000 search calls. The search may stop before finding the optimum.
