# MLIR Python DSL

[TOC]

## Introduction

`mlir.dsl` provides the decorator lifecycle and tracing services for Python
DSLs that build MLIR. A `BaseDSL` subclass names the decorators it provides
in a `PluginSet`. Each decorator plugin supplies the function-entry
operation and its terminator; the body uses existing MLIR Python builders.

```python
from mlir.dialects import gpu
from mlir.dsl import BaseDSL, PluginSet
from mlir.dsl.plugins.decorators.jit import func

class PrintDSL(BaseDSL):
    plugins = PluginSet(decorators=(func.Jit(),))

@PrintDSL.jit
def hello(repetitions):
    for _ in range(repetitions):
        gpu.printf("hello\n")

hello(2)
```

The call traces `hello` into a verified module. A DSL is named after its
class, in upper snake case; the name is the prefix of its environment switches.
Run with `PRINT_DSL_PRINT_IR=1` (or `true`, `yes`, `on`) to print the module:

```mlir
module {
  func.func @hello_2() {
    gpu.printf "hello\0A"
    gpu.printf "hello\0A"
    return
  }
}
```

The Python argument specializes IR construction and is part of the function
symbol; `**kwargs` add their keys and values in the order of the call. A DSL
sets the length a symbol is cut to with `_max_symbol_length` (default 180).

Calls to other decorated functions inside the body inline their builders into
the active trace. No compiler or execution engine is required. Emitting a print
operation does not execute it.

## Typed scalars

A `type_ops` plugin gives the DSL scalar types. A parameter annotated with a
type, or given a DSL value at the call, is a function argument; any other
argument still specializes the trace. Operators on DSL values emit the ops the
plugin chooses, and the scalar the body returns is the function result.

The types, in `mlir.dsl.types.typing`:

*   `Boolean`
*   `Int2`, `Int4`, `Int8`, `Int16`, `Int32`, `Int64`, `Int128`
*   `Uint8`, `Uint16`, `Uint32`, `Uint64`, `Uint128`
*   `Float16`, `BFloat16`, `TFloat32`, `Float32`, `Float64`
*   the 8-, 6- and 4-bit floats of MLIR, such as `Float8E4M3FN`

They have `+`, `-`, `*`, the comparisons and the conversions between them
(`Float32(a)`). A signed and an unsigned type share the signless MLIR type; the
DSL type chooses the op (`arith.cmpi slt` or `ult`). Operands that are both
Python values fold in Python, a float at double precision.

A Python number combined with a DSL value is a `Boolean`, an `Int32` (`Int64`
when it does not fit) or a `Float32`. Operands of different types convert to one
type:

*   Two integers: the wider one, or the unsigned one at equal width.
*   An integer and a float: the float if it is wider, else the IEEE float of the
    integer's width (`Int64 + Float32` is `Float64`).
*   Two floats: the wider one, or the IEEE one at equal width.
*   No operator converts to a float below 16 or above 64 bits
    (`Float8E5M2 + Float8E4M3`, `Int128 + Float32` are errors): convert one
    operand explicitly.

An annotation converts the argument at a call from Python; the annotation of
`*args` or `**kwargs` converts each value. A Python integer that does not fit
an integer type, or a Python float for one, is an error. A return
annotation of a DSL type must match the type of the result. A decorated
function called inside a trace is inlined: it receives its arguments unchanged
and its annotations are not applied.

The core names no dialect: a DSL with another `type_ops` plugin emits other ops
for the same Python function. Without a compiler plugin the call only traces
and returns `None`.

## Execution

A `compiler` plugin lowers the traced module with the passes the DSL lists in
`pipeline()` and runs it. `execution_engine.Compiler` uses MLIR's pass manager
and `ExecutionEngine`.

```python
from mlir.dsl import BaseDSL, PluginSet
from mlir.dsl.plugins.compiler import execution_engine
from mlir.dsl.plugins.decorators.jit import func
from mlir.dsl.plugins.type_ops import UpstreamDialectTypeOps, arith
from mlir.dsl.types.typing import Int32

class CpuDSL(BaseDSL):
    plugins = PluginSet(
        type_ops=UpstreamDialectTypeOps(scalars=arith),
        compiler=execution_engine.Compiler(),
        decorators=(func.Jit(),),
    )

    def pipeline(self):
        return [
            "convert-arith-to-llvm",
            "convert-func-to-llvm",
            "reconcile-unrealized-casts",
        ]

@CpuDSL.jit
def scale(a: Int32, factor) -> Int32:
    return a * factor + 1

print(scale(4, 3))  # 13
```

The call traces `scale`, compiles the module and runs it on the CPU. The result
is an `Int32` holding the Python value 13. With `CPU_DSL_PRINT_IR=1` the call
also prints the traced module:

```mlir
module {
  func.func @scale_3(%arg0: i32) -> i32 {
    %c3_i32 = arith.constant 3 : i32
    %0 = arith.muli %arg0, %c3_i32 : i32
    %c1_i32 = arith.constant 1 : i32
    %1 = arith.addi %0, %c1_i32 : i32
    return %1 : i32
  }
}
```

Every call traces and compiles again. The core owns no pass: the DSL lists what
lowers the ops its plugins emit.

## Decorator plugins

A `DecoratorPlugin` names its decorator in `decorator_name` and implements:

*   `generate_func_op`: create the function-entry operation and its entry
    block, before the body runs.
*   `generate_return`: create the terminator, after the body.
*   `call`: runs when a decorated function is called outside a trace; the
    default traces the function into a new module.
*   `call_in_trace`: runs when it is called inside a trace; the default
    inlines the body.

A `PluginSet` on a subclass lists every decorator of its parents; a plugin of
the same `decorator_name` overrides the parent's.

The package is part of the Python bindings (`MLIR_ENABLE_BINDINGS_PYTHON`);
its tests are in `mlir/test/python/dsl`. The execution test also needs
`MLIR_ENABLE_EXECUTION_ENGINE`.
