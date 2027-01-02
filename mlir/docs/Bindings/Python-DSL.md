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
the active trace. Functions currently return `None`; no runtime arguments,
compiler or execution engine are required. Emitting a print operation does not
execute it.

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
its tests are in `mlir/test/python/dsl`.
