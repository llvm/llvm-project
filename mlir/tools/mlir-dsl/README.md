# mlir-dsl

`mlir.dsl` provides the decorator lifecycle and tracing services for Python
DSLs that build MLIR. A `BaseDSL` subclass names the decorators it provides
in a `PluginSet`. Each decorator plugin supplies the function-entry
operation and its terminator; the body uses existing MLIR Python builders.

```python
from mlir.dialects import gpu
from mlir.dsl import BaseDSL, PluginSet
from mlir.dsl.plugins.decorators.jit import func

class PrintDSL(BaseDSL):
    plugins = PluginSet(decorators=[func.Jit()])

@PrintDSL.jit
def hello(repetitions):
    for _ in range(repetitions):
        gpu.printf("hello\n")

hello(2)
```

The call traces `hello` into a verified module. A DSL is named after its
class, in upper snake case; the name is the prefix of its environment switches.
Run with `PRINT_DSL_PRINT_IR=1` to print the module:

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
symbol. Calls to other decorated functions inside the body inline their
builders into the active trace. Functions currently return `None`; no runtime arguments, compiler or
execution engine are required. Emitting a print operation does not execute it.

Enable `MLIR_ENABLE_BINDINGS_PYTHON` and `MLIR_ENABLE_PYTHON_DSL` when building
MLIR, then run `check-mlir-dsl` to exercise the tracing tests.
