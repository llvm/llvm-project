# RUN: %PYTHON %s | FileCheck %s

# Checks that a context releases the Python classes attached to its operations
# as interface implementations when the context is destroyed.

import gc
import weakref

from mlir import ir
from mlir.dialects import transform


def run(f):
    print("\nTEST:", f.__name__)
    f()
    return f


def attach_in_new_context(interface, op_name, dialect):
    """Attaches a new subclass of `interface` to `op_name` in a new context.

    Returns the context and a weak reference to the subclass. Only the context
    keeps the subclass alive.
    """

    class Model(interface):
        pass

    ctx = ir.Context()
    ctx.dialects[dialect]
    Model.attach(op_name, context=ctx)
    return ctx, weakref.ref(Model)


def check_released(interface, op_name, dialect):
    ctx, model = attach_in_new_context(interface, op_name, dialect)
    gc.collect()
    print("alive while attached:", model() is not None)

    del ctx
    gc.collect()
    print("live contexts:", ir.Context._get_live_count())
    print("alive after context destroyed:", model() is not None)


# CHECK-LABEL: TEST: testConditionallySpeculatable
# CHECK: alive while attached: True
# CHECK: live contexts: 0
# CHECK: alive after context destroyed: False
@run
def testConditionallySpeculatable():
    check_released(ir.ConditionallySpeculatable, "memref.store", "memref")


# CHECK-LABEL: TEST: testMemoryEffectsOpInterface
# CHECK: alive while attached: True
# CHECK: live contexts: 0
# CHECK: alive after context destroyed: False
@run
def testMemoryEffectsOpInterface():
    check_released(ir.MemoryEffectsOpInterface, "func.call", "func")


# CHECK-LABEL: TEST: testTransformOpInterface
# CHECK: alive while attached: True
# CHECK: live contexts: 0
# CHECK: alive after context destroyed: False
@run
def testTransformOpInterface():
    check_released(transform.TransformOpInterface, "builtin.module", "builtin")


# CHECK-LABEL: TEST: testPatternDescriptorOpInterface
# CHECK: alive while attached: True
# CHECK: live contexts: 0
# CHECK: alive after context destroyed: False
@run
def testPatternDescriptorOpInterface():
    check_released(
        transform.PatternDescriptorOpInterface, "builtin.module", "builtin"
    )
