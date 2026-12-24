// RUN: mlir-tblgen -gen-op-doc -allow-hugo-specific-features -dialect=nvvm \
// RUN:   -I %S/../../include -I %S/../../../llvm/include %s | FileCheck %s

include "mlir/Dialect/LLVMIR/NVVMOps.td"

// CHECK-LABEL: ### `nvvm.cp.async.bulk.tensor.reduce`
// CHECK:       <td><code>redKind</code></td>
// CHECK-SAME:  <summary>Element-wise reduction operation</summary>
// CHECK-SAME:  Combines a source element with a destination element.
// CHECK-NEXT:  For increment and decrement, the source element supplies the bound.
// CHECK:       * inc (`INC`): If the unsigned 32-bit destination is at least the source,
// CHECK-SAME:  set it to zero.
// CHECK-NEXT:  * dec (`DEC`): If the unsigned 32-bit destination is zero or greater
// CHECK-SAME:  than the source, set it to the source.
// CHECK-LABEL: ### `nvvm.cp.async.bulk.tensor.reduce.override`
// CHECK:       <td><code>redKind</code></td>
// CHECK-SAME:  <summary>Element-wise reduction operation</summary>
