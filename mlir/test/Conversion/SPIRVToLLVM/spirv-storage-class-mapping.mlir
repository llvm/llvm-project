// RUN: mlir-opt --convert-spirv-to-llvm --verify-diagnostics %s | FileCheck %s --check-prefixes=CHECK-UNKNOWN,CHECK-ALL
// RUN: mlir-opt --convert-spirv-to-llvm='allow-pattern-rollback=0' --verify-diagnostics %s | FileCheck %s --check-prefixes=CHECK-UNKNOWN,CHECK-ALL
// RUN: mlir-opt --convert-spirv-to-llvm='client-api=OpenCL' --verify-diagnostics %s | FileCheck %s --check-prefixes=CHECK-OPENCL,CHECK-ALL
// RUN: mlir-opt --convert-spirv-to-llvm='client-api=OpenCL allow-pattern-rollback=0' --verify-diagnostics %s | FileCheck %s --check-prefixes=CHECK-OPENCL,CHECK-ALL

// CHECK-OPENCL:         llvm.func spir_funccc @pointerUniformConstant(!llvm.ptr<2>)
// CHECK-UNKNOWN:        llvm.func @pointerUniformConstant(!llvm.ptr)
spirv.func @pointerUniformConstant(!spirv.ptr<i1, UniformConstant>) "None"

// CHECK-OPENCL:         llvm.mlir.global external constant @varUniformConstant() {addr_space = 2 : i32} : i1
// CHECK-UNKNOWN:        llvm.mlir.global external constant @varUniformConstant() {addr_space = 0 : i32} : i1
spirv.GlobalVariable @varUniformConstant : !spirv.ptr<i1, UniformConstant>

// CHECK-OPENCL:         llvm.func spir_funccc @pointerInput(!llvm.ptr<1>)
// CHECK-UNKNOWN:        llvm.func @pointerInput(!llvm.ptr)
spirv.func @pointerInput(!spirv.ptr<i1, Input>) "None"

// CHECK-OPENCL:         llvm.mlir.global external constant @varInput() {addr_space = 1 : i32} : i1
// CHECK-UNKNOWN:        llvm.mlir.global external constant @varInput() {addr_space = 0 : i32} : i1
spirv.GlobalVariable @varInput : !spirv.ptr<i1, Input>

// CHECK-OPENCL:         llvm.func spir_funccc @pointerUniform(!llvm.ptr)
// CHECK-UNKNOWN:        llvm.func @pointerUniform(!llvm.ptr)
spirv.func @pointerUniform(!spirv.ptr<i1, Uniform>) "None"

// CHECK-OPENCL:         llvm.func spir_funccc @pointerOutput(!llvm.ptr)
// CHECK-UNKNOWN:        llvm.func @pointerOutput(!llvm.ptr)
spirv.func @pointerOutput(!spirv.ptr<i1, Output>) "None"

// CHECK-ALL:            llvm.mlir.global external @varOutput() {addr_space = 0 : i32} : i1
spirv.GlobalVariable @varOutput : !spirv.ptr<i1, Output>

// CHECK-OPENCL:         llvm.func spir_funccc @pointerWorkgroup(!llvm.ptr<3>)
// CHECK-UNKNOWN:        llvm.func @pointerWorkgroup(!llvm.ptr)
spirv.func @pointerWorkgroup(!spirv.ptr<i1, Workgroup>) "None"

// CHECK-OPENCL:         llvm.mlir.global private @varWorkgroup() {addr_space = 3 : i32} : i1
// CHECK-UNKNOWN:        llvm.mlir.global private @varWorkgroup() {addr_space = 0 : i32} : i1
spirv.GlobalVariable @varWorkgroup : !spirv.ptr<i1, Workgroup>

// CHECK-OPENCL:         llvm.func spir_funccc @pointerCrossWorkgroup(!llvm.ptr<1>)
// CHECK-UNKNOWN:        llvm.func @pointerCrossWorkgroup(!llvm.ptr)
spirv.func @pointerCrossWorkgroup(!spirv.ptr<i1, CrossWorkgroup>) "None"

// CHECK-OPENCL:         llvm.mlir.global external @varCrossWorkgroup() {addr_space = 1 : i32} : i1
// CHECK-UNKNOWN:        llvm.mlir.global external @varCrossWorkgroup() {addr_space = 0 : i32} : i1
spirv.GlobalVariable @varCrossWorkgroup : !spirv.ptr<i1, CrossWorkgroup>

// CHECK-OPENCL:         llvm.func spir_funccc @pointerPrivate(!llvm.ptr)
// CHECK-UNKNOWN:        llvm.func @pointerPrivate(!llvm.ptr)
spirv.func @pointerPrivate(!spirv.ptr<i1, Private>) "None"

// CHECK-ALL:            llvm.mlir.global private @varPrivate() {addr_space = 0 : i32} : i1
spirv.GlobalVariable @varPrivate : !spirv.ptr<i1, Private>

// CHECK-OPENCL:         llvm.func spir_funccc @pointerFunction(!llvm.ptr)
// CHECK-UNKNOWN:        llvm.func @pointerFunction(!llvm.ptr)
spirv.func @pointerFunction(!spirv.ptr<i1, Function>) "None"

// CHECK-OPENCL:         llvm.func spir_funccc @pointerGeneric(!llvm.ptr<4>)
// CHECK-UNKNOWN:         llvm.func @pointerGeneric(!llvm.ptr)
spirv.func @pointerGeneric(!spirv.ptr<i1, Generic>) "None"

// CHECK-OPENCL:         llvm.func spir_funccc @pointerPushConstant(!llvm.ptr)
// CHECK-UNKNOWN:        llvm.func @pointerPushConstant(!llvm.ptr)
spirv.func @pointerPushConstant(!spirv.ptr<i1, PushConstant>) "None"

// CHECK-OPENCL:         llvm.func spir_funccc @pointerAtomicCounter(!llvm.ptr)
// CHECK-UNKNOWN:        llvm.func @pointerAtomicCounter(!llvm.ptr)
spirv.func @pointerAtomicCounter(!spirv.ptr<i1, AtomicCounter>) "None"

// CHECK-OPENCL:         llvm.func spir_funccc @pointerImage(!llvm.ptr)
// CHECK-UNKNOWN:        llvm.func @pointerImage(!llvm.ptr)
spirv.func @pointerImage(!spirv.ptr<i1, Image>) "None"

// CHECK-OPENCL:         llvm.func spir_funccc @pointerStorageBuffer(!llvm.ptr)
// CHECK-UNKNOWN:        llvm.func @pointerStorageBuffer(!llvm.ptr)
spirv.func @pointerStorageBuffer(!spirv.ptr<i1, StorageBuffer>) "None"

// CHECK-ALL:            llvm.mlir.global external @varStorageBuffer() {addr_space = 0 : i32} : i1
spirv.GlobalVariable @varStorageBuffer : !spirv.ptr<i1, StorageBuffer>

// CHECK-OPENCL:         llvm.func spir_funccc @pointerCallableDataKHR(!llvm.ptr)
// CHECK-UNKNOWN:        llvm.func @pointerCallableDataKHR(!llvm.ptr)
spirv.func @pointerCallableDataKHR(!spirv.ptr<i1, CallableDataKHR>) "None"

// CHECK-OPENCL:         llvm.func spir_funccc @pointerIncomingCallableDataKHR(!llvm.ptr)
// CHECK-UNKNOWN:        llvm.func @pointerIncomingCallableDataKHR(!llvm.ptr)
spirv.func @pointerIncomingCallableDataKHR(!spirv.ptr<i1, IncomingCallableDataKHR>) "None"

// CHECK-OPENCL:         llvm.func spir_funccc @pointerRayPayloadKHR(!llvm.ptr)
// CHECK-UNKNOWN:        llvm.func @pointerRayPayloadKHR(!llvm.ptr)
spirv.func @pointerRayPayloadKHR(!spirv.ptr<i1, RayPayloadKHR>) "None"

// CHECK-OPENCL:         llvm.func spir_funccc @pointerHitAttributeKHR(!llvm.ptr)
// CHECK-UNKNOWN:        llvm.func @pointerHitAttributeKHR(!llvm.ptr)
spirv.func @pointerHitAttributeKHR(!spirv.ptr<i1, HitAttributeKHR>) "None"

// CHECK-OPENCL:         llvm.func spir_funccc @pointerIncomingRayPayloadKHR(!llvm.ptr)
// CHECK-UNKNOWN:        llvm.func @pointerIncomingRayPayloadKHR(!llvm.ptr)
spirv.func @pointerIncomingRayPayloadKHR(!spirv.ptr<i1, IncomingRayPayloadKHR>) "None"

// CHECK-OPENCL:         llvm.func spir_funccc @pointerShaderRecordBufferKHR(!llvm.ptr)
// CHECK-UNKNOWN:        llvm.func @pointerShaderRecordBufferKHR(!llvm.ptr)
spirv.func @pointerShaderRecordBufferKHR(!spirv.ptr<i1, ShaderRecordBufferKHR>) "None"

// CHECK-OPENCL:         llvm.func spir_funccc @pointerPhysicalStorageBuffer(!llvm.ptr)
// CHECK-UNKNOWN:        llvm.func @pointerPhysicalStorageBuffer(!llvm.ptr)
spirv.func @pointerPhysicalStorageBuffer(!spirv.ptr<i1, PhysicalStorageBuffer> { spirv.decoration = #spirv.decoration<Aliased> }) "None"

// CHECK-OPENCL:         llvm.func spir_funccc @pointerCodeSectionINTEL(!llvm.ptr)
// CHECK-UNKNOWN:        llvm.func @pointerCodeSectionINTEL(!llvm.ptr)
spirv.func @pointerCodeSectionINTEL(!spirv.ptr<i1, CodeSectionINTEL>) "None"

// CHECK-OPENCL:         llvm.func spir_funccc @pointerDeviceOnlyINTEL(!llvm.ptr<5>)
// CHECK-UNKNOWN:        llvm.func @pointerDeviceOnlyINTEL(!llvm.ptr)
spirv.func @pointerDeviceOnlyINTEL(!spirv.ptr<i1, DeviceOnlyINTEL>) "None"

// CHECK-OPENCL:         llvm.func spir_funccc @pointerHostOnlyINTEL(!llvm.ptr<6>)
// CHECK-UNKNOWN:        llvm.func @pointerHostOnlyINTEL(!llvm.ptr)
spirv.func @pointerHostOnlyINTEL(!spirv.ptr<i1, HostOnlyINTEL>) "None"
