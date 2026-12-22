// RUN: %clang_cc1 -triple spirv-unknown-vulkan1.3-compute \
// RUN:   -finclude-default-header -emit-llvm -disable-llvm-passes -o - %s | \
// RUN:   FileCheck %s

// Check the buffer element types in the SPIR-V target types.
// CHECK: %"class.hlsl::ByteAddressBuffer" = type {
// CHECK-SAME: target("spirv.VulkanBuffer", [0 x i8], 12, 0) }
// CHECK: %"class.hlsl::RWByteAddressBuffer" = type {
// CHECK-SAME: target("spirv.VulkanBuffer", [0 x i8], 12, 1),
// CHECK-SAME: target("spirv.VulkanBuffer", [0 x i32], 12, 1),
// CHECK-SAME: target("spirv.VulkanBuffer", [0 x i64], 12, 1),
// CHECK-SAME: target("spirv.VulkanBuffer", [0 x float], 12, 1) }
// CHECK: %"class.hlsl::StructuredBuffer" = type {
// CHECK-SAME: target("spirv.VulkanBuffer", [0 x i8], 12, 0) }
// CHECK: %"class.hlsl::StructuredBuffer.0" = type {
// CHECK-SAME: target("spirv.VulkanBuffer", [0 x i32], 12, 0) }

ByteAddressBuffer ByteBuffer;
RWByteAddressBuffer RWByteBuffer;
StructuredBuffer<char> ByteStructured;
StructuredBuffer<uint> WordStructured;

[numthreads(1, 1, 1)]
void main() {}
