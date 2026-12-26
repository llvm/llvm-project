// RUN: %clang_cc1 -triple spirv1.6-pc-vulkan1.3-compute -std=hlsl202x \
// RUN:   -finclude-default-header -hlsl-entry main -O0 -S -o - %s | \
// RUN:   FileCheck %s --implicit-check-not=SPV_KHR_untyped_pointers \
// RUN:   --implicit-check-not=OpUntypedAccessChainKHR
// RUN: %if spirv-val %{ %clang_cc1 -triple spirv1.6-pc-vulkan1.3-compute \
// RUN:   -std=hlsl202x -finclude-default-header -hlsl-entry main -O0 \
// RUN:   -emit-obj -o %t.spv %s && spirv-val --target-env vulkan1.3 %t.spv %}
// RUN: %clang_cc1 -triple spirv1.6-pc-vulkan1.3-compute -std=hlsl202x \
// RUN:   -finclude-default-header -hlsl-entry main -O0 -emit-llvm \
// RUN:   -disable-llvm-passes -o - %s | FileCheck %s --check-prefix=IR

using namespace hlsl;

RWByteAddressBuffer Buf : register(u0);
RWByteAddressBuffer BufArray[2] : register(u1);

// IR: %[[WORD_INDEX:.*]] = udiv i32 %{{.*}}, 4
// IR: @llvm.spv.resource.getpointer.p11.tspirv.VulkanBuffer_a0i32_12_1t.i32({{.*}}, i32 %[[WORD_INDEX]])
// IR: %[[WIDE_INDEX:.*]] = udiv i32 %{{.*}}, 8
// IR: @llvm.spv.resource.getpointer.p11.tspirv.VulkanBuffer_a0i64_12_1t.i32({{.*}}, i32 %[[WIDE_INDEX]])
// CHECK: OpDecorate %[[#WORD:]] DescriptorSet 0
// CHECK: OpDecorate %[[#WORD]] Binding 0
// CHECK: OpDecorate %[[#WORD]] Aliased
// CHECK: OpDecorate %[[#WIDE:]] DescriptorSet 0
// CHECK: OpDecorate %[[#WIDE]] Binding 0
// CHECK: OpDecorate %[[#WIDE]] Aliased
// CHECK: OpUDiv
// CHECK: OpAtomicAnd
// CHECK: OpAtomicExchange
// CHECK: OpAtomicExchange
// CHECK: OpAtomicCompareExchange
// CHECK: OpAtomicCompareExchange
// CHECK: OpAtomicAnd
// CHECK: OpAtomicExchange
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  uint old;
  uint64_t old64;
  float oldFloat;
  Buf.InterlockedAnd(id.x + 4, 3, old);
  Buf.InterlockedExchange64(id.x + 8, 7, old64);
  Buf.InterlockedExchangeFloat(id.x + 12, 2.0, oldFloat);
  Buf.InterlockedCompareExchangeFloatBitwise(id.x + 16, 0.0, 1.0,
                                              oldFloat);
  Buf.InterlockedCompareExchange(id.x + 20, 0, 1, old);
  BufArray[id.x & 1].InterlockedAnd(id.x + 24, 3, old);
  BufArray[id.x & 1].InterlockedExchange64(id.x + 32, 7, old64);
}
