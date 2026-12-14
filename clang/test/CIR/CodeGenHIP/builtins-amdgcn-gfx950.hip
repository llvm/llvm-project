// REQUIRES: amdgpu-registered-target
// RUN: %clang_cc1 -triple amdgpu9.50-amd-amdhsa -x hip -std=c++11 -fclangir \
// RUN:            -fcuda-is-device -emit-cir %s -o %t.cir
// RUN: FileCheck --check-prefix=CIR --input-file=%t.cir %s

// RUN: %clang_cc1 -triple amdgpu9.50-amd-amdhsa -x hip -std=c++11 -fclangir \
// RUN:            -fcuda-is-device -emit-llvm %s -o %t.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t.ll %s

// RUN: %clang_cc1 -triple amdgpu9.50-amd-amdhsa -x hip -std=c++11 \
// RUN:            -fcuda-is-device -emit-llvm %s -o %t.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t.ll %s

#define __device__ __attribute__((device))
#define global __attribute__((address_space(1)))

typedef unsigned int uint2 __attribute__((ext_vector_type(2)));
typedef __bf16 bfloat2 __attribute__((ext_vector_type(2)));

// CIR-LABEL: @_Z15test_bitop3_b32PU3AS1jjjj
// CIR: cir.call_llvm_intrinsic "amdgcn.bitop3" {{.*}} : (!s32i, !s32i, !s32i, !u32i) -> !s32i
// LLVM: define{{.*}} void @_Z15test_bitop3_b32PU3AS1jjjj
// LLVM: call{{.*}} i32 @llvm.amdgcn.bitop3.i32(i32 %{{.+}}, i32 %{{.+}}, i32 %{{.+}}, i32 1)
__device__ void test_bitop3_b32(global unsigned int* out, unsigned int a,
                                unsigned int b, unsigned int c) {
  *out = __builtin_amdgcn_bitop3_b32(a, b, c, 1);
}

// CIR-LABEL: @_Z15test_bitop3_b16PU3AS1tttt
// CIR: cir.call_llvm_intrinsic "amdgcn.bitop3" {{.*}} : (!s16i, !s16i, !s16i, !u32i) -> !s16i
// LLVM: define{{.*}} void @_Z15test_bitop3_b16PU3AS1tttt
// LLVM: call{{.*}} i16 @llvm.amdgcn.bitop3.i16(i16 %{{.+}}, i16 %{{.+}}, i16 %{{.+}}, i32 1)
__device__ void test_bitop3_b16(global unsigned short* out, unsigned short a,
                                unsigned short b, unsigned short c) {
  *out = __builtin_amdgcn_bitop3_b16(a, b, c, 1);
}

// CIR-LABEL: @_Z16test_load_to_ldsPjS_
// CIR: cir.call_llvm_intrinsic "amdgcn.load.to.lds" {{.*}} : (!cir.ptr<!void>, !cir.ptr<!void, target_address_space(3)>, !u32i, !s32i, !u32i) -> !void
// LLVM: define{{.*}} void @_Z16test_load_to_ldsPjS_
// LLVM: call void @llvm.amdgcn.load.to.lds.p0(ptr %{{.+}}, ptr addrspace(3) %{{.+}}, i32 4, i32 0, i32 0)
__device__ void test_load_to_lds(unsigned int* src, unsigned int* dst) {
  __builtin_amdgcn_load_to_lds(src, dst, /*size=*/4, /*offset=*/0, /*aux=*/0);
}

// CIR-LABEL: @_Z22test_load_async_to_ldsPU3AS1jPU3AS3j
// CIR: cir.call_llvm_intrinsic "amdgcn.load.async.to.lds" {{.*}} : (!cir.ptr<!void, target_address_space(1)>, !cir.ptr<!void, target_address_space(3)>, !u32i, !s32i, !u32i) -> !void
// LLVM: define{{.*}} void @_Z22test_load_async_to_ldsPU3AS1jPU3AS3j
// LLVM: call void @llvm.amdgcn.load.async.to.lds.p1(ptr addrspace(1) %{{.+}}, ptr addrspace(3) %{{.+}}, i32 16, i32 8, i32 1)
__device__ void
test_load_async_to_lds(global unsigned int* src,
                       __attribute__((address_space(3))) unsigned int* dst) {
  __builtin_amdgcn_load_async_to_lds(src, dst, /*size=*/16, /*offset=*/8,
                                     /*aux=*/1);
}

// CIR-LABEL: @_Z20test_permlane16_swapPU3AS1Dv2_jjj
// CIR: [[PAIR:%.*]] = cir.call_llvm_intrinsic "amdgcn.permlane16.swap" {{.*}} : (!u32i, !u32i, !cir.bool, !cir.bool) -> !rec_anon_struct
// CIR: [[E0:%.*]] = cir.extract_member [[PAIR]][0] : !rec_anon_struct -> !u32i
// CIR: [[E1:%.*]] = cir.extract_member [[PAIR]][1] : !rec_anon_struct -> !u32i
// CIR: cir.vec.create([[E0]], [[E1]] : !u32i, !u32i) : !cir.vector<2 x !u32i>
// LLVM: define{{.*}} void @_Z20test_permlane16_swapPU3AS1Dv2_jjj
// LLVM: [[PAIR:%.*]] = call { i32, i32 } @llvm.amdgcn.permlane16.swap(i32 %{{.+}}, i32 %{{.+}}, i1 true, i1 false)
// LLVM: [[E0:%.*]] = extractvalue { i32, i32 } [[PAIR]], 0
// LLVM: [[E1:%.*]] = extractvalue { i32, i32 } [[PAIR]], 1
// LLVM: [[VEC:%.*]] = insertelement <2 x i32> poison, i32 [[E0]], i64 0
// LLVM: insertelement <2 x i32> [[VEC]], i32 [[E1]], i64 1
__device__ void test_permlane16_swap(global uint2* out, unsigned int old,
                                     unsigned int src) {
  *out = __builtin_amdgcn_permlane16_swap(old, src, true, false);
}

// CIR-LABEL: @_Z20test_permlane32_swapPU3AS1Dv2_jjj
// CIR: [[PAIR:%.*]] = cir.call_llvm_intrinsic "amdgcn.permlane32.swap" {{.*}} : (!u32i, !u32i, !cir.bool, !cir.bool) -> !rec_anon_struct
// CIR: [[E0:%.*]] = cir.extract_member [[PAIR]][0] : !rec_anon_struct -> !u32i
// CIR: [[E1:%.*]] = cir.extract_member [[PAIR]][1] : !rec_anon_struct -> !u32i
// CIR: cir.vec.create([[E0]], [[E1]] : !u32i, !u32i) : !cir.vector<2 x !u32i>
// LLVM: define{{.*}} void @_Z20test_permlane32_swapPU3AS1Dv2_jjj
// LLVM: [[PAIR:%.*]] = call { i32, i32 } @llvm.amdgcn.permlane32.swap(i32 %{{.+}}, i32 %{{.+}}, i1 false, i1 true)
// LLVM: [[E0:%.*]] = extractvalue { i32, i32 } [[PAIR]], 0
// LLVM: [[E1:%.*]] = extractvalue { i32, i32 } [[PAIR]], 1
// LLVM: [[VEC:%.*]] = insertelement <2 x i32> poison, i32 [[E0]], i64 0
// LLVM: insertelement <2 x i32> [[VEC]], i32 [[E1]], i64 1
__device__ void test_permlane32_swap(global uint2* out, unsigned int old,
                                     unsigned int src) {
  *out = __builtin_amdgcn_permlane32_swap(old, src, false, true);
}

// CIR-LABEL: @_Z20test_fdot2c_f32_bf16PU3AS1fDv2_DF16bS1_f
// CIR: cir.call_llvm_intrinsic "amdgcn.fdot2.f32.bf16" {{.*}} : (!cir.vector<2 x !cir.bf16>, !cir.vector<2 x !cir.bf16>, !cir.float, !cir.int<u, 1>) -> !cir.float
// LLVM: define{{.*}} void @_Z20test_fdot2c_f32_bf16PU3AS1fDv2_DF16bS1_f
// LLVM: call{{.*}} float @llvm.amdgcn.fdot2.f32.bf16(<2 x bfloat> %{{.+}}, <2 x bfloat> %{{.+}}, float %{{.+}}, i1 false)
__device__ void test_fdot2c_f32_bf16(global float* out, bfloat2 a, bfloat2 b,
                                     float c) {
  *out = __builtin_amdgcn_fdot2c_f32_bf16(a, b, c, false);
}

// CIR-LABEL: @_Z26test_fdot2c_f32_bf16_clampPU3AS1fDv2_DF16bS1_f
// CIR: cir.call_llvm_intrinsic "amdgcn.fdot2.f32.bf16" {{.*}} : (!cir.vector<2 x !cir.bf16>, !cir.vector<2 x !cir.bf16>, !cir.float, !cir.int<u, 1>) -> !cir.float
// LLVM: define{{.*}} void @_Z26test_fdot2c_f32_bf16_clampPU3AS1fDv2_DF16bS1_f
// LLVM: call{{.*}} float @llvm.amdgcn.fdot2.f32.bf16(<2 x bfloat> %{{.+}}, <2 x bfloat> %{{.+}}, float %{{.+}}, i1 true)
__device__ void test_fdot2c_f32_bf16_clamp(global float* out, bfloat2 a,
                                           bfloat2 b, float c) {
  *out = __builtin_amdgcn_fdot2c_f32_bf16(a, b, c, true);
}

constexpr bool clamp_on() { return true; }

// CIR-LABEL: @_Z36test_fdot2c_f32_bf16_constexpr_clampPU3AS1fDv2_DF16bS1_f
// CIR: cir.call_llvm_intrinsic "amdgcn.fdot2.f32.bf16" {{.*}} : (!cir.vector<2 x !cir.bf16>, !cir.vector<2 x !cir.bf16>, !cir.float, !cir.int<u, 1>) -> !cir.float
// LLVM: define{{.*}} void @_Z36test_fdot2c_f32_bf16_constexpr_clampPU3AS1fDv2_DF16bS1_f
// LLVM: call{{.*}} float @llvm.amdgcn.fdot2.f32.bf16(<2 x bfloat> %{{.+}}, <2 x bfloat> %{{.+}}, float %{{.+}}, i1 true)
__device__ void test_fdot2c_f32_bf16_constexpr_clamp(global float* out,
                                                     bfloat2 a, bfloat2 b,
                                                     float c) {
  *out = __builtin_amdgcn_fdot2c_f32_bf16(a, b, c, clamp_on());
}
