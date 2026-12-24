// REQUIRES: amdgpu-registered-target
// RUN: %clang_cc1 -triple amdgpu6.00-amd-amdhsa -x hip -std=c++11 -fclangir \
// RUN: -fcuda-is-device -emit-cir %s -o %t.cir
// RUN: FileCheck --check-prefix=CIR --input-file=%t.cir %s

// RUN: %clang_cc1 -triple amdgpu6.00-amd-amdhsa -x hip -std=c++11 -fclangir \
// RUN: -fcuda-is-device -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t-cir.ll %s

// RUN: %clang_cc1 -triple amdgpu6.00-amd-amdhsa -x hip -std=c++11 \
// RUN: -fcuda-is-device -emit-llvm %s -o %t.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t.ll %s

#define __device__ __attribute__((device))

//===----------------------------------------------------------------------===//
// Test AMDGPU builtins
//===----------------------------------------------------------------------===//

// CIR-LABEL: @_Z18test_div_scale_f64PdPidd
// CIR: cir.call_llvm_intrinsic "amdgcn.div.scale" {{.*}} : (!cir.double, !cir.double, !cir.bool)
// LLVM: define{{.*}} void @_Z18test_div_scale_f64PdPidd
// LLVM: call { double, i1 } @llvm.amdgcn.div.scale.f64(double %{{.+}}, double %{{.+}}, i1 true)
__device__ void test_div_scale_f64(double* out, int* flagout, double a, double b)
{
  bool flag;
  *out = __builtin_amdgcn_div_scale(a, b, true, &flag);
  *flagout = flag;
}

// CIR-LABEL: @_Z18test_div_scale_f32PfPbff
// CIR: cir.call_llvm_intrinsic "amdgcn.div.scale" {{.*}} : (!cir.float, !cir.float, !cir.bool)
// LLVM: define{{.*}} void @_Z18test_div_scale_f32PfPbff
// LLVM: call { float, i1 } @llvm.amdgcn.div.scale.f32(float %{{.+}}, float %{{.+}}, i1 true)
__device__ void test_div_scale_f32(float* out, bool* flagout, float a, float b)
{
  bool flag;
  *out = __builtin_amdgcn_div_scalef(a, b, true, &flag);
  *flagout = flag;
}

// CIR-LABEL: @_Z27test_div_scale_f32_with_ptrPfPiPbff
// CIR: cir.call_llvm_intrinsic "amdgcn.div.scale" {{.*}} : (!cir.float, !cir.float, !cir.bool)
// LLVM: define{{.*}} void @_Z27test_div_scale_f32_with_ptrPfPiPbff
// LLVM: {{.*}}call{{.*}} { float, i1 } @llvm.amdgcn.div.scale.f32(float %{{.+}}, float %{{.+}}, i1 true)
__device__ void test_div_scale_f32_with_ptr(float* out, int* flagout, bool* flag, float a, float b)
{
  *out = __builtin_amdgcn_div_scalef(a, b, true, flag);
}

// CIR-LABEL: @_Z17test_div_fmas_f32Pdfffi
// CIR: cir.call_llvm_intrinsic "amdgcn.div.fmas" {{.*}} : (!cir.float, !cir.float, !cir.float, !cir.bool) -> !cir.float
// LLVM: define{{.*}} void @_Z17test_div_fmas_f32Pdfffi
// LLVM: call{{.*}} float @llvm.amdgcn.div.fmas.f32(float %{{.+}}, float %{{.+}}, float %{{.+}}, i1 %{{.*}})
__device__ void test_div_fmas_f32(double* out, float a, float b, float c, int d) {
  *out = __builtin_amdgcn_div_fmasf(a, b, c, d);
}

// CIR-LABEL: @_Z17test_div_fmas_f64Pddddi
// CIR: cir.call_llvm_intrinsic "amdgcn.div.fmas" {{.*}} : (!cir.double, !cir.double, !cir.double, !cir.bool) -> !cir.double
// LLVM: define{{.*}} void @_Z17test_div_fmas_f64Pddddi
// LLVM: call{{.*}} double @llvm.amdgcn.div.fmas.f64(double %{{.+}}, double %{{.+}}, double %{{.+}}, i1 %{{.*}})
__device__ void test_div_fmas_f64(double* out, double a, double b, double c, int d) {
  *out = __builtin_amdgcn_div_fmas(a, b, c, d);
}

// CIR-LABEL: @_Z15test_ds_swizzlePii
// CIR: cir.call_llvm_intrinsic "amdgcn.ds.swizzle" {{.*}} : (!s32i, !s32i) -> !s32i
// LLVM: define{{.*}} void @_Z15test_ds_swizzlePii
// LLVM: call{{.*}} i32 @llvm.amdgcn.ds.swizzle(i32 %{{.*}}, i32 32)
__device__ void test_ds_swizzle(int* out, int a) {
  *out = __builtin_amdgcn_ds_swizzle(a, 32);
}

// CIR-LABEL: @_Z18test_div_fixup_f32Pffff
// CIR: cir.call_llvm_intrinsic "amdgcn.div.fixup" {{.*}} : (!cir.float, !cir.float, !cir.float) -> !cir.float
// LLVM: define{{.*}} void @_Z18test_div_fixup_f32Pffff
// LLVM: call{{.*}} float @llvm.amdgcn.div.fixup.f32(float %{{.+}}, float %{{.+}}, float %{{.+}})
__device__ void test_div_fixup_f32(float* out, float a, float b, float c) {
  *out = __builtin_amdgcn_div_fixupf(a, b, c);
}

// CIR-LABEL: @_Z18test_div_fixup_f64Pdddd
// CIR: cir.call_llvm_intrinsic "amdgcn.div.fixup" {{.*}} : (!cir.double, !cir.double, !cir.double) -> !cir.double
// LLVM: define{{.*}} void @_Z18test_div_fixup_f64Pdddd
// LLVM: call{{.*}} double @llvm.amdgcn.div.fixup.f64(double %{{.+}}, double %{{.+}}, double %{{.+}})
__device__ void test_div_fixup_f64(double* out, double a, double b, double c) {
  *out = __builtin_amdgcn_div_fixup(a, b, c);
}

// CIR-LABEL: @_Z13test_readlanePiii
// CIR: cir.call_llvm_intrinsic "amdgcn.readlane" {{.*}} : (!s32i, !s32i) -> !s32i
// LLVM: define{{.*}} void @_Z13test_readlanePiii
// LLVM: call{{.*}} i32 @llvm.amdgcn.readlane.i32(i32 %{{.*}}, i32 %{{.*}})
__device__ void test_readlane(int* out, int a, int b) {
  *out = __builtin_amdgcn_readlane(a, b);
}

// CIR-LABEL: @_Z18test_readfirstlanePii
// CIR: cir.call_llvm_intrinsic "amdgcn.readfirstlane" {{.*}} : (!s32i) -> !s32i
// LLVM: define{{.*}} void @_Z18test_readfirstlanePii
// LLVM: call{{.*}} i32 @llvm.amdgcn.readfirstlane.i32(i32 %{{.*}})
__device__ void test_readfirstlane(int* out, int a) {
  *out = __builtin_amdgcn_readfirstlane(a);
}

// CIR-LABEL: @_Z17test_dispatch_ptr
// CIR: %{{.*}} = cir.call_llvm_intrinsic "amdgcn.dispatch.ptr" : () -> !cir.ptr<!void, target_address_space(4)>
// LLVM-LABEL: @_Z17test_dispatch_ptr
// LLVM: call{{.*}} ptr addrspace(4) @llvm.amdgcn.dispatch.ptr()
__device__ void test_dispatch_ptr(__attribute__((address_space(4))) void ** out) {
  *out = (__attribute__((address_space(4))) void *)__builtin_amdgcn_dispatch_ptr();
}

// CIR-LABEL: @_Z14test_grid_sizePj
// CIR: %[[P:.*]] = cir.call_llvm_intrinsic "amdgcn.dispatch.ptr" : () -> !cir.ptr<!void, target_address_space(4)>
// CIR: %[[OFF:.*]] = cir.const #cir.int<12> : !u64i
// CIR: %[[GEP:.*]] = cir.ptr_stride %[[P]], %[[OFF]]
// CIR: %[[PTR:.*]] = cir.cast bitcast %[[GEP]] : !cir.ptr<!void, target_address_space(4)> -> !cir.ptr<!u32i, target_address_space(4)>
// CIR: cir.load invariant align(4) %[[PTR]]
// CIR: cir.const #cir.int<16> : !u64i
// CIR: cir.const #cir.int<20> : !u64i
// LLVM-LABEL: @_Z14test_grid_sizePj
// LLVM: [[P:%.*]] = call{{.*}} ptr addrspace(4) @llvm.amdgcn.dispatch.ptr()
// LLVM: [[GEP:%.*]] = getelementptr i8, ptr addrspace(4) [[P]], i{{32|64}} 12
// LLVM: load i32, ptr addrspace(4) [[GEP]], align 4, {{.*}}!invariant.load
// LLVM: getelementptr i8, ptr addrspace(4) %{{.*}}, i{{32|64}} 16
// LLVM: getelementptr i8, ptr addrspace(4) %{{.*}}, i{{32|64}} 20
__device__ void test_grid_size(unsigned *out) {
  out[0] = __builtin_amdgcn_grid_size_x();
  out[1] = __builtin_amdgcn_grid_size_y();
  out[2] = __builtin_amdgcn_grid_size_z();
}

// CIR-LABEL: @_Z19test_workgroup_sizePj
// CIR: %[[P:.*]] = cir.call_llvm_intrinsic "amdgcn.implicitarg.ptr" : () -> !cir.ptr<!void, target_address_space(4)>
// CIR: %[[OFF:.*]] = cir.const #cir.int<12> : !u64i
// CIR: %[[GEP:.*]] = cir.ptr_stride inbounds %[[P]], %[[OFF]]
// CIR: %[[PTR:.*]] = cir.cast bitcast %[[GEP]] : !cir.ptr<!void, target_address_space(4)> -> !cir.ptr<!u16i, target_address_space(4)>
// CIR: %[[SIZE:.*]] = cir.load invariant align(2) %[[PTR]]
// CIR: cir.cast integral %[[SIZE]] : !u16i -> !u32i
// CIR: cir.const #cir.int<14> : !u64i
// CIR: cir.const #cir.int<16> : !u64i
// LLVM-LABEL: @_Z19test_workgroup_sizePj
// LLVM: [[P:%.*]] = call{{.*}} ptr addrspace(4) @llvm.amdgcn.implicitarg.ptr()
// LLVM: [[GEP:%.*]] = getelementptr inbounds i8, ptr addrspace(4) [[P]], i64 12
// LLVM: [[SIZE:%.*]] = load i16, ptr addrspace(4) [[GEP]], align 2, {{.*}}!invariant.load
// LLVM: zext i16 [[SIZE]] to i32
// LLVM: getelementptr inbounds i8, ptr addrspace(4) %{{.*}}, i64 14
// LLVM: getelementptr inbounds i8, ptr addrspace(4) %{{.*}}, i64 16
// LLVM-NOT: @llvm.amdgcn.workgroup.id
// LLVM: ret void
__device__ void test_workgroup_size(unsigned *out) {
  out[0] = __builtin_amdgcn_workgroup_size_x();
  out[1] = __builtin_amdgcn_workgroup_size_y();
  out[2] = __builtin_amdgcn_workgroup_size_z();
}

// CIR-LABEL: @_Z12test_rcp_f32Pff
// CIR: cir.call_llvm_intrinsic "amdgcn.rcp" {{.*}} : (!cir.float) -> !cir.float
// LLVM: define{{.*}} void @_Z12test_rcp_f32Pff
// LLVM: call{{.*}} float @llvm.amdgcn.rcp.f32(float %{{.*}})
__device__ void test_rcp_f32(float* out, float a) {
  *out = __builtin_amdgcn_rcpf(a);
}

// CIR-LABEL: @_Z12test_rcp_f64Pdd
// CIR: cir.call_llvm_intrinsic "amdgcn.rcp" {{.*}} : (!cir.double) -> !cir.double
// LLVM: define{{.*}} void @_Z12test_rcp_f64Pdd
// LLVM: call{{.*}} double @llvm.amdgcn.rcp.f64(double %{{.*}})
__device__ void test_rcp_f64(double* out, double a) {
  *out = __builtin_amdgcn_rcp(a);
}

// CIR-LABEL: @_Z12test_rsq_f32Pff
// CIR: cir.call_llvm_intrinsic "amdgcn.rsq" {{.*}} : (!cir.float) -> !cir.float
// LLVM: define{{.*}} void @_Z12test_rsq_f32Pff
// LLVM: call{{.*}} float @llvm.amdgcn.rsq.f32(float %{{.*}})
__device__ void test_rsq_f32(float* out, float a) {
  *out = __builtin_amdgcn_rsqf(a);
}

// CIR-LABEL: @_Z12test_rsq_f64Pdd
// CIR: cir.call_llvm_intrinsic "amdgcn.rsq" {{.*}} : (!cir.double) -> !cir.double
// LLVM: define{{.*}} void @_Z12test_rsq_f64Pdd
// LLVM: call{{.*}} double @llvm.amdgcn.rsq.f64(double %{{.*}})
__device__ void test_rsq_f64(double* out, double a) {
  *out = __builtin_amdgcn_rsq(a);
}

// CIR-LABEL: @_Z18test_rsq_clamp_f32Pff
// CIR: cir.call_llvm_intrinsic "amdgcn.rsq.clamp" {{.*}} : (!cir.float) -> !cir.float
// LLVM: define{{.*}} void @_Z18test_rsq_clamp_f32Pff
// LLVM: call{{.*}} float @llvm.amdgcn.rsq.clamp.f32(float %{{.*}})
__device__ void test_rsq_clamp_f32(float* out, float a) {
  *out = __builtin_amdgcn_rsq_clampf(a);
}

// CIR-LABEL: @_Z18test_rsq_clamp_f64Pdd
// CIR: cir.call_llvm_intrinsic "amdgcn.rsq.clamp" {{.*}} : (!cir.double) -> !cir.double
// LLVM: define{{.*}} void @_Z18test_rsq_clamp_f64Pdd
// LLVM: call{{.*}} double @llvm.amdgcn.rsq.clamp.f64(double %{{.*}})
__device__ void test_rsq_clamp_f64(double* out, double a) {
  *out = __builtin_amdgcn_rsq_clamp(a);
}

// CIR-LABEL: @_Z13test_sqrt_f32Pff
// CIR: cir.call_llvm_intrinsic "amdgcn.sqrt" {{.*}} : (!cir.float) -> !cir.float
// LLVM: define{{.*}} void @_Z13test_sqrt_f32Pff
// LLVM: call{{.*}} float @llvm.amdgcn.sqrt.f32(float %{{.*}})
__device__ void test_sqrt_f32(float* out, float a) {
  *out = __builtin_amdgcn_sqrtf(a);
}

// CIR-LABEL: @_Z13test_sqrt_f64Pdd
// CIR: cir.call_llvm_intrinsic "amdgcn.sqrt" {{.*}} : (!cir.double) -> !cir.double
// LLVM: define{{.*}} void @_Z13test_sqrt_f64Pdd
// LLVM: call{{.*}} double @llvm.amdgcn.sqrt.f64(double %{{.*}})
__device__ void test_sqrt_f64(double* out, double a) {
  *out = __builtin_amdgcn_sqrt(a);
}

// CIR-LABEL: @_Z13test_sinf_f32Pff
// CIR: cir.call_llvm_intrinsic "amdgcn.sin" {{.*}} : (!cir.float) -> !cir.float
// LLVM: define{{.*}} void @_Z13test_sinf_f32Pff
// LLVM: call{{.*}} float @llvm.amdgcn.sin.f32(float %{{.*}})
__device__ void test_sinf_f32(float* out, float a) {
  *out = __builtin_amdgcn_sinf(a);
}

// CIR-LABEL: @_Z13test_cosf_f32Pff
// CIR: cir.call_llvm_intrinsic "amdgcn.cos" {{.*}} : (!cir.float) -> !cir.float
// LLVM: define{{.*}} void @_Z13test_cosf_f32Pff
// LLVM: call{{.*}} float @llvm.amdgcn.cos.f32(float %{{.*}})
__device__ void test_cosf_f32(float* out, float a) {
  *out = __builtin_amdgcn_cosf(a);
}

// CIR-LABEL: @_Z13test_exp2_f32Pff
// CIR: cir.call_llvm_intrinsic "amdgcn.exp2" {{.*}} : (!cir.float) -> !cir.float
// LLVM: define{{.*}} void @_Z13test_exp2_f32Pff
// LLVM: call{{.*}} float @llvm.amdgcn.exp2.f32(float %{{.*}})
__device__ void test_exp2_f32(float* out, float a) {
  *out = __builtin_amdgcn_exp2f(a);
}

// CIR-LABEL: @_Z12test_log_f32Pff
// CIR: cir.call_llvm_intrinsic "amdgcn.log" {{.*}} : (!cir.float) -> !cir.float
// LLVM: define{{.*}} void @_Z12test_log_f32Pff
// LLVM: call{{.*}} float @llvm.amdgcn.log.f32(float %{{.*}})
__device__ void test_log_f32(float* out, float a) {
  *out = __builtin_amdgcn_logf(a);
}

// CIR-LABEL: @_Z18test_log_clamp_f32Pff
// CIR: cir.call_llvm_intrinsic "amdgcn.log.clamp" {{.*}} : (!cir.float) -> !cir.float
// LLVM: define{{.*}} void @_Z18test_log_clamp_f32Pff
// LLVM: call{{.*}} float @llvm.amdgcn.log.clamp.f32(float %{{.*}})
__device__ void test_log_clamp_f32(float* out, float a) {
  *out = __builtin_amdgcn_log_clampf(a);
}

// CIR-LABEL: @_Z19test_frexp_mant_f32Pff
// CIR: cir.call_llvm_intrinsic "amdgcn.frexp.mant" {{.*}} : (!cir.float) -> !cir.float
// LLVM: define{{.*}} void @_Z19test_frexp_mant_f32Pff
// LLVM: call{{.*}} float @llvm.amdgcn.frexp.mant.f32(float %{{.*}})
__device__ void test_frexp_mant_f32(float* out, float a) {
  *out = __builtin_amdgcn_frexp_mantf(a);
}

// CIR-LABEL: @_Z19test_frexp_mant_f64Pdd
// CIR: cir.call_llvm_intrinsic "amdgcn.frexp.mant" {{.*}} : (!cir.double) -> !cir.double
// LLVM: define{{.*}} void @_Z19test_frexp_mant_f64Pdd
// LLVM: call{{.*}} double @llvm.amdgcn.frexp.mant.f64(double %{{.*}})
__device__ void test_frexp_mant_f64(double* out, double a) {
  *out = __builtin_amdgcn_frexp_mant(a);
}

// CIR-LABEL: @_Z18test_frexp_exp_f32Pif
// CIR: cir.call_llvm_intrinsic "amdgcn.frexp.exp" {{.*}} : (!cir.float) -> !s32i
// LLVM: define{{.*}} void @_Z18test_frexp_exp_f32Pif
// LLVM: call{{.*}} i32 @llvm.amdgcn.frexp.exp.i32.f32(float %{{.*}})
__device__ void test_frexp_exp_f32(int* out, float a) {
  *out = __builtin_amdgcn_frexp_expf(a);
}

// CIR-LABEL: @_Z18test_frexp_exp_f64Pid
// CIR: cir.call_llvm_intrinsic "amdgcn.frexp.exp" {{.*}} : (!cir.double) -> !s32i
// LLVM: define{{.*}} void @_Z18test_frexp_exp_f64Pid
// LLVM: call{{.*}} i32 @llvm.amdgcn.frexp.exp.i32.f64(double %{{.*}})
__device__ void test_frexp_exp_f64(int* out, double a) {
  *out = __builtin_amdgcn_frexp_exp(a);
}

// CIR-LABEL: @_Z14test_fract_f32Pff
// CIR: cir.call_llvm_intrinsic "amdgcn.fract" {{.*}} : (!cir.float) -> !cir.float
// LLVM: define{{.*}} void @_Z14test_fract_f32Pff
// LLVM: call{{.*}} float @llvm.amdgcn.fract.f32(float %{{.+}})
__device__ void test_fract_f32(float* out, float a) {
  *out = __builtin_amdgcn_fractf(a);
}

// CIR-LABEL: @_Z14test_fract_f64Pdd
// CIR: cir.call_llvm_intrinsic "amdgcn.fract" {{.*}} : (!cir.double) -> !cir.double
// LLVM: define{{.*}} void @_Z14test_fract_f64Pdd
// LLVM: call{{.*}} double @llvm.amdgcn.fract.f64(double %{{.+}})
__device__ void test_fract_f64(double* out, double a) {
  *out = __builtin_amdgcn_fract(a);
}

// CIR-LABEL: @_Z14test_sicmp_i32Pmii
// CIR: [[CMP:%.+]] = cir.cmp eq %{{.+}}, %{{.+}} : !s32i
// CIR: cir.call_llvm_intrinsic "amdgcn.ballot" [[CMP]] : (!cir.bool) -> !u64i
// LLVM: define{{.*}} void @_Z14test_sicmp_i32Pmii
// LLVM: [[CMP:%.+]] = icmp eq i32 %{{.+}}, %{{.+}}
// LLVM: call{{.*}} i64 @llvm.amdgcn.ballot.i64(i1 [[CMP]])
__device__ void test_sicmp_i32(unsigned long* out, int a, int b) {
  *out = __builtin_amdgcn_sicmp(a, b, 32);
}

// CIR-LABEL: @_Z14test_uicmp_i32Pmjj
// CIR: [[CMP:%.+]] = cir.cmp eq %{{.+}}, %{{.+}} : !u32i
// CIR: cir.call_llvm_intrinsic "amdgcn.ballot" [[CMP]] : (!cir.bool) -> !u64i
// LLVM: define{{.*}} void @_Z14test_uicmp_i32Pmjj
// LLVM: [[CMP:%.+]] = icmp eq i32 %{{.+}}, %{{.+}}
// LLVM: call{{.*}} i64 @llvm.amdgcn.ballot.i64(i1 [[CMP]])
__device__ void test_uicmp_i32(unsigned long* out, unsigned a, unsigned b) {
  *out = __builtin_amdgcn_uicmp(a, b, 32);
}

// CIR-LABEL: @_Z14test_sicmp_i64Pmll
// CIR: [[CMP:%.+]] = cir.cmp gt %{{.+}}, %{{.+}} : !s64i
// CIR: cir.call_llvm_intrinsic "amdgcn.ballot" [[CMP]] : (!cir.bool) -> !u64i
// LLVM: define{{.*}} void @_Z14test_sicmp_i64Pmll
// LLVM: [[CMP:%.+]] = icmp sgt i64 %{{.+}}, %{{.+}}
// LLVM: call{{.*}} i64 @llvm.amdgcn.ballot.i64(i1 [[CMP]])
__device__ void test_sicmp_i64(unsigned long* out, long a, long b) {
  *out = __builtin_amdgcn_sicmpl(a, b, 39 - 1);
}

// CIR-LABEL: @_Z14test_uicmp_i64Pmmm
// CIR: [[CMP:%.+]] = cir.cmp ge %{{.+}}, %{{.+}} : !u64i
// CIR: cir.call_llvm_intrinsic "amdgcn.ballot" [[CMP]] : (!cir.bool) -> !u64i
// LLVM: define{{.*}} void @_Z14test_uicmp_i64Pmmm
// LLVM: [[CMP:%.+]] = icmp uge i64 %{{.+}}, %{{.+}}
// LLVM: call{{.*}} i64 @llvm.amdgcn.ballot.i64(i1 [[CMP]])
__device__ void test_uicmp_i64(unsigned long* out, unsigned long a, unsigned long b) {
  *out = __builtin_amdgcn_uicmpl(a, b, 30 + 5);
}

// CIR-LABEL: @_Z13test_fcmp_f32Pmff
// CIR: [[CMP:%.+]] = cir.fcmp ole %{{.+}}, %{{.+}} : !cir.float
// CIR: cir.call_llvm_intrinsic "amdgcn.ballot" [[CMP]] : (!cir.bool) -> !u64i
// LLVM: define{{.*}} void @_Z13test_fcmp_f32Pmff
// LLVM: [[CMP:%.+]] = fcmp {{.*}}ole float %{{.+}}, %{{.+}}
// LLVM: call{{.*}} i64 @llvm.amdgcn.ballot.i64(i1 [[CMP]])
__device__ void test_fcmp_f32(unsigned long* out, float a, float b) {
  *out = __builtin_amdgcn_fcmpf(a, b, 5);
}

// CIR-LABEL: @_Z13test_fcmp_f64Pmdd
// CIR: [[CMP:%.+]] = cir.fcmp one %{{.+}}, %{{.+}} : !cir.double
// CIR: cir.call_llvm_intrinsic "amdgcn.ballot" [[CMP]] : (!cir.bool) -> !u64i
// LLVM: define{{.*}} void @_Z13test_fcmp_f64Pmdd
// LLVM: [[CMP:%.+]] = fcmp {{.*}}one double %{{.+}}, %{{.+}}
// LLVM: call{{.*}} i64 @llvm.amdgcn.ballot.i64(i1 [[CMP]])
__device__ void test_fcmp_f64(unsigned long* out, double a, double b) {
  *out = __builtin_amdgcn_fcmp(a, b, 3 + 3);
}

// CIR-LABEL: @_Z19test_fcmp_f32_falsePmff
// CIR: [[CMP:%.+]] = cir.fcmp false %{{.+}}, %{{.+}} : !cir.float
// CIR: cir.call_llvm_intrinsic "amdgcn.ballot" [[CMP]] : (!cir.bool) -> !u64i
// LLVM: define{{.*}} void @_Z19test_fcmp_f32_falsePmff
// LLVM: [[CMP:%.+]] = fcmp {{.*}}false float %{{.+}}, %{{.+}}
// LLVM: call{{.*}} i64 @llvm.amdgcn.ballot.i64(i1 [[CMP]])
__device__ void test_fcmp_f32_false(unsigned long* out, float a, float b) {
  *out = __builtin_amdgcn_fcmpf(a, b, 0);
}

// CIR-LABEL: @_Z17test_fcmp_f32_oeqPmff
// CIR: [[CMP:%.+]] = cir.fcmp oeq %{{.+}}, %{{.+}} : !cir.float
// CIR: cir.call_llvm_intrinsic "amdgcn.ballot" [[CMP]] : (!cir.bool) -> !u64i
// LLVM: define{{.*}} void @_Z17test_fcmp_f32_oeqPmff
// LLVM: [[CMP:%.+]] = fcmp {{.*}}oeq float %{{.+}}, %{{.+}}
// LLVM: call{{.*}} i64 @llvm.amdgcn.ballot.i64(i1 [[CMP]])
__device__ void test_fcmp_f32_oeq(unsigned long* out, float a, float b) {
  *out = __builtin_amdgcn_fcmpf(a, b, 1);
}

// CIR-LABEL: @_Z17test_fcmp_f32_ogtPmff
// CIR: [[CMP:%.+]] = cir.fcmp ogt %{{.+}}, %{{.+}} : !cir.float
// CIR: cir.call_llvm_intrinsic "amdgcn.ballot" [[CMP]] : (!cir.bool) -> !u64i
// LLVM: define{{.*}} void @_Z17test_fcmp_f32_ogtPmff
// LLVM: [[CMP:%.+]] = fcmp {{.*}}ogt float %{{.+}}, %{{.+}}
// LLVM: call{{.*}} i64 @llvm.amdgcn.ballot.i64(i1 [[CMP]])
__device__ void test_fcmp_f32_ogt(unsigned long* out, float a, float b) {
  *out = __builtin_amdgcn_fcmpf(a, b, 2);
}

// CIR-LABEL: @_Z17test_fcmp_f32_ogePmff
// CIR: [[CMP:%.+]] = cir.fcmp oge %{{.+}}, %{{.+}} : !cir.float
// CIR: cir.call_llvm_intrinsic "amdgcn.ballot" [[CMP]] : (!cir.bool) -> !u64i
// LLVM: define{{.*}} void @_Z17test_fcmp_f32_ogePmff
// LLVM: [[CMP:%.+]] = fcmp {{.*}}oge float %{{.+}}, %{{.+}}
// LLVM: call{{.*}} i64 @llvm.amdgcn.ballot.i64(i1 [[CMP]])
__device__ void test_fcmp_f32_oge(unsigned long* out, float a, float b) {
  *out = __builtin_amdgcn_fcmpf(a, b, 3);
}

// CIR-LABEL: @_Z17test_fcmp_f32_oltPmff
// CIR: [[CMP:%.+]] = cir.fcmp olt %{{.+}}, %{{.+}} : !cir.float
// CIR: cir.call_llvm_intrinsic "amdgcn.ballot" [[CMP]] : (!cir.bool) -> !u64i
// LLVM: define{{.*}} void @_Z17test_fcmp_f32_oltPmff
// LLVM: [[CMP:%.+]] = fcmp {{.*}}olt float %{{.+}}, %{{.+}}
// LLVM: call{{.*}} i64 @llvm.amdgcn.ballot.i64(i1 [[CMP]])
__device__ void test_fcmp_f32_olt(unsigned long* out, float a, float b) {
  *out = __builtin_amdgcn_fcmpf(a, b, 4);
}

// CIR-LABEL: @_Z17test_fcmp_f32_ordPmff
// CIR: [[CMP:%.+]] = cir.fcmp ord %{{.+}}, %{{.+}} : !cir.float
// CIR: cir.call_llvm_intrinsic "amdgcn.ballot" [[CMP]] : (!cir.bool) -> !u64i
// LLVM: define{{.*}} void @_Z17test_fcmp_f32_ordPmff
// LLVM: [[CMP:%.+]] = fcmp {{.*}}ord float %{{.+}}, %{{.+}}
// LLVM: call{{.*}} i64 @llvm.amdgcn.ballot.i64(i1 [[CMP]])
__device__ void test_fcmp_f32_ord(unsigned long* out, float a, float b) {
  *out = __builtin_amdgcn_fcmpf(a, b, 7);
}

// CIR-LABEL: @_Z17test_fcmp_f32_ueqPmff
// CIR: [[CMP:%.+]] = cir.fcmp ueq %{{.+}}, %{{.+}} : !cir.float
// CIR: cir.call_llvm_intrinsic "amdgcn.ballot" [[CMP]] : (!cir.bool) -> !u64i
// LLVM: define{{.*}} void @_Z17test_fcmp_f32_ueqPmff
// LLVM: [[CMP:%.+]] = fcmp {{.*}}ueq float %{{.+}}, %{{.+}}
// LLVM: call{{.*}} i64 @llvm.amdgcn.ballot.i64(i1 [[CMP]])
__device__ void test_fcmp_f32_ueq(unsigned long* out, float a, float b) {
  *out = __builtin_amdgcn_fcmpf(a, b, 9);
}

// CIR-LABEL: @_Z17test_fcmp_f32_ugtPmff
// CIR: [[CMP:%.+]] = cir.fcmp ugt %{{.+}}, %{{.+}} : !cir.float
// CIR: cir.call_llvm_intrinsic "amdgcn.ballot" [[CMP]] : (!cir.bool) -> !u64i
// LLVM: define{{.*}} void @_Z17test_fcmp_f32_ugtPmff
// LLVM: [[CMP:%.+]] = fcmp {{.*}}ugt float %{{.+}}, %{{.+}}
// LLVM: call{{.*}} i64 @llvm.amdgcn.ballot.i64(i1 [[CMP]])
__device__ void test_fcmp_f32_ugt(unsigned long* out, float a, float b) {
  *out = __builtin_amdgcn_fcmpf(a, b, 10);
}

// CIR-LABEL: @_Z17test_fcmp_f32_ugePmff
// CIR: [[CMP:%.+]] = cir.fcmp uge %{{.+}}, %{{.+}} : !cir.float
// CIR: cir.call_llvm_intrinsic "amdgcn.ballot" [[CMP]] : (!cir.bool) -> !u64i
// LLVM: define{{.*}} void @_Z17test_fcmp_f32_ugePmff
// LLVM: [[CMP:%.+]] = fcmp {{.*}}uge float %{{.+}}, %{{.+}}
// LLVM: call{{.*}} i64 @llvm.amdgcn.ballot.i64(i1 [[CMP]])
__device__ void test_fcmp_f32_uge(unsigned long* out, float a, float b) {
  *out = __builtin_amdgcn_fcmpf(a, b, 11);
}

// CIR-LABEL: @_Z17test_fcmp_f32_ultPmff
// CIR: [[CMP:%.+]] = cir.fcmp ult %{{.+}}, %{{.+}} : !cir.float
// CIR: cir.call_llvm_intrinsic "amdgcn.ballot" [[CMP]] : (!cir.bool) -> !u64i
// LLVM: define{{.*}} void @_Z17test_fcmp_f32_ultPmff
// LLVM: [[CMP:%.+]] = fcmp {{.*}}ult float %{{.+}}, %{{.+}}
// LLVM: call{{.*}} i64 @llvm.amdgcn.ballot.i64(i1 [[CMP]])
__device__ void test_fcmp_f32_ult(unsigned long* out, float a, float b) {
  *out = __builtin_amdgcn_fcmpf(a, b, 12);
}

// CIR-LABEL: @_Z17test_fcmp_f32_ulePmff
// CIR: [[CMP:%.+]] = cir.fcmp ule %{{.+}}, %{{.+}} : !cir.float
// CIR: cir.call_llvm_intrinsic "amdgcn.ballot" [[CMP]] : (!cir.bool) -> !u64i
// LLVM: define{{.*}} void @_Z17test_fcmp_f32_ulePmff
// LLVM: [[CMP:%.+]] = fcmp {{.*}}ule float %{{.+}}, %{{.+}}
// LLVM: call{{.*}} i64 @llvm.amdgcn.ballot.i64(i1 [[CMP]])
__device__ void test_fcmp_f32_ule(unsigned long* out, float a, float b) {
  *out = __builtin_amdgcn_fcmpf(a, b, 13);
}

// CIR-LABEL: @_Z18test_fcmp_f32_truePmff
// CIR: [[CMP:%.+]] = cir.fcmp true %{{.+}}, %{{.+}} : !cir.float
// CIR: cir.call_llvm_intrinsic "amdgcn.ballot" [[CMP]] : (!cir.bool) -> !u64i
// LLVM: define{{.*}} void @_Z18test_fcmp_f32_truePmff
// LLVM: [[CMP:%.+]] = fcmp {{.*}}true float %{{.+}}, %{{.+}}
// LLVM: call{{.*}} i64 @llvm.amdgcn.ballot.i64(i1 [[CMP]])
__device__ void test_fcmp_f32_true(unsigned long* out, float a, float b) {
  *out = __builtin_amdgcn_fcmpf(a, b, 15);
}

// CIR-LABEL: @_Z17test_fcmp_f32_unoPmff
// CIR: [[CMP:%.+]] = cir.fcmp uno %{{.+}}, %{{.+}} : !cir.float
// CIR: cir.call_llvm_intrinsic "amdgcn.ballot" [[CMP]] : (!cir.bool) -> !u64i
// LLVM: define{{.*}} void @_Z17test_fcmp_f32_unoPmff
// LLVM: [[CMP:%.+]] = fcmp {{.*}}uno float %{{.+}}, %{{.+}}
// LLVM: call{{.*}} i64 @llvm.amdgcn.ballot.i64(i1 [[CMP]])
__device__ void test_fcmp_f32_uno(unsigned long* out, float a, float b) {
  *out = __builtin_amdgcn_fcmpf(a, b, 8);
}

// CIR-LABEL: @_Z17test_fcmp_f32_unePmff
// CIR: [[CMP:%.+]] = cir.fcmp une %{{.+}}, %{{.+}} : !cir.float
// CIR: cir.call_llvm_intrinsic "amdgcn.ballot" [[CMP]] : (!cir.bool) -> !u64i
// LLVM: define{{.*}} void @_Z17test_fcmp_f32_unePmff
// LLVM: [[CMP:%.+]] = fcmp {{.*}}une float %{{.+}}, %{{.+}}
// LLVM: call{{.*}} i64 @llvm.amdgcn.ballot.i64(i1 [[CMP]])
__device__ void test_fcmp_f32_une(unsigned long* out, float a, float b) {
  *out = __builtin_amdgcn_fcmpf(a, b, 14);
}

// CIR-LABEL: @_Z19test_trig_preop_f32Pffi
// CIR: cir.call_llvm_intrinsic "amdgcn.trig.preop" {{.*}} : (!cir.float, !s32i) -> !cir.float
// LLVM: define{{.*}} void @_Z19test_trig_preop_f32Pffi
// LLVM: call{{.*}} float @llvm.amdgcn.trig.preop.f32(float %{{.+}}, i32 %{{.+}})
__device__ void test_trig_preop_f32(float* out, float a, int b) {
  *out = __builtin_amdgcn_trig_preopf(a, b);
}

// CIR-LABEL: @_Z19test_trig_preop_f64Pddi
// CIR: cir.call_llvm_intrinsic "amdgcn.trig.preop" {{.*}} : (!cir.double, !s32i) -> !cir.double
// LLVM: define{{.*}} void @_Z19test_trig_preop_f64Pddi
// LLVM: call{{.*}} double @llvm.amdgcn.trig.preop.f64(double %{{.+}}, i32 %{{.+}})
__device__ void test_trig_preop_f64(double* out, double a, int b) {
  *out = __builtin_amdgcn_trig_preop(a, b);
}

// CIR-LABEL: @_Z14test_ldexp_f32Pffi
// CIR: cir.call_llvm_intrinsic "ldexp" {{.*}} : (!cir.float, !s32i) -> !cir.float
// LLVM: define{{.*}} void @_Z14test_ldexp_f32Pffi
// LLVM: call{{.*}} float @llvm.ldexp.f32.i32(float %{{.*}}, i32 %{{.*}})
__device__ void test_ldexp_f32(float* out, float a, int b) {
  *out = __builtin_amdgcn_ldexpf(a, b);
}

// CIR-LABEL: @_Z14test_ldexp_f64Pddi
// CIR: cir.call_llvm_intrinsic "ldexp" {{.*}} : (!cir.double, !s32i) -> !cir.double
// LLVM: define{{.*}} void @_Z14test_ldexp_f64Pddi
// LLVM: call{{.*}} double @llvm.ldexp.f64.i32(double %{{.*}}, i32 %{{.*}})
__device__ void test_ldexp_f64(double* out, double a, int b) {
  *out = __builtin_amdgcn_ldexp(a, b);
}

// CIR-LABEL: @_Z14test_class_f32Pbfi
// CIR: cir.call_llvm_intrinsic "amdgcn.class" {{.*}} : (!cir.float, !s32i) -> !cir.bool
// LLVM: define{{.*}} void @_Z14test_class_f32Pbfi
// LLVM: call{{.*}} i1 @llvm.amdgcn.class.f32(float %{{.*}}, i32 %{{.*}})
__device__ void test_class_f32(bool* out, float a, int b) {
  *out = __builtin_amdgcn_classf(a, b);
}

// CIR-LABEL: @_Z14test_class_f64Pbdi
// CIR: cir.call_llvm_intrinsic "amdgcn.class" {{.*}} : (!cir.double, !s32i) -> !cir.bool
// LLVM: define{{.*}} void @_Z14test_class_f64Pbdi
// LLVM: call{{.*}} i1 @llvm.amdgcn.class.f64(double %{{.*}}, i32 %{{.*}})
__device__ void test_class_f64(bool* out, double a, int b) {
  *out = __builtin_amdgcn_class(a, b);
}

// CIR-LABEL: @_Z14test_fmed3_f32Pffff
// CIR: cir.call_llvm_intrinsic "amdgcn.fmed3" {{.*}} : (!cir.float, !cir.float, !cir.float) -> !cir.float
// LLVM: define{{.*}} void @_Z14test_fmed3_f32Pffff
// LLVM: call{{.*}} float @llvm.amdgcn.fmed3.f32(float %{{.+}}, float %{{.+}}, float %{{.+}})
__device__ void test_fmed3_f32(float* out, float a, float b, float c) {
  *out = __builtin_amdgcn_fmed3f(a, b, c);
}

// CIR-LABEL: @_Z9test_lerpPjjjj
// CIR: cir.call_llvm_intrinsic "amdgcn.lerp" {{.*}} : (!u32i, !u32i, !u32i) -> !u32i
// LLVM: define{{.*}} void @_Z9test_lerpPjjjj
// LLVM: call{{.*}} i32 @llvm.amdgcn.lerp(i32 %{{.+}}, i32 %{{.+}}, i32 %{{.+}})
__device__ void test_lerp(unsigned int* out, unsigned int src0, unsigned int src1,
                          unsigned int src2) {
  *out = __builtin_amdgcn_lerp(src0, src1, src2);
}

// CIR-LABEL: @_Z13test_alignbitPjjjj
// CIR: %[[SRC0:.*]] = cir.load{{.*}}
// CIR: %[[SRC1:.*]] = cir.load{{.*}}
// CIR: %[[SRC2:.*]] = cir.load{{.*}}
// CIR: cir.fshr %[[SRC0]], %[[SRC1]], %[[SRC2]] : !u32i
// LLVM: define{{.*}} void @_Z13test_alignbitPjjjj
// LLVM: %[[SRC0:.*]] = load i32
// LLVM: %[[SRC1:.*]] = load i32
// LLVM: %[[SRC2:.*]] = load i32
// LLVM: call{{.*}} i32 @llvm.fshr.i32(i32 %[[SRC0]], i32 %[[SRC1]], i32 %[[SRC2]])
__device__ void test_alignbit(unsigned int* out, unsigned int src0, unsigned int src1,
                              unsigned int src2) {
  *out = __builtin_amdgcn_alignbit(src0, src1, src2);
}

// CIR-LABEL: @_Z9test_ubfePjjjj
// CIR: cir.call_llvm_intrinsic "amdgcn.ubfe" {{.*}} : (!u32i, !u32i, !u32i) -> !u32i
// LLVM: define{{.*}} void @_Z9test_ubfePjjjj
// LLVM: call{{.*}} i32 @llvm.amdgcn.ubfe.i32(i32 %{{.+}}, i32 %{{.+}}, i32 %{{.+}})
__device__ void test_ubfe(unsigned int* out, unsigned int src0, unsigned int src1,
                          unsigned int src2) {
  *out = __builtin_amdgcn_ubfe(src0, src1, src2);
}

// CIR-LABEL: @_Z9test_sbfePjjjj
// CIR: cir.call_llvm_intrinsic "amdgcn.sbfe" {{.*}} : (!u32i, !u32i, !u32i) -> !u32i
// LLVM: define{{.*}} void @_Z9test_sbfePjjjj
// LLVM: call{{.*}} i32 @llvm.amdgcn.sbfe.i32(i32 %{{.+}}, i32 %{{.+}}, i32 %{{.+}})
__device__ void test_sbfe(unsigned int* out, unsigned int src0, unsigned int src1,
                          unsigned int src2) {
  *out = __builtin_amdgcn_sbfe(src0, src1, src2);
}

// CIR-LABEL: @_Z17test_wave_shufflePiii
// CIR: cir.call_llvm_intrinsic "amdgcn.wave.shuffle" {{.*}} : (!s32i, !s32i) -> !s32i
// LLVM: define{{.*}} void @_Z17test_wave_shufflePiii
// LLVM: {{.*}}call{{.*}} i32 @llvm.amdgcn.wave.shuffle.i32(i32 %{{.+}}, i32 %{{.+}})
__device__ void test_wave_shuffle(int* out, int a, int b)
{
  *out = __builtin_amdgcn_wave_shuffle(a, b);
}

// CIR-LABEL: @_Z14test_ds_appendPiS_(
// CIR: [[APPEND_FALSE:%.+]] = cir.const #false
// CIR: cir.call_llvm_intrinsic "amdgcn.ds.append" %{{[^, ]+}}, [[APPEND_FALSE]]
// CIR-SAME: : (!cir.ptr<!s32i, target_address_space(3)>, !cir.bool) -> !s32i
// LLVM-LABEL: define{{.*}} void @_Z14test_ds_appendPiS_(
// LLVM: call{{.*}} i32 @llvm.amdgcn.ds.append.p3(ptr addrspace(3) %{{[^, ]+}}, i1 false)
__device__ void test_ds_append(int *out, int *ptr) 
{
  *out = __builtin_amdgcn_ds_append(ptr);
}

// CIR-LABEL: @_Z15test_ds_consumePiS_(
// CIR: [[CONSUME_FALSE:%.+]] = cir.const #false
// CIR: cir.call_llvm_intrinsic "amdgcn.ds.consume" %{{[^, ]+}}, [[CONSUME_FALSE]]
// CIR-SAME: : (!cir.ptr<!s32i, target_address_space(3)>, !cir.bool) -> !s32i
// LLVM-LABEL: define{{.*}} void @_Z15test_ds_consumePiS_(
// LLVM: call{{.*}} i32 @llvm.amdgcn.ds.consume.p3(ptr addrspace(3) %{{[^, ]+}}, i1 false)
__device__ void test_ds_consume(int *out, int *ptr) 
{
  *out = __builtin_amdgcn_ds_consume(ptr);
}

typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned int v2u32 __attribute__((ext_vector_type(2)));
typedef unsigned int v3u32 __attribute__((ext_vector_type(3)));
typedef unsigned int v4u32 __attribute__((ext_vector_type(4)));

// CIR-LABEL: @_Z24test_raw_buffer_store_b8hu22__amdgpu_buffer_rsrc_t
// CIR: cir.call_llvm_intrinsic "amdgcn.raw.ptr.buffer.store" {{.*}} : (!u8i, !cir.ptr<!void, target_address_space(8)>, !s32i, !s32i, !s32i) -> !void
// LLVM: define{{.*}} void @_Z24test_raw_buffer_store_b8hu22__amdgpu_buffer_rsrc_t
// LLVM: call void @llvm.amdgcn.raw.ptr.buffer.store.i8(i8 %{{.+}}, ptr addrspace(8) %{{.+}}, i32 0, i32 0, i32 0)
__device__ void test_raw_buffer_store_b8(u8 val, __amdgpu_buffer_rsrc_t rsrc) {
  __builtin_amdgcn_raw_buffer_store_b8(val, rsrc, 0, 0, 0);
}

// CIR-LABEL: @_Z25test_raw_buffer_store_b16tu22__amdgpu_buffer_rsrc_t
// CIR: cir.call_llvm_intrinsic "amdgcn.raw.ptr.buffer.store" {{.*}} : (!u16i, !cir.ptr<!void, target_address_space(8)>, !s32i, !s32i, !s32i) -> !void
// LLVM: define{{.*}} void @_Z25test_raw_buffer_store_b16tu22__amdgpu_buffer_rsrc_t
// LLVM: call void @llvm.amdgcn.raw.ptr.buffer.store.i16(i16 %{{.+}}, ptr addrspace(8) %{{.+}}, i32 0, i32 0, i32 0)
__device__ void test_raw_buffer_store_b16(u16 val, __amdgpu_buffer_rsrc_t rsrc) {
  __builtin_amdgcn_raw_buffer_store_b16(val, rsrc, 0, 0, 0);
}

// CIR-LABEL: @_Z25test_raw_buffer_store_b32ju22__amdgpu_buffer_rsrc_t
// CIR: cir.call_llvm_intrinsic "amdgcn.raw.ptr.buffer.store" {{.*}} : (!u32i, !cir.ptr<!void, target_address_space(8)>, !s32i, !s32i, !s32i) -> !void
// LLVM: define{{.*}} void @_Z25test_raw_buffer_store_b32ju22__amdgpu_buffer_rsrc_t
// LLVM: call void @llvm.amdgcn.raw.ptr.buffer.store.i32(i32 %{{.+}}, ptr addrspace(8) %{{.+}}, i32 0, i32 0, i32 0)
__device__ void test_raw_buffer_store_b32(u32 val, __amdgpu_buffer_rsrc_t rsrc) {
  __builtin_amdgcn_raw_buffer_store_b32(val, rsrc, 0, 0, 0);
}

// CIR-LABEL: @_Z25test_raw_buffer_store_b64Dv2_ju22__amdgpu_buffer_rsrc_t
// CIR: cir.call_llvm_intrinsic "amdgcn.raw.ptr.buffer.store" {{.*}} : (!cir.vector<2 x !u32i>, !cir.ptr<!void, target_address_space(8)>, !s32i, !s32i, !s32i) -> !void
// LLVM: define{{.*}} void @_Z25test_raw_buffer_store_b64Dv2_ju22__amdgpu_buffer_rsrc_t
// LLVM: call void @llvm.amdgcn.raw.ptr.buffer.store.v2i32(<2 x i32> %{{.+}}, ptr addrspace(8) %{{.+}}, i32 0, i32 0, i32 0)
__device__ void test_raw_buffer_store_b64(v2u32 val, __amdgpu_buffer_rsrc_t rsrc) {
  __builtin_amdgcn_raw_buffer_store_b64(val, rsrc, 0, 0, 0);
}

// CIR-LABEL: @_Z25test_raw_buffer_store_b96Dv3_ju22__amdgpu_buffer_rsrc_t
// CIR: cir.call_llvm_intrinsic "amdgcn.raw.ptr.buffer.store" {{.*}} : (!cir.vector<3 x !u32i>, !cir.ptr<!void, target_address_space(8)>, !s32i, !s32i, !s32i) -> !void
// LLVM: define{{.*}} void @_Z25test_raw_buffer_store_b96Dv3_ju22__amdgpu_buffer_rsrc_t
// LLVM: call void @llvm.amdgcn.raw.ptr.buffer.store.v3i32(<3 x i32> %{{.+}}, ptr addrspace(8) %{{.+}}, i32 0, i32 0, i32 0)
__device__ void test_raw_buffer_store_b96(v3u32 val, __amdgpu_buffer_rsrc_t rsrc) {
  __builtin_amdgcn_raw_buffer_store_b96(val, rsrc, 0, 0, 0);
}

// CIR-LABEL: @_Z26test_raw_buffer_store_b128Dv4_ju22__amdgpu_buffer_rsrc_t
// CIR: cir.call_llvm_intrinsic "amdgcn.raw.ptr.buffer.store" {{.*}} : (!cir.vector<4 x !u32i>, !cir.ptr<!void, target_address_space(8)>, !s32i, !s32i, !s32i) -> !void
// LLVM: define{{.*}} void @_Z26test_raw_buffer_store_b128Dv4_ju22__amdgpu_buffer_rsrc_t
// LLVM: call void @llvm.amdgcn.raw.ptr.buffer.store.v4i32(<4 x i32> %{{.+}}, ptr addrspace(8) %{{.+}}, i32 0, i32 0, i32 0)
__device__ void test_raw_buffer_store_b128(v4u32 val, __amdgpu_buffer_rsrc_t rsrc) {
  __builtin_amdgcn_raw_buffer_store_b128(val, rsrc, 0, 0, 0);
}

// CIR-LABEL: @_Z23test_raw_buffer_load_b8u22__amdgpu_buffer_rsrc_t
// CIR: cir.call_llvm_intrinsic "amdgcn.raw.ptr.buffer.load" {{.*}} : (!cir.ptr<!void, target_address_space(8)>, !s32i, !s32i, !s32i) -> !u8i
// LLVM: define{{.*}} @_Z23test_raw_buffer_load_b8u22__amdgpu_buffer_rsrc_t
// LLVM: call i8 @llvm.amdgcn.raw.ptr.buffer.load.i8(ptr addrspace(8) %{{.+}}, i32 0, i32 0, i32 0)
__device__ u8 test_raw_buffer_load_b8(__amdgpu_buffer_rsrc_t rsrc) {
  return __builtin_amdgcn_raw_buffer_load_b8(rsrc, 0, 0, 0);
}

// CIR-LABEL: @_Z24test_raw_buffer_load_b16u22__amdgpu_buffer_rsrc_t
// CIR: cir.call_llvm_intrinsic "amdgcn.raw.ptr.buffer.load" {{.*}} : (!cir.ptr<!void, target_address_space(8)>, !s32i, !s32i, !s32i) -> !u16i
// LLVM: define{{.*}} @_Z24test_raw_buffer_load_b16u22__amdgpu_buffer_rsrc_t
// LLVM: call i16 @llvm.amdgcn.raw.ptr.buffer.load.i16(ptr addrspace(8) %{{.+}}, i32 0, i32 0, i32 0)
__device__ u16 test_raw_buffer_load_b16(__amdgpu_buffer_rsrc_t rsrc) {
  return __builtin_amdgcn_raw_buffer_load_b16(rsrc, 0, 0, 0);
}

// CIR-LABEL: @_Z24test_raw_buffer_load_b32u22__amdgpu_buffer_rsrc_t
// CIR: cir.call_llvm_intrinsic "amdgcn.raw.ptr.buffer.load" {{.*}} : (!cir.ptr<!void, target_address_space(8)>, !s32i, !s32i, !s32i) -> !u32i
// LLVM: define{{.*}} @_Z24test_raw_buffer_load_b32u22__amdgpu_buffer_rsrc_t
// LLVM: call i32 @llvm.amdgcn.raw.ptr.buffer.load.i32(ptr addrspace(8) %{{.+}}, i32 0, i32 0, i32 0)
__device__ u32 test_raw_buffer_load_b32(__amdgpu_buffer_rsrc_t rsrc) {
  return __builtin_amdgcn_raw_buffer_load_b32(rsrc, 0, 0, 0);
}

// CIR-LABEL: @_Z24test_raw_buffer_load_b64u22__amdgpu_buffer_rsrc_t
// CIR: cir.call_llvm_intrinsic "amdgcn.raw.ptr.buffer.load" {{.*}} : (!cir.ptr<!void, target_address_space(8)>, !s32i, !s32i, !s32i) -> !cir.vector<2 x !u32i>
// LLVM: define{{.*}} @_Z24test_raw_buffer_load_b64u22__amdgpu_buffer_rsrc_t
// LLVM: call <2 x i32> @llvm.amdgcn.raw.ptr.buffer.load.v2i32(ptr addrspace(8) %{{.+}}, i32 0, i32 0, i32 0)
__device__ v2u32 test_raw_buffer_load_b64(__amdgpu_buffer_rsrc_t rsrc) {
  return __builtin_amdgcn_raw_buffer_load_b64(rsrc, 0, 0, 0);
}

// CIR-LABEL: @_Z24test_raw_buffer_load_b96u22__amdgpu_buffer_rsrc_t
// CIR: cir.call_llvm_intrinsic "amdgcn.raw.ptr.buffer.load" {{.*}} : (!cir.ptr<!void, target_address_space(8)>, !s32i, !s32i, !s32i) -> !cir.vector<3 x !u32i>
// LLVM: define{{.*}} @_Z24test_raw_buffer_load_b96u22__amdgpu_buffer_rsrc_t
// LLVM: call <3 x i32> @llvm.amdgcn.raw.ptr.buffer.load.v3i32(ptr addrspace(8) %{{.+}}, i32 0, i32 0, i32 0)
__device__ v3u32 test_raw_buffer_load_b96(__amdgpu_buffer_rsrc_t rsrc) {
  return __builtin_amdgcn_raw_buffer_load_b96(rsrc, 0, 0, 0);
}


// CIR-LABEL: @_Z25test_raw_buffer_load_b128u22__amdgpu_buffer_rsrc_t
// CIR: cir.call_llvm_intrinsic "amdgcn.raw.ptr.buffer.load" {{.*}} : (!cir.ptr<!void, target_address_space(8)>, !s32i, !s32i, !s32i) -> !cir.vector<4 x !u32i>
// LLVM: define{{.*}} @_Z25test_raw_buffer_load_b128u22__amdgpu_buffer_rsrc_t
// LLVM: call <4 x i32> @llvm.amdgcn.raw.ptr.buffer.load.v4i32(ptr addrspace(8) %{{.+}}, i32 0, i32 0, i32 0)
__device__ v4u32 test_raw_buffer_load_b128(__amdgpu_buffer_rsrc_t rsrc) {
  return __builtin_amdgcn_raw_buffer_load_b128(rsrc, 0, 0, 0);
}
