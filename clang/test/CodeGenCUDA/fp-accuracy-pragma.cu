// RUN: %clang_cc1 -triple amdgpu-amd-amdhsa -x hip -fcuda-is-device -emit-llvm -o - %s | FileCheck --check-prefixes=CHECK,CRDIV %s
// RUN: %clang_cc1 -triple amdgpu-amd-amdhsa -x hip -fcuda-is-device -fno-hip-fp32-correctly-rounded-divide-sqrt -emit-llvm -o - %s | FileCheck --check-prefixes=CHECK,NCRDIV %s
// RUN: %clang_cc1 -triple nvptx64 -fcuda-is-device -emit-llvm -o - %s | FileCheck --check-prefixes=CHECK,CRDIV %s
// RUN: %clang_cc1 -triple x86_64 -x hip -emit-llvm -o - %s | FileCheck --check-prefixes=HOST %s
// RUN: %clang_cc1 -triple x86_64 -emit-llvm -o - %s | FileCheck --check-prefixes=HOST %s

// Check that '#pragma clang fp accuracy' overrides both settings of
// -f[no-]hip-fp32-correctly-rounded-divide-sqrt in device code, and also
// applies to host code.

#define __device__ __attribute__((device))
#define __host__ __attribute__((host))

// The NCRDIV default is the same 2.5 ULP node as accuracy(2.5).
// CHECK-LABEL: @_Z9div_plainff(
// CRDIV: fdiv{{.*}} float %{{.*}}, %{{[^ ,]+}}{{$}}
// NCRDIV: fdiv{{.*}} float %{{.*}}, %{{.*}}, !fpmath ![[ACC2_5:[0-9]+]]
__device__ float div_plain(float x, float y) {
  return x / y;
}

__host__ __device__ inline float rcp(float x) {
#pragma clang fp accuracy(2.5)
  return 1.0f / x;
}

// CHECK-LABEL: @_Z11use_rcp_devf(
// CHECK-LABEL: @_Z3rcpf(
// CRDIV: fdiv{{.*}} float 1.000000e+00, %{{.*}}, !fpmath ![[ACC2_5:[0-9]+]]
// NCRDIV: fdiv{{.*}} float 1.000000e+00, %{{.*}}, !fpmath ![[ACC2_5]]
__device__ float use_rcp_dev(float x) { return rcp(x); }

// HOST-LABEL: @_Z12use_rcp_hostf(
// HOST-LABEL: @_Z3rcpf(
// HOST: fdiv{{.*}} float 1.000000e+00, %{{.*}}, !fpmath ![[HOST_ACC2_5:[0-9]+]]
float use_rcp_host(float x) { return rcp(x); }

typedef float float4 __attribute__((ext_vector_type(4)));

// CHECK-LABEL: @_Z10div_vectorDv4_fS_(
// CRDIV: fdiv{{.*}} <4 x float> %{{.*}}, %{{[^ ,]+}}{{$}}
// NCRDIV: fdiv{{.*}} <4 x float> %{{.*}}, %{{.*}}, !fpmath ![[ACC2_5]]
// CHECK: fdiv{{.*}} <4 x float> splat (float 1.000000e+00), %{{.*}}, !fpmath ![[ACC2_5]]
// CHECK: fdiv{{.*}} <4 x float> %{{.*}}, %{{[^ ,]+}}{{$}}
__device__ float4 div_vector(float4 x, float4 y) {
  float4 r = x / y;
  {
#pragma clang fp accuracy(2.5)
    r += 1.0f / x;
  }
  {
#pragma clang fp accuracy(0)
    r += x / y;
  }
  return r;
}

// CHECK-LABEL: @_Z11sqrt_vectorDv4_f(
// CHECK: call{{.*}} <4 x float> @llvm.sqrt.v4f32(<4 x float> %{{.*}}), !fpmath ![[ACC1:[0-9]+]]{{$}}
__device__ float4 sqrt_vector(float4 x) {
#pragma clang fp accuracy(1)
  return __builtin_elementwise_sqrt(x);
}

// CHECK-LABEL: @_Z21div_correctly_roundedff(
// CHECK: fdiv{{.*}} float %{{.*}}, %{{[^ ,]+}}{{$}}
__device__ float div_correctly_rounded(float x, float y) {
#pragma clang fp accuracy(0)
  return x / y;
}

// CHECK-LABEL: @_Z10sqrt_accurf(
// CHECK: call{{.*}} float @llvm.sqrt.f32(float %{{.*}}){{$}}
// CHECK: call{{.*}} float @llvm.sqrt.f32(float %{{.*}}), !fpmath ![[ACC1]]{{$}}
__device__ float sqrt_accur(float x) {
  float r;
  {
#pragma clang fp accuracy(0)
    r = __builtin_sqrtf(x);
  }
  {
#pragma clang fp accuracy(1)
    r += __builtin_sqrtf(x);
  }
  return r;
}

__device__ float sqrt(float);

// Calls to sqrt in device code are affected.
// CHECK-LABEL: @_Z9sqrt_callf(
// CRDIV: call{{.*}} float @_Z4sqrtf(float noundef %{{.*}}) #{{[0-9]+}}{{$}}
// NCRDIV: call{{.*}} float @_Z4sqrtf(float noundef %{{.*}}) #{{[0-9]+}}, !fpmath ![[ACC3:[0-9]+]]{{$}}
// CHECK: call{{.*}} float @_Z4sqrtf(float noundef %{{.*}}) #{{[0-9]+}}{{$}}
// CHECK: call{{.*}} float @_Z4sqrtf(float noundef %{{.*}}) #{{[0-9]+}}, !fpmath ![[ACC1]]{{$}}
__device__ float sqrt_call(float x) {
  float r = sqrt(x);
  {
#pragma clang fp accuracy(0)
    r += sqrt(x);
  }
  {
#pragma clang fp accuracy(1)
    r += sqrt(x);
  }
  return r;
}

__host__ float sqrt(float);

// Calls to sqrt in host code are not affected.
// HOST-LABEL: @_Z14sqrt_call_hostf(
// HOST: call{{.*}} float @_Z4sqrtf(float noundef %{{.*}}) #{{[0-9]+}}{{$}}
__host__ float sqrt_call_host(float x) {
#pragma clang fp accuracy(1)
  return sqrt(x);
}

// CHECK-DAG: ![[ACC2_5]] = !{float 2.500000e+00}
// CHECK-DAG: ![[ACC1]] = !{float 1.000000e+00}
// NCRDIV-DAG: ![[ACC3]] = !{float 3.000000e+00}
// HOST: ![[HOST_ACC2_5]] = !{float 2.500000e+00}
