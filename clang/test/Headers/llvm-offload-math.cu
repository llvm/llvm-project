// RUN: %clang_cc1 -x cuda -std=c++17 -triple x86_64-unknown-linux-gnu \
// RUN:   -internal-isystem %S/Inputs/llvm-offload-math \
// RUN:   -internal-isystem %S/../../lib/Headers/llvm_offload_wrappers/gpu \
// RUN:   -include __clang_gpu_runtime_wrapper.h -emit-llvm -o - %s \
// RUN:   | FileCheck %s --check-prefix=HOST
// RUN: %clang_cc1 -x cuda -std=c++17 -triple x86_64-unknown-linux-gnu \
// RUN:   -internal-isystem %S/Inputs/llvm-offload-math \
// RUN:   -internal-isystem %S/../../lib/Headers/llvm_offload_wrappers/gpu \
// RUN:   -include __clang_gpu_runtime_wrapper.h -DEXPLICIT_CMATH -emit-llvm -o - %s \
// RUN:   | FileCheck %s --check-prefix=HOST
// RUN: %clang_cc1 -x cuda -std=c++17 -triple nvptx64-nvidia-cuda -aux-triple x86_64-unknown-linux-gnu -fcuda-is-device \
// RUN:   -internal-isystem %S/Inputs/llvm-offload-math \
// RUN:   -internal-isystem %S/../../lib/Headers/llvm_offload_wrappers/gpu \
// RUN:   -include __clang_gpu_runtime_wrapper.h -emit-llvm -o - %s \
// RUN:   | FileCheck %s --check-prefix=DEVICE
// RUN: %clang_cc1 -x cuda -std=c++17 -triple nvptx64-nvidia-cuda -aux-triple x86_64-unknown-linux-gnu -fcuda-is-device \
// RUN:   -internal-isystem %S/Inputs/llvm-offload-math \
// RUN:   -internal-isystem %S/../../lib/Headers/llvm_offload_wrappers/gpu \
// RUN:   -include __clang_gpu_runtime_wrapper.h -DEXPLICIT_CMATH -emit-llvm -o - %s \
// RUN:   | FileCheck %s --check-prefix=DEVICE
// RUN: %clang_cc1 -x hip -std=c++17 -triple x86_64-unknown-linux-gnu \
// RUN:   -internal-isystem %S/Inputs/llvm-offload-math \
// RUN:   -internal-isystem %S/../../lib/Headers/llvm_offload_wrappers/gpu \
// RUN:   -include __clang_gpu_runtime_wrapper.h -emit-llvm -o - %s \
// RUN:   | FileCheck %s --check-prefix=HOST
// RUN: %clang_cc1 -x hip -std=c++17 -triple x86_64-unknown-linux-gnu \
// RUN:   -internal-isystem %S/Inputs/llvm-offload-math \
// RUN:   -internal-isystem %S/../../lib/Headers/llvm_offload_wrappers/gpu \
// RUN:   -include __clang_gpu_runtime_wrapper.h -DEXPLICIT_CMATH -emit-llvm -o - %s \
// RUN:   | FileCheck %s --check-prefix=HOST
// RUN: %clang_cc1 -x hip -std=c++17 -triple nvptx64-nvidia-cuda -aux-triple x86_64-unknown-linux-gnu -fcuda-is-device \
// RUN:   -internal-isystem %S/Inputs/llvm-offload-math \
// RUN:   -internal-isystem %S/../../lib/Headers/llvm_offload_wrappers/gpu \
// RUN:   -include __clang_gpu_runtime_wrapper.h -emit-llvm -o - %s \
// RUN:   | FileCheck %s --check-prefix=DEVICE
// RUN: %clang_cc1 -x hip -std=c++17 -triple nvptx64-nvidia-cuda -aux-triple x86_64-unknown-linux-gnu -fcuda-is-device \
// RUN:   -internal-isystem %S/Inputs/llvm-offload-math \
// RUN:   -internal-isystem %S/../../lib/Headers/llvm_offload_wrappers/gpu \
// RUN:   -include __clang_gpu_runtime_wrapper.h -DEXPLICIT_CMATH -emit-llvm -o - %s \
// RUN:   | FileCheck %s --check-prefix=DEVICE
// RUN: %clang_cc1 -x cuda -std=c++17 -triple amdgcn-amd-amdhsa -target-cpu gfx90a -aux-triple x86_64-unknown-linux-gnu -fcuda-is-device \
// RUN:   -internal-isystem %S/Inputs/llvm-offload-math \
// RUN:   -internal-isystem %S/../../lib/Headers/llvm_offload_wrappers/gpu \
// RUN:   -include __clang_gpu_runtime_wrapper.h -emit-llvm -o - %s \
// RUN:   | FileCheck %s --check-prefix=DEVICE
// RUN: %clang_cc1 -x cuda -std=c++17 -triple amdgcn-amd-amdhsa -target-cpu gfx90a -aux-triple x86_64-unknown-linux-gnu -fcuda-is-device \
// RUN:   -internal-isystem %S/Inputs/llvm-offload-math \
// RUN:   -internal-isystem %S/../../lib/Headers/llvm_offload_wrappers/gpu \
// RUN:   -include __clang_gpu_runtime_wrapper.h -DEXPLICIT_CMATH -emit-llvm -o - %s \
// RUN:   | FileCheck %s --check-prefix=DEVICE
// RUN: %clang_cc1 -x hip -std=c++17 -triple amdgcn-amd-amdhsa -target-cpu gfx90a -aux-triple x86_64-unknown-linux-gnu -fcuda-is-device \
// RUN:   -internal-isystem %S/Inputs/llvm-offload-math \
// RUN:   -internal-isystem %S/../../lib/Headers/llvm_offload_wrappers/gpu \
// RUN:   -include __clang_gpu_runtime_wrapper.h -emit-llvm -o - %s \
// RUN:   | FileCheck %s --check-prefix=DEVICE
// RUN: %clang_cc1 -x hip -std=c++17 -triple amdgcn-amd-amdhsa -target-cpu gfx90a -aux-triple x86_64-unknown-linux-gnu -fcuda-is-device \
// RUN:   -internal-isystem %S/Inputs/llvm-offload-math \
// RUN:   -internal-isystem %S/../../lib/Headers/llvm_offload_wrappers/gpu \
// RUN:   -include __clang_gpu_runtime_wrapper.h -DEXPLICIT_CMATH -emit-llvm -o - %s \
// RUN:   | FileCheck %s --check-prefix=DEVICE

#ifdef EXPLICIT_CMATH
#include <cmath>
#include <cmath>
#endif

// Reproduce a host comparison in a source that never included <cmath>.
// HOST-LABEL: define{{.*}} @compare
// HOST: call{{.*}} double @llvm.fabs.f64(
// HOST: fcmp{{.*}} ogt double
extern "C" bool compare(const double *a, const double *b, int i) {
  return fabs(a[i] - b[i]) > 1e-6;
}

// Cover unary, binary, ternary, pointer-output, exponent, and integer-result
// overloads, using both global and std:: names.
// HOST-LABEL: define{{.*}} @host_float
// HOST: call{{.*}} double @llvm.fabs.f64(
// HOST: call{{.*}} float @_ZSt4fabsf(
// HOST: call{{.*}} double @llvm.sqrt.f64(
// HOST: call{{.*}} float @_ZSt4sqrtf(
// HOST: call{{.*}} double @llvm.sin.f64(
// HOST: call{{.*}} float @_ZSt3sinf(
// HOST: call{{.*}} double @llvm.pow.f64(
// HOST: call{{.*}} float @_ZSt3powff(
// HOST: call{{.*}} double @llvm.fma.f64(
// HOST: call{{.*}} float @_ZSt3fmafff(
// HOST: call{{.*}} double @frexp(
// HOST: call{{.*}} float @_ZSt5frexpfPi(
// HOST: call{{.*}} double @ldexp(
// HOST: call{{.*}} float @_ZSt5ldexpfi(
// HOST: call{{.*}} i32 @ilogb(
// HOST: call{{.*}} i32 @_ZSt5ilogbf(
// HOST: call{{.*}} i64 @llvm.llround.i64.f64(
// HOST: call{{.*}} i64 @_ZSt7llroundf(
extern "C" float host_float(float x) {
  int exponent;
  float result = fabs(x) + std::fabs(x);
  result += sqrt(x) + std::sqrt(x);
  result += sin(x) + std::sin(x);
  result += pow(x, x) + std::pow(x, x);
  result += fma(x, x, x) + std::fma(x, x, x);
  result += frexp(x, &exponent) + std::frexp(x, &exponent);
  result += ldexp(x, 2) + std::ldexp(x, 2);
  result += ilogb(x) + std::ilogb(x);
  result += llround(x) + std::llround(x);
  return result;
}

// HOST-LABEL: define{{.*}} @host_double
// HOST: call{{.*}} double @llvm.fabs.f64(
// HOST: call{{.*}} double @llvm.fabs.f64(
// HOST: call{{.*}} double @llvm.sqrt.f64(
// HOST: call{{.*}} double @llvm.sqrt.f64(
// HOST: call{{.*}} double @llvm.sin.f64(
// HOST: call{{.*}} double @llvm.sin.f64(
// HOST: call{{.*}} double @llvm.pow.f64(
// HOST: call{{.*}} double @llvm.pow.f64(
// HOST: call{{.*}} double @llvm.fma.f64(
// HOST: call{{.*}} double @llvm.fma.f64(
// HOST: call{{.*}} double @frexp(
// HOST: call{{.*}} double @frexp(
// HOST: call{{.*}} double @ldexp(
// HOST: call{{.*}} double @ldexp(
// HOST: call{{.*}} i32 @ilogb(
// HOST: call{{.*}} i32 @ilogb(
// HOST: call{{.*}} i64 @llvm.llround.i64.f64(
// HOST: call{{.*}} i64 @llvm.llround.i64.f64(
extern "C" double host_double(double x) {
  int exponent;
  double result = fabs(x) + std::fabs(x);
  result += sqrt(x) + std::sqrt(x);
  result += sin(x) + std::sin(x);
  result += pow(x, x) + std::pow(x, x);
  result += fma(x, x, x) + std::fma(x, x, x);
  result += frexp(x, &exponent) + std::frexp(x, &exponent);
  result += ldexp(x, 2) + std::ldexp(x, 2);
  result += ilogb(x) + std::ilogb(x);
  result += llround(x) + std::llround(x);
  return result;
}

// DEVICE-LABEL: define{{.*}} @device_float
// DEVICE: call{{.*}} float @_Z4fabsf(
// DEVICE: call{{.*}} float @_Z4fabsf(
// DEVICE: call{{.*}} float @_Z4sqrtf(
// DEVICE: call{{.*}} float @_Z4sqrtf(
// DEVICE: call{{.*}} float @_Z3sinf(
// DEVICE: call{{.*}} float @_Z3sinf(
// DEVICE: call{{.*}} float @_Z3powff(
// DEVICE: call{{.*}} float @_Z3powff(
// DEVICE: call{{.*}} float @_Z3fmafff(
// DEVICE: call{{.*}} float @_Z3fmafff(
// DEVICE: call{{.*}} float @_Z5frexpfPi(
// DEVICE: call{{.*}} float @_Z5frexpfPi(
// DEVICE: call{{.*}} float @_Z5ldexpfi(
// DEVICE: call{{.*}} float @_Z5ldexpfi(
// DEVICE: call{{.*}} i32 @_Z5ilogbf(
// DEVICE: call{{.*}} i32 @_Z5ilogbf(
// DEVICE: call{{.*}} float @_Z5roundf(
// DEVICE: fptosi float {{.*}} to i64
// DEVICE: call{{.*}} float @_Z5roundf(
// DEVICE: fptosi float {{.*}} to i64
extern "C" __device__ float device_float(float x) {
  int exponent;
  static_assert(__is_same(decltype(fabs(x)), float),
                "fabs float overload");
  static_assert(__is_same(decltype(std::fabs(x)), float),
                "std::fabs float overload");
  static_assert(__is_same(decltype(sqrt(x)), float),
                "sqrt float overload");
  static_assert(__is_same(decltype(std::sqrt(x)), float),
                "std::sqrt float overload");
  static_assert(__is_same(decltype(sin(x)), float),
                "sin float overload");
  static_assert(__is_same(decltype(std::sin(x)), float),
                "std::sin float overload");
  static_assert(__is_same(decltype(pow(x, x)), float),
                "pow float overload");
  static_assert(__is_same(decltype(std::pow(x, x)), float),
                "std::pow float overload");
  static_assert(__is_same(decltype(fma(x, x, x)), float),
                "fma float overload");
  static_assert(__is_same(decltype(std::fma(x, x, x)), float),
                "std::fma float overload");
  static_assert(__is_same(decltype(frexp(x, &exponent)), float),
                "frexp float overload");
  static_assert(__is_same(decltype(std::frexp(x, &exponent)), float),
                "std::frexp float overload");
  static_assert(__is_same(decltype(ldexp(x, 2)), float),
                "ldexp float overload");
  static_assert(__is_same(decltype(std::ldexp(x, 2)), float),
                "std::ldexp float overload");
  static_assert(__is_same(decltype(ilogb(x)), int),
                "ilogb float overload");
  static_assert(__is_same(decltype(std::ilogb(x)), int),
                "std::ilogb float overload");
  static_assert(__is_same(decltype(llround(x)), long long),
                "llround float overload");
  static_assert(__is_same(decltype(std::llround(x)), long long),
                "std::llround float overload");
  float result = fabs(x) + std::fabs(x);
  result += sqrt(x) + std::sqrt(x);
  result += sin(x) + std::sin(x);
  result += pow(x, x) + std::pow(x, x);
  result += fma(x, x, x) + std::fma(x, x, x);
  result += frexp(x, &exponent) + std::frexp(x, &exponent);
  result += ldexp(x, 2) + std::ldexp(x, 2);
  result += ilogb(x) + std::ilogb(x);
  result += llround(x) + std::llround(x);
  return result;
}

// DEVICE-LABEL: define{{.*}} @device_double
// DEVICE: call{{.*}} double @_Z4fabsd(
// DEVICE: call{{.*}} double @_Z4fabsd(
// DEVICE: call{{.*}} double @_Z4sqrtd(
// DEVICE: call{{.*}} double @_Z4sqrtd(
// DEVICE: call{{.*}} double @_Z3sind(
// DEVICE: call{{.*}} double @_Z3sind(
// DEVICE: call{{.*}} double @_Z3powdd(
// DEVICE: call{{.*}} double @_Z3powdd(
// DEVICE: call{{.*}} double @_Z3fmaddd(
// DEVICE: call{{.*}} double @_Z3fmaddd(
// DEVICE: call{{.*}} double @_Z5frexpdPi(
// DEVICE: call{{.*}} double @_Z5frexpdPi(
// DEVICE: call{{.*}} double @_Z5ldexpdi(
// DEVICE: call{{.*}} double @_Z5ldexpdi(
// DEVICE: call{{.*}} i32 @_Z5ilogbd(
// DEVICE: call{{.*}} i32 @_Z5ilogbd(
// DEVICE: call{{.*}} double @_Z5roundd(
// DEVICE: fptosi double {{.*}} to i64
// DEVICE: call{{.*}} double @_Z5roundd(
// DEVICE: fptosi double {{.*}} to i64
extern "C" __device__ double device_double(double x) {
  int exponent;
  static_assert(__is_same(decltype(fabs(x)), double),
                "fabs double overload");
  static_assert(__is_same(decltype(std::fabs(x)), double),
                "std::fabs double overload");
  static_assert(__is_same(decltype(sqrt(x)), double),
                "sqrt double overload");
  static_assert(__is_same(decltype(std::sqrt(x)), double),
                "std::sqrt double overload");
  static_assert(__is_same(decltype(sin(x)), double),
                "sin double overload");
  static_assert(__is_same(decltype(std::sin(x)), double),
                "std::sin double overload");
  static_assert(__is_same(decltype(pow(x, x)), double),
                "pow double overload");
  static_assert(__is_same(decltype(std::pow(x, x)), double),
                "std::pow double overload");
  static_assert(__is_same(decltype(fma(x, x, x)), double),
                "fma double overload");
  static_assert(__is_same(decltype(std::fma(x, x, x)), double),
                "std::fma double overload");
  static_assert(__is_same(decltype(frexp(x, &exponent)), double),
                "frexp double overload");
  static_assert(__is_same(decltype(std::frexp(x, &exponent)), double),
                "std::frexp double overload");
  static_assert(__is_same(decltype(ldexp(x, 2)), double),
                "ldexp double overload");
  static_assert(__is_same(decltype(std::ldexp(x, 2)), double),
                "std::ldexp double overload");
  static_assert(__is_same(decltype(ilogb(x)), int),
                "ilogb double overload");
  static_assert(__is_same(decltype(std::ilogb(x)), int),
                "std::ilogb double overload");
  static_assert(__is_same(decltype(llround(x)), long long),
                "llround double overload");
  static_assert(__is_same(decltype(std::llround(x)), long long),
                "std::llround double overload");
  double result = fabs(x) + std::fabs(x);
  result += sqrt(x) + std::sqrt(x);
  result += sin(x) + std::sin(x);
  result += pow(x, x) + std::pow(x, x);
  result += fma(x, x, x) + std::fma(x, x, x);
  result += frexp(x, &exponent) + std::frexp(x, &exponent);
  result += ldexp(x, 2) + std::ldexp(x, 2);
  result += ilogb(x) + std::ilogb(x);
  result += llround(x) + std::llround(x);
  return result;
}

// HOST-LABEL: define{{.*}} @both_float
// HOST: call{{.*}} double @llvm.fabs.f64(
// HOST: call{{.*}} float @_ZSt4fabsf(
// HOST: call{{.*}} double @llvm.sqrt.f64(
// HOST: call{{.*}} float @_ZSt4sqrtf(
// HOST: call{{.*}} double @llvm.sin.f64(
// HOST: call{{.*}} float @_ZSt3sinf(
// HOST: call{{.*}} double @llvm.pow.f64(
// HOST: call{{.*}} float @_ZSt3powff(
// HOST: call{{.*}} double @llvm.fma.f64(
// HOST: call{{.*}} float @_ZSt3fmafff(
// HOST: call{{.*}} double @frexp(
// HOST: call{{.*}} float @_ZSt5frexpfPi(
// HOST: call{{.*}} double @ldexp(
// HOST: call{{.*}} float @_ZSt5ldexpfi(
// HOST: call{{.*}} i32 @ilogb(
// HOST: call{{.*}} i32 @_ZSt5ilogbf(
// HOST: call{{.*}} i64 @llvm.llround.i64.f64(
// HOST: call{{.*}} i64 @_ZSt7llroundf(
// DEVICE-LABEL: define{{.*}} @both_float
// DEVICE: call{{.*}} float @_Z4fabsf(
// DEVICE: call{{.*}} float @_Z4fabsf(
// DEVICE: call{{.*}} float @_Z4sqrtf(
// DEVICE: call{{.*}} float @_Z4sqrtf(
// DEVICE: call{{.*}} float @_Z3sinf(
// DEVICE: call{{.*}} float @_Z3sinf(
// DEVICE: call{{.*}} float @_Z3powff(
// DEVICE: call{{.*}} float @_Z3powff(
// DEVICE: call{{.*}} float @_Z3fmafff(
// DEVICE: call{{.*}} float @_Z3fmafff(
// DEVICE: call{{.*}} float @_Z5frexpfPi(
// DEVICE: call{{.*}} float @_Z5frexpfPi(
// DEVICE: call{{.*}} float @_Z5ldexpfi(
// DEVICE: call{{.*}} float @_Z5ldexpfi(
// DEVICE: call{{.*}} i32 @_Z5ilogbf(
// DEVICE: call{{.*}} i32 @_Z5ilogbf(
// DEVICE: call{{.*}} float @_Z5roundf(
// DEVICE: fptosi float {{.*}} to i64
// DEVICE: call{{.*}} float @_Z5roundf(
// DEVICE: fptosi float {{.*}} to i64
extern "C" __host__ __device__ float both_float(float x) {
  int exponent;
  float result = fabs(x) + std::fabs(x);
  result += sqrt(x) + std::sqrt(x);
  result += sin(x) + std::sin(x);
  result += pow(x, x) + std::pow(x, x);
  result += fma(x, x, x) + std::fma(x, x, x);
  result += frexp(x, &exponent) + std::frexp(x, &exponent);
  result += ldexp(x, 2) + std::ldexp(x, 2);
  result += ilogb(x) + std::ilogb(x);
  result += llround(x) + std::llround(x);
  return result;
}

// HOST-LABEL: define{{.*}} @both_double
// HOST: call{{.*}} double @llvm.fabs.f64(
// HOST: call{{.*}} double @llvm.fabs.f64(
// HOST: call{{.*}} double @llvm.sqrt.f64(
// HOST: call{{.*}} double @llvm.sqrt.f64(
// HOST: call{{.*}} double @llvm.sin.f64(
// HOST: call{{.*}} double @llvm.sin.f64(
// HOST: call{{.*}} double @llvm.pow.f64(
// HOST: call{{.*}} double @llvm.pow.f64(
// HOST: call{{.*}} double @llvm.fma.f64(
// HOST: call{{.*}} double @llvm.fma.f64(
// HOST: call{{.*}} double @frexp(
// HOST: call{{.*}} double @frexp(
// HOST: call{{.*}} double @ldexp(
// HOST: call{{.*}} double @ldexp(
// HOST: call{{.*}} i32 @ilogb(
// HOST: call{{.*}} i32 @ilogb(
// HOST: call{{.*}} i64 @llvm.llround.i64.f64(
// HOST: call{{.*}} i64 @llvm.llround.i64.f64(
// DEVICE-LABEL: define{{.*}} @both_double
// DEVICE: call{{.*}} double @_Z4fabsd(
// DEVICE: call{{.*}} double @_Z4fabsd(
// DEVICE: call{{.*}} double @_Z4sqrtd(
// DEVICE: call{{.*}} double @_Z4sqrtd(
// DEVICE: call{{.*}} double @_Z3sind(
// DEVICE: call{{.*}} double @_Z3sind(
// DEVICE: call{{.*}} double @_Z3powdd(
// DEVICE: call{{.*}} double @_Z3powdd(
// DEVICE: call{{.*}} double @_Z3fmaddd(
// DEVICE: call{{.*}} double @_Z3fmaddd(
// DEVICE: call{{.*}} double @_Z5frexpdPi(
// DEVICE: call{{.*}} double @_Z5frexpdPi(
// DEVICE: call{{.*}} double @_Z5ldexpdi(
// DEVICE: call{{.*}} double @_Z5ldexpdi(
// DEVICE: call{{.*}} i32 @_Z5ilogbd(
// DEVICE: call{{.*}} i32 @_Z5ilogbd(
// DEVICE: call{{.*}} double @_Z5roundd(
// DEVICE: fptosi double {{.*}} to i64
// DEVICE: call{{.*}} double @_Z5roundd(
// DEVICE: fptosi double {{.*}} to i64
extern "C" __host__ __device__ double both_double(double x) {
  int exponent;
  double result = fabs(x) + std::fabs(x);
  result += sqrt(x) + std::sqrt(x);
  result += sin(x) + std::sin(x);
  result += pow(x, x) + std::pow(x, x);
  result += fma(x, x, x) + std::fma(x, x, x);
  result += frexp(x, &exponent) + std::frexp(x, &exponent);
  result += ldexp(x, 2) + std::ldexp(x, 2);
  result += ilogb(x) + std::ilogb(x);
  result += llround(x) + std::llround(x);
  return result;
}

// Force emission of the host/device functions in both compilation passes.
extern "C" float use_host(float x) { return both_float(x) + both_double(x); }
extern "C" __device__ float use_device(float x) {
  return both_float(x) + both_double(x);
}
