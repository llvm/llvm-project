// REQUIRES: x86-registered-target

// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O2 -disable-llvm-passes \
// RUN:   -fopenmp -emit-llvm %s -o - | FileCheck %s

// Both arguments lower to ptr, but the variant expects a copy on the stack.
typedef double v2df __attribute__((vector_size(16)));
typedef struct {
  long a[4];
} Big;

#pragma omp declare simd notinbranch uniform(y) simdlen(2)
double poll(double x, const Big *y);
v2df _ZGVbN2vu_poll(v2df x, Big y) { return x; }
double conflict(double x, const Big *y) { return poll(x, y); }

// The same conflict with the definition after the call. The synthesized
// declaration must not hide byval on the definition.
#pragma omp declare simd notinbranch uniform(y) simdlen(2)
double ppoll(double x, const Big *y);
double late(double x, const Big *y) { return ppoll(x, y); }
v2df _ZGVbN2vu_ppoll(v2df x, Big y) { return x; }

// The scalar function passes y in a dedicated register.
#pragma omp declare simd notinbranch uniform(y) simdlen(2)
__attribute__((swiftcall))
double recv(double x, void *y __attribute__((swift_context)));
double context(double x, void *y) { return recv(x, y); }

// CHECK-NOT: @llvm.compiler.used
// CHECK: define{{.*}} @_ZGVbN2vu_poll(<2 x double>{{.*}}, ptr {{.*}}byval(%struct.Big)
// CHECK: call double @poll(double {{.*}}, ptr noundef {{.*}})
// CHECK: call double @ppoll(double {{.*}}, ptr noundef {{.*}})
// CHECK: define{{.*}} @_ZGVbN2vu_ppoll(<2 x double>{{.*}}, ptr {{.*}}byval(%struct.Big)
// CHECK: call swiftcc double @recv(double {{.*}}, ptr {{.*}}swiftself
// CHECK-NOT: vector-function-abi-variant
