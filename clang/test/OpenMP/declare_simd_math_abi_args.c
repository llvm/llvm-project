// REQUIRES: x86-registered-target, aarch64-registered-target

// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O2 -disable-llvm-passes \
// RUN:   -fopenmp -fwchar-type=short -emit-llvm %s -o - \
// RUN:   | FileCheck %s --check-prefixes=CHECK,X86
// RUN: %clang_cc1 -triple aarch64-unknown-linux-gnu -target-feature +neon \
// RUN:   -O2 -disable-llvm-passes -fopenmp -fwchar-type=short -emit-llvm %s -o - \
// RUN:   | FileCheck %s --check-prefixes=CHECK,NEON

// The second argument would be <2 x i16>.
typedef __WCHAR_TYPE__ wchar_t;
#pragma omp declare simd notinbranch simdlen(2)
wchar_t *wcschr(const wchar_t *, wchar_t);
wchar_t *small(const wchar_t *s, wchar_t x) { return wcschr(s, x); }

// Use builtins with IgnoreSignature to exercise aggregate arguments and
// returns. A large struct is passed byval on x86-64 and as a plain pointer
// on AArch64.
typedef struct {
  long x[4];
} Big;
typedef struct {
  double x, y;
} Pair;

#pragma omp declare simd notinbranch simdlen(2)
int poll(Big);
int indirect(Big x) { return poll(x); }

#pragma omp declare simd notinbranch simdlen(2)
Pair recv(double);
Pair pair(double x) { return recv(x); }

// A <64 x i1> vector is 64 bits wide, but the elements have padding in
// an array of _Bool.
#pragma omp declare simd notinbranch simdlen(64)
_Bool umask(_Bool);
_Bool bits(_Bool x) { return umask(x); }

#ifdef __x86_64__
// A scalar can also be passed indirectly.
#pragma omp declare simd notinbranch simdlen(2)
int ppoll(_BitInt(256));
int byval(_BitInt(256) x) { return ppoll(x); }
#endif

// CHECK-NOT: @llvm.compiler.used
// CHECK: declare ptr @wcschr(ptr{{.*}}, i16{{.*}})
// X86: declare i32 @poll(ptr{{.*}} byval(
// NEON: declare i32 @poll(ptr{{.*}})
// X86: declare { double, double } @recv(double
// NEON: declare %struct.Pair @recv(double
// CHECK: declare{{.*}} i1 @umask(i1
// X86: declare i32 @ppoll(ptr{{.*}} byval(i256)
// CHECK-NOT: vector-function-abi-variant
