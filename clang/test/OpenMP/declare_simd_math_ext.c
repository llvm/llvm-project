// REQUIRES: x86-registered-target

// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O2 -fopenmp \
// RUN:   -msmall-int-abi-compat=clang-23 -emit-llvm %s -o - \
// RUN:   | FileCheck %s --check-prefixes=EXT,DECL
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O2 -fopenmp \
// RUN:   -msmall-int-abi-compat=both -emit-llvm %s -o - \
// RUN:   | FileCheck %s --check-prefixes=EXT,NODECL
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O2 -fopenmp \
// RUN:   -msmall-int-abi-compat=platform -emit-llvm %s -o - \
// RUN:   | FileCheck %s --check-prefixes=NOEXT,NODECL

// Use builtins with IgnoreSignature to get narrow integer arguments.
// With conservative extension only the caller extends the arguments.
#pragma omp declare simd notinbranch uniform(a, b) simdlen(2)
__attribute__((const)) double recv(double x, signed char a, unsigned short b);

void loop(double *restrict d, const double *restrict x, signed char a,
          unsigned short b, int n) {
#pragma omp simd simdlen(2)
  for (int i = 0; i < n; i++)
    d[i] = recv(x[i], a, b);
}

// EXT: call <2 x double> @_ZGVbN2vuu_recv(<2 x double> {{.*}}, i8 signext %a, i16 zeroext %b)
// NOEXT: call <2 x double> @_ZGVbN2vuu_recv(<2 x double> {{.*}}, i8 %a, i16 %b)

#pragma omp declare simd notinbranch linear(a : 1) uniform(b) simdlen(2)
double poll(double x, signed char a, unsigned short b);

double linear(double x, signed char a, unsigned short b) {
  return poll(x, a, b);
}

// An existing variant has the right type but the wrong extension.
typedef double v2df __attribute__((vector_size(16)));
#pragma omp declare simd notinbranch uniform(y) simdlen(2)
double umask(double x, signed char y);
v2df _ZGVbN2vu_umask(v2df x, unsigned char y) { return x; }
double conflict(double x, signed char y) { return umask(x, y); }

// DECL-LABEL: define{{.*}} double @conflict(
// DECL: call double @umask(
// DECL: declare <2 x double> @_ZGVbN2vuu_recv(<2 x double>, i8 signext, i16 zeroext) #[[RECV:[0-9]+]]
// NODECL: declare <2 x double> @_ZGVbN2vuu_recv(<2 x double>, i8, i16) #[[RECV:[0-9]+]]
// DECL: declare <2 x double> @_ZGVbN2vlu_poll(<2 x double>, i8 signext, i16 zeroext)
// NODECL: declare <2 x double> @_ZGVbN2vlu_poll(<2 x double>, i8, i16)
// EXT: attributes #[[RECV]] = { {{.*}}nounwind willreturn memory(none) }
// DECL-NOT: "vector-function-abi-variant"="_ZGVbN2vu_umask"
