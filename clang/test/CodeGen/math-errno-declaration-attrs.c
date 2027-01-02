// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm -o - %s | FileCheck --check-prefix=NOERRNO %s
// RUN: %if cir-enabled %{ %clang_cc1 -fclangir -triple x86_64-unknown-linux-gnu -emit-llvm -o - %s | FileCheck --check-prefix=NOERRNO %s %}
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fmath-errno -emit-llvm -o - %s | FileCheck --check-prefix=ERRNO %s
// RUN: %clang_cc1 -triple x86_64-apple-macosx -emit-llvm -o - %s | FileCheck --check-prefix=DARWIN %s

// With -fno-math-errno, calls to libm functions are memory(none) but the
// declarations are not, since they may be linked with code that reads errno.

double tgamma(double);
double fma(double, double, double);

// NOERRNO-LABEL: define {{.*}} @f(
// NOERRNO: call double @tgamma(double noundef %{{.*}}) [[CALL:#[0-9]+]]
// NOERRNO: declare double @tgamma(double noundef) [[DECL:#[0-9]+]]
// NOERRNO: declare double @fma(double noundef, double noundef, double noundef) [[FMA_DECL:#[0-9]+]]
// NOERRNO-DAG: attributes [[CALL]] = { nounwind willreturn memory(none) }
// NOERRNO-DAG: attributes [[DECL]] = { nounwind "{{.*}} }
// NOERRNO-DAG: attributes [[FMA_DECL]] = { nounwind willreturn memory(none) "{{.*}} }

// ERRNO-LABEL: define {{.*}} @f(
// ERRNO: call double @tgamma(double noundef %{{.*}}) [[CALL:#[0-9]+]]
// ERRNO: declare double @tgamma(double noundef) [[DECL:#[0-9]+]]
// ERRNO: declare double @fma(double noundef, double noundef, double noundef) [[FMA_DECL:#[0-9]+]]
// ERRNO-DAG: attributes [[CALL]] = { nounwind }
// ERRNO-DAG: attributes [[DECL]] = { nounwind "{{.*}} }
// ERRNO-DAG: attributes [[FMA_DECL]] = { nounwind willreturn memory(none) "{{.*}} }

// DARWIN-LABEL: define {{.*}} @f(
// DARWIN: call double @tgamma(double noundef %{{.*}}) [[CALL:#[0-9]+]]
// DARWIN: declare double @tgamma(double noundef) [[DECL:#[0-9]+]]
// DARWIN: declare double @fma(double noundef, double noundef, double noundef) [[DECL]]
// DARWIN-DAG: attributes [[CALL]] = { nounwind willreturn memory(none) }
// DARWIN-DAG: attributes [[DECL]] = { nounwind willreturn memory(none) "{{.*}} }
double f(double x) { return tgamma(x); }

// fma never sets errno on GNU targets, so its declaration is always
// memory(none).
double (*fma_ptr)(double, double, double) = fma;
