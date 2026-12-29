// The AddressSanitizer pass declares many functions of its runtime library,
// and a module uses only some of them. Make sure that the ThinLTO pre-link
// pipeline removes the declarations that the module does not use. At O1 and
// higher levels, the default pipeline and the full LTO pre-link pipeline also
// remove them. In a bitcode file, each of these declarations is an undefined
// symbol.

// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -O2 -fsanitize=address \
// RUN:   -emit-llvm -o - %s \
// RUN:   | FileCheck %s --implicit-check-not='declare {{.*}}@__asan' --implicit-check-not='declare {{.*}}@__sanitizer'
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -O2 -fsanitize=address \
// RUN:   -flto=full -emit-llvm -o - %s \
// RUN:   | FileCheck %s --implicit-check-not='declare {{.*}}@__asan' --implicit-check-not='declare {{.*}}@__sanitizer'
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -O2 -fsanitize=address \
// RUN:   -flto=thin -emit-llvm -o - %s \
// RUN:   | FileCheck %s --implicit-check-not='declare {{.*}}@__asan' --implicit-check-not='declare {{.*}}@__sanitizer'
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -O2 -fsanitize=address \
// RUN:   -flto=thin -funified-lto -emit-llvm -o - %s \
// RUN:   | FileCheck %s --implicit-check-not='declare {{.*}}@__asan' --implicit-check-not='declare {{.*}}@__sanitizer'

// The checks are in the sequence of the output. Thus, FileCheck applies
// --implicit-check-not before the first match, between the matches, and after
// the last match.
// CHECK: declare void @__asan_report_load4(i64)
// CHECK: declare void @__asan_init()
// CHECK: declare void @__asan_version_mismatch_check_v{{[0-9]+}}()

int f(int *p) { return *p; }
