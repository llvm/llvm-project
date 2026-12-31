// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O1 -disable-llvm-passes -fstrict-enums -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s -check-prefix=CIR
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O1 -disable-llvm-passes -fstrict-enums -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s -check-prefix=LLVM
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O1 -disable-llvm-passes -fstrict-enums -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s -check-prefix=LLVM

// No range without -fstrict-enums, or when -fsanitize=enum checks the value.
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O1 -disable-llvm-passes -fclangir -emit-llvm %s -o %t-nostrict-cir.ll
// RUN: FileCheck --input-file=%t-nostrict-cir.ll %s -check-prefix=NONE
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O1 -disable-llvm-passes -emit-llvm %s -o %t-nostrict.ll
// RUN: FileCheck --input-file=%t-nostrict.ll %s -check-prefix=NONE
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O1 -disable-llvm-passes -fstrict-enums -fsanitize=enum -fclangir -emit-llvm %s -o %t-ubsan-cir.ll
// RUN: FileCheck --input-file=%t-ubsan-cir.ll %s -check-prefix=NONE
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O1 -disable-llvm-passes -fstrict-enums -fsanitize=enum -emit-llvm %s -o %t-ubsan.ll
// RUN: FileCheck --input-file=%t-ubsan.ll %s -check-prefix=NONE

// NONE-NOT: !range
// NONE-NOT: !noundef

enum Unfixed { A, B, C };
Unfixed load_unfixed(Unfixed *p) { return *p; }

// CIR-LABEL: cir.func {{.*}} @_Z12load_unfixedP7Unfixed
// CIR:         cir.load noundef align(4) range<i32, 0, 4> %{{.*}} : !cir.ptr<!u32i>, !u32i

// LLVM-LABEL: define {{.*}} @_Z12load_unfixedP7Unfixed
// LLVM:         load i32, ptr %{{.*}}, align 4, !tbaa !{{[0-9]+}}, !range ![[UNFIXED:[0-9]+]], !noundef ![[NOUNDEF:[0-9]+]]

enum Signed { N = -3, P = 2 };
Signed load_signed(Signed *p) { return *p; }

// CIR-LABEL: cir.func {{.*}} @_Z11load_signedP6Signed
// CIR:         cir.load noundef align(4) range<i32, -4, 4> %{{.*}} : !cir.ptr<!s32i>, !s32i

// LLVM-LABEL: define {{.*}} @_Z11load_signedP6Signed
// LLVM:         load i32, ptr %{{.*}}, align 4, !tbaa !{{[0-9]+}}, !range ![[SIGNED:[0-9]+]], !noundef ![[NOUNDEF]]

// Enums with a fixed underlying type may hold any value of that type.
enum Fixed : int { X, Y };
Fixed load_fixed(Fixed *p) { return *p; }

// CIR-LABEL: cir.func {{.*}} @_Z10load_fixedP5Fixed
// CIR:         cir.load align(4) %{{.*}} : !cir.ptr<!s32i>, !s32i tbaa

// LLVM-LABEL: define {{.*}} @_Z10load_fixedP5Fixed
// LLVM:         load i32, ptr %{{.*}}, align 4, !tbaa !{{[0-9]+}}{{$}}

enum class Scoped { U, V };
Scoped load_scoped(Scoped *p) { return *p; }

// CIR-LABEL: cir.func {{.*}} @_Z11load_scopedP6Scoped
// CIR:         cir.load align(4) %{{.*}} : !cir.ptr<!s32i>, !s32i tbaa

// LLVM-LABEL: define {{.*}} @_Z11load_scopedP6Scoped
// LLVM:         load i32, ptr %{{.*}}, align 4, !tbaa !{{[0-9]+}}{{$}}

// LLVM-DAG: ![[UNFIXED]] = !{i32 0, i32 4}
// LLVM-DAG: ![[SIGNED]] = !{i32 -4, i32 4}
// LLVM-DAG: ![[NOUNDEF]] = !{}
