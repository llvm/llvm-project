// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O1 -disable-llvm-passes -fstrict-enums -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s -check-prefix=CIR
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O1 -disable-llvm-passes -fstrict-enums -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s -check-prefix=LLVM
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O1 -disable-llvm-passes -fstrict-enums -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s -check-prefix=LLVM

// -fstrict-enums only applies to C++ enums.
enum E { A, B, C };
enum E load_enum(enum E *p) { return *p; }

// CIR-LABEL: cir.func {{.*}} @load_enum
// CIR:         cir.load align(4) %{{.*}} : !cir.ptr<!u32i>, !u32i tbaa

// LLVM-LABEL: define {{.*}} @load_enum
// LLVM:         load i32, ptr %{{.*}}, align 4, !tbaa !{{[0-9]+}}{{$}}

_Bool load_bool(_Bool *p) { return *p; }

// CIR-LABEL: cir.func {{.*}} @load_bool
// CIR:         cir.load noundef align(1) range<i8, 0, 2> %{{.*}} : !cir.ptr<!cir.bool>, !cir.bool

// LLVM-LABEL: define {{.*}} @load_bool
// LLVM:         load i8, ptr %{{.*}}, align 1, !tbaa !{{[0-9]+}}, !range ![[BOOL:[0-9]+]], !noundef ![[NOUNDEF:[0-9]+]]

// LLVM-DAG: ![[BOOL]] = !{i8 0, i8 2}
// LLVM-DAG: ![[NOUNDEF]] = !{}
