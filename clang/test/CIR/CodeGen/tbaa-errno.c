// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O1 -disable-llvm-passes -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s -check-prefix=CIR
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O1 -disable-llvm-passes -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s -check-prefix=LLVM
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O1 -disable-llvm-passes -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s -check-prefix=LLVM
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O0 -fclangir -emit-llvm %s -o %t-O0.ll
// RUN: FileCheck --input-file=%t-O0.ll %s -check-prefix=NO-TBAA

// Library calls that only write errno are assumed to access an int member of
// a __libc_errno struct, so they alias plain int accesses but not int members
// of other structs.

int f(int *p) { return *p; }

// CIR-DAG: #[[INT:.*]] = #cir.tbaa_scalar<id = "int">
// CIR-DAG: #[[ERRNO:.*]] = #cir.tbaa_struct<"__libc_errno", [<#[[INT]], 0>]>
// CIR-DAG: #[[ERRNO_TAG:.*]] = #cir.tbaa_tag<base = #[[ERRNO]], access = #[[INT]], offset = 0>
// CIR: module {{.*}}cir.errno_tbaa = #[[ERRNO_TAG]]

// LLVM-DAG: !llvm.errno.tbaa = !{[[ERRNO_TAG:![0-9]+]]}
// LLVM-DAG: [[INT:![0-9]+]] = !{!"int", [[CHAR:![0-9]+]], i64 0}
// LLVM-DAG: [[ERRNO:![0-9]+]] = !{!"__libc_errno", [[INT]], i64 0}
// LLVM-DAG: [[ERRNO_TAG]] = !{[[ERRNO]], [[INT]], i64 0}

// NO-TBAA-NOT: llvm.errno.tbaa
