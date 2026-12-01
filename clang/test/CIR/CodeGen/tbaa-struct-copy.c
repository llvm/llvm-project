// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O1 -disable-llvm-passes -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s -check-prefix=CIR
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O1 -disable-llvm-passes -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s -check-prefix=LLVM
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O1 -disable-llvm-passes -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s -check-prefix=LLVM

// Aggregate copies describe the fields they touch, so that the optimizer can
// expand them into scalar accesses.

struct A { short s; int i; };
union U { int i; float f; };
struct B { struct A a; union U u; unsigned bf1 : 3, bf2 : 5; };

// CIR-DAG: #[[CHAR:.*]] = #cir.tbaa_omnipotent_char
// CIR-DAG: #[[SHORT:.*]] = #cir.tbaa_scalar<id = "short">
// CIR-DAG: #[[INT:.*]] = #cir.tbaa_scalar<id = "int">
// CIR-DAG: #[[SHORT_TAG:.*]] = #cir.tbaa_tag<base = #[[SHORT]], access = #[[SHORT]], offset = 0>
// CIR-DAG: #[[INT_TAG:.*]] = #cir.tbaa_tag<base = #[[INT]], access = #[[INT]], offset = 0>
// CIR-DAG: #[[CHAR_TAG:.*]] = #cir.tbaa_tag<base = #[[CHAR]], access = #[[CHAR]], offset = 0>
// CIR-DAG: #[[F0:.*]] = #cir.tbaa_struct_field<offset = 0, size = 2, tag = #[[SHORT_TAG]]>
// CIR-DAG: #[[F1:.*]] = #cir.tbaa_struct_field<offset = 4, size = 4, tag = #[[INT_TAG]]>
// CIR-DAG: #[[F2:.*]] = #cir.tbaa_struct_field<offset = 8, size = 4, tag = #[[CHAR_TAG]]>
// CIR-DAG: #[[F3:.*]] = #cir.tbaa_struct_field<offset = 12, size = 1, tag = #[[CHAR_TAG]]>

void copyA(struct A *x, struct A *y) { *x = *y; }

// CIR-LABEL: cir.func {{.*}}@copyA
// CIR: cir.copy {{.*}} tbaa_struct([#[[F0]], #[[F1]]]) : !cir.ptr<!rec_A>

// LLVM-LABEL: define {{.*}}void @copyA(
// LLVM: call void @llvm.memcpy{{.*}}(ptr {{.*}}, ptr {{.*}}, i64 8, i1 false), !tbaa.struct [[A_STRUCT:![0-9]+]]

// Union members and bitfields are described as omnipotent char.
void copyB(struct B *x, struct B *y) { *x = *y; }

// CIR-LABEL: cir.func {{.*}}@copyB
// CIR: cir.copy {{.*}} tbaa_struct([#[[F0]], #[[F1]], #[[F2]], #[[F3]]]) : !cir.ptr<!rec_B>

// LLVM-LABEL: define {{.*}}void @copyB(
// LLVM: call void @llvm.memcpy{{.*}}(ptr {{.*}}, ptr {{.*}}, i64 16, i1 false), !tbaa.struct [[B_STRUCT:![0-9]+]]

// LLVM-DAG: [[ROOT:![0-9]+]] = !{!"Simple C/C++ TBAA"}
// LLVM-DAG: [[CHAR:![0-9]+]] = !{!"omnipotent char", [[ROOT]], i64 0}
// LLVM-DAG: [[SHORT:![0-9]+]] = !{!"short", [[CHAR]], i64 0}
// LLVM-DAG: [[INT:![0-9]+]] = !{!"int", [[CHAR]], i64 0}
// LLVM-DAG: [[SHORT_TAG:![0-9]+]] = !{[[SHORT]], [[SHORT]], i64 0}
// LLVM-DAG: [[INT_TAG:![0-9]+]] = !{[[INT]], [[INT]], i64 0}
// LLVM-DAG: [[CHAR_TAG:![0-9]+]] = !{[[CHAR]], [[CHAR]], i64 0}
// LLVM-DAG: [[A_STRUCT]] = !{i64 0, i64 2, [[SHORT_TAG]], i64 4, i64 4, [[INT_TAG]]}
// LLVM-DAG: [[B_STRUCT]] = !{i64 0, i64 2, [[SHORT_TAG]], i64 4, i64 4, [[INT_TAG]], i64 8, i64 4, [[CHAR_TAG]], i64 12, i64 1, [[CHAR_TAG]]}
