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
typedef int __attribute__((may_alias)) aliasing_int;
struct C { _Complex float z; int i; };
struct M { aliasing_int a; int b; };
struct F { int n; int data[]; };
typedef struct A __attribute__((may_alias)) AA;

// CIR-DAG: #[[CHAR:.*]] = #cir.tbaa_omnipotent_char
// CIR-DAG: #[[SHORT:.*]] = #cir.tbaa_scalar<id = "short">
// CIR-DAG: #[[INT:.*]] = #cir.tbaa_scalar<id = "int">
// CIR-DAG: #[[FLOAT:.*]] = #cir.tbaa_scalar<id = "float">
// CIR-DAG: #[[FLOAT_TAG:.*]] = #cir.tbaa_tag<base = #[[FLOAT]], access = #[[FLOAT]], offset = 0>
// CIR-DAG: #[[SHORT_TAG:.*]] = #cir.tbaa_tag<base = #[[SHORT]], access = #[[SHORT]], offset = 0>
// CIR-DAG: #[[INT_TAG:.*]] = #cir.tbaa_tag<base = #[[INT]], access = #[[INT]], offset = 0>
// CIR-DAG: #[[CHAR_TAG:.*]] = #cir.tbaa_tag<base = #[[CHAR]], access = #[[CHAR]], offset = 0>
// CIR-DAG: #[[F0:.*]] = #cir.tbaa_struct_field<offset = 0, size = 2, tag = #[[SHORT_TAG]]>
// CIR-DAG: #[[F1:.*]] = #cir.tbaa_struct_field<offset = 4, size = 4, tag = #[[INT_TAG]]>
// CIR-DAG: #[[F2:.*]] = #cir.tbaa_struct_field<offset = 8, size = 4, tag = #[[CHAR_TAG]]>
// CIR-DAG: #[[F3:.*]] = #cir.tbaa_struct_field<offset = 12, size = 1, tag = #[[CHAR_TAG]]>
// CIR-DAG: #[[C0:.*]] = #cir.tbaa_struct_field<offset = 0, size = 4, tag = #[[FLOAT_TAG]]>
// CIR-DAG: #[[C1:.*]] = #cir.tbaa_struct_field<offset = 4, size = 4, tag = #[[FLOAT_TAG]]>
// CIR-DAG: #[[C2:.*]] = #cir.tbaa_struct_field<offset = 8, size = 4, tag = #[[INT_TAG]]>
// CIR-DAG: #[[M0:.*]] = #cir.tbaa_struct_field<offset = 0, size = 4, tag = #[[CHAR_TAG]]>
// CIR-DAG: #[[AA0:.*]] = #cir.tbaa_struct_field<offset = 0, size = 2, tag = #[[CHAR_TAG]]>
// CIR-DAG: #[[AA1:.*]] = #cir.tbaa_struct_field<offset = 4, size = 4, tag = #[[CHAR_TAG]]>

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

// A complex member is described as two fields of its element type.
void copyC(struct C *x, struct C *y) { *x = *y; }

// CIR-LABEL: cir.func {{.*}}@copyC
// CIR: cir.copy {{.*}} tbaa_struct([#[[C0]], #[[C1]], #[[C2]]]) : !cir.ptr<!rec_C>

// LLVM-LABEL: define {{.*}}void @copyC(
// LLVM: call void @llvm.memcpy{{.*}}(ptr {{.*}}, ptr {{.*}}, i64 12, i1 false), !tbaa.struct [[C_STRUCT:![0-9]+]]

// A may_alias member is described as omnipotent char.
void copyM(struct M *x, struct M *y) { *x = *y; }

// CIR-LABEL: cir.func {{.*}}@copyM
// CIR: cir.copy {{.*}} tbaa_struct([#[[M0]], #[[F1]]]) : !cir.ptr<!rec_M>

// LLVM-LABEL: define {{.*}}void @copyM(
// LLVM: call void @llvm.memcpy{{.*}}(ptr {{.*}}, ptr {{.*}}, i64 8, i1 false), !tbaa.struct [[M_STRUCT:![0-9]+]]

// A record with a flexible array member is not described.
void copyF(struct F *x, struct F *y) { *x = *y; }

// CIR-LABEL: cir.func {{.*}}@copyF
// CIR: cir.copy %{{[^ ]+}} align(4) to %{{[^ ]+}} align(4) : !cir.ptr<!rec_F>

// LLVM-LABEL: define {{.*}}void @copyF(
// LLVM: call void @llvm.memcpy{{.*}}(ptr {{.*}}, ptr {{.*}}, i64 4, i1 false){{$}}

// Copying through a may_alias typedef describes every field as omnipotent
// char, even after a copy of the underlying struct.
void copyAA(AA *x, AA *y) { *x = *y; }

// CIR-LABEL: cir.func {{.*}}@copyAA
// CIR: cir.copy {{.*}} tbaa_struct([#[[AA0]], #[[AA1]]]) : !cir.ptr<!rec_A>

// LLVM-LABEL: define {{.*}}void @copyAA(
// LLVM: call void @llvm.memcpy{{.*}}(ptr {{.*}}, ptr {{.*}}, i64 8, i1 false), !tbaa.struct [[AA_STRUCT:![0-9]+]]

// LLVM-DAG: [[ROOT:![0-9]+]] = !{!"Simple C/C++ TBAA"}
// LLVM-DAG: [[CHAR:![0-9]+]] = !{!"omnipotent char", [[ROOT]], i64 0}
// LLVM-DAG: [[SHORT:![0-9]+]] = !{!"short", [[CHAR]], i64 0}
// LLVM-DAG: [[INT:![0-9]+]] = !{!"int", [[CHAR]], i64 0}
// LLVM-DAG: [[FLOAT:![0-9]+]] = !{!"float", [[CHAR]], i64 0}
// LLVM-DAG: [[FLOAT_TAG:![0-9]+]] = !{[[FLOAT]], [[FLOAT]], i64 0}
// LLVM-DAG: [[SHORT_TAG:![0-9]+]] = !{[[SHORT]], [[SHORT]], i64 0}
// LLVM-DAG: [[INT_TAG:![0-9]+]] = !{[[INT]], [[INT]], i64 0}
// LLVM-DAG: [[CHAR_TAG:![0-9]+]] = !{[[CHAR]], [[CHAR]], i64 0}
// LLVM-DAG: [[A_STRUCT]] = !{i64 0, i64 2, [[SHORT_TAG]], i64 4, i64 4, [[INT_TAG]]}
// LLVM-DAG: [[B_STRUCT]] = !{i64 0, i64 2, [[SHORT_TAG]], i64 4, i64 4, [[INT_TAG]], i64 8, i64 4, [[CHAR_TAG]], i64 12, i64 1, [[CHAR_TAG]]}
// LLVM-DAG: [[C_STRUCT]] = !{i64 0, i64 4, [[FLOAT_TAG]], i64 4, i64 4, [[FLOAT_TAG]], i64 8, i64 4, [[INT_TAG]]}
// LLVM-DAG: [[M_STRUCT]] = !{i64 0, i64 4, [[CHAR_TAG]], i64 4, i64 4, [[INT_TAG]]}
// LLVM-DAG: [[AA_STRUCT]] = !{i64 0, i64 2, [[CHAR_TAG]], i64 4, i64 4, [[CHAR_TAG]]}
