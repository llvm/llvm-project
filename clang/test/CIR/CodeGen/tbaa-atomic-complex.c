// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O1 -disable-llvm-passes -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s -check-prefix=CIR
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O1 -disable-llvm-passes -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s -check-prefixes=LLVM,CIR-LLVM
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O1 -disable-llvm-passes -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s -check-prefixes=LLVM,OGCG

struct S { int a; _Atomic int b; };
union V { _Complex double z; long l; };

// CIR-DAG: #[[CHAR:.*]] = #cir.tbaa_omnipotent_char
// CIR-DAG: #[[INT:.*]] = #cir.tbaa_scalar<id = "int">
// CIR-DAG: #[[FLOAT:.*]] = #cir.tbaa_scalar<id = "float">
// CIR-DAG: #[[S:.*]] = #cir.tbaa_struct<"S", [<#[[INT]], 0>, <#[[CHAR]], 4>]>
// CIR-DAG: #[[CHAR_TAG:.*]] = #cir.tbaa_tag<base = #[[CHAR]], access = #[[CHAR]], offset = 0>
// CIR-DAG: #[[FLOAT_TAG:.*]] = #cir.tbaa_tag<base = #[[FLOAT]], access = #[[FLOAT]], offset = 0>
// CIR-DAG: #[[S_B_TAG:.*]] = #cir.tbaa_tag<base = #[[S]], access = #[[CHAR]], offset = 4>

// Atomic accesses carry the tag of their lvalue. Atomic types themselves are
// in the omnipotent char class.
int atomicLoad(_Atomic int *p) { return *p; }

// CIR-LABEL: cir.func {{.*}}@atomicLoad
// CIR: cir.load {{.*}}atomic(seq_cst) {{.*}} tbaa(#[[CHAR_TAG]])

// LLVM-LABEL: define {{.*}}i32 @atomicLoad(
// LLVM: load atomic i32, ptr %{{.*}} seq_cst, align 4, !tbaa [[CHAR_TAG:![0-9]+]]

void atomicMember(struct S *s) { s->b = 1; }

// CIR-LABEL: cir.func {{.*}}@atomicMember
// CIR: cir.store {{.*}}atomic(seq_cst) {{.*}} tbaa(#[[S_B_TAG]])

// LLVM-LABEL: define {{.*}}void @atomicMember(
// LLVM: store atomic i32 1, ptr %{{.*}} seq_cst, align 4, !tbaa [[S_B_TAG:![0-9]+]]

// Complex values are accessed as their element type, as classic CodeGen does
// for the separate real and imaginary parts.
void complexCopy(_Complex float *a, _Complex float *b) { *a = *b; }

// CIR-LABEL: cir.func {{.*}}@complexCopy
// CIR: cir.load {{.*}} : !cir.ptr<!cir.complex<!cir.float>>, !cir.complex<!cir.float> tbaa(#[[FLOAT_TAG]])
// CIR: cir.store {{.*}} : !cir.complex<!cir.float>, !cir.ptr<!cir.complex<!cir.float>> tbaa(#[[FLOAT_TAG]])

// LLVM-LABEL: define {{.*}}void @complexCopy(
// CIR-LLVM: load { float, float }, ptr %{{.*}}, align 4, !tbaa [[FLOAT_TAG:![0-9]+]]
// CIR-LLVM: store { float, float } %{{.*}}, ptr %{{.*}}, align 4, !tbaa [[FLOAT_TAG]]
// OGCG: load float, ptr %{{.*}}, align 4, !tbaa [[FLOAT_TAG:![0-9]+]]
// OGCG: load float, ptr %{{.*}}, align 4, !tbaa [[FLOAT_TAG]]
// OGCG: store float %{{.*}}, ptr %{{.*}}, align 4, !tbaa [[FLOAT_TAG]]
// OGCG: store float %{{.*}}, ptr %{{.*}}, align 4, !tbaa [[FLOAT_TAG]]

void complexUnion(union V *v, _Complex double z) { v->z = z; }

// CIR-LABEL: cir.func {{.*}}@complexUnion
// CIR: cir.store {{.*}} : !cir.complex<!cir.double>, !cir.ptr<!cir.complex<!cir.double>> tbaa(#[[CHAR_TAG]])

// LLVM-LABEL: define {{.*}}void @complexUnion(
// CIR-LLVM: store { double, double } %{{.*}}, ptr %{{.*}}, align 8, !tbaa [[CHAR_TAG]]
// OGCG: store double %{{.*}}, ptr %{{.*}}, align 8, !tbaa [[CHAR_TAG]]
// OGCG: store double %{{.*}}, ptr %{{.*}}, align 8, !tbaa [[CHAR_TAG]]

// LLVM-DAG: [[ROOT:![0-9]+]] = !{!"Simple C/C++ TBAA"}
// LLVM-DAG: [[CHAR:![0-9]+]] = !{!"omnipotent char", [[ROOT]], i64 0}
// LLVM-DAG: [[INT:![0-9]+]] = !{!"int", [[CHAR]], i64 0}
// LLVM-DAG: [[FLOAT:![0-9]+]] = !{!"float", [[CHAR]], i64 0}
// LLVM-DAG: [[S:![0-9]+]] = !{!"S", [[INT]], i64 0, [[CHAR]], i64 4}
// LLVM-DAG: [[CHAR_TAG]] = !{[[CHAR]], [[CHAR]], i64 0}
// LLVM-DAG: [[FLOAT_TAG]] = !{[[FLOAT]], [[FLOAT]], i64 0}
// LLVM-DAG: [[S_B_TAG]] = !{[[S]], [[CHAR]], i64 4}
