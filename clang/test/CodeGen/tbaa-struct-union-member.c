// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O1 -disable-llvm-passes \
// RUN:   -emit-llvm -o - %s | FileCheck %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O1 -disable-llvm-passes \
// RUN:   -x c++ -emit-llvm -o - %s | FileCheck %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O1 -disable-llvm-passes \
// RUN:   -new-struct-path-tbaa -emit-llvm -o - %s | FileCheck %s --check-prefix=NEW

// A union member may be read or written as another member's type, so
// !tbaa.struct describes a copy to or from one with omnipotent char fields.

struct A { int x; };
struct B { float f; };
union U { struct A a; struct B b; };

// CHECK-LABEL: define {{.*}}copy_from_member
// CHECK: call void @llvm.memcpy{{.*}}, !tbaa.struct [[CHAR_FIELD:![0-9]+]]
// NEW-LABEL: define {{.*}}copy_from_member
// NEW: call void @llvm.memcpy{{.*}}, !tbaa [[NEW_CHAR:![0-9]+]], !tbaa.struct
void copy_from_member(struct B *d, union U *u) { *d = u->b; }

// CHECK-LABEL: define {{.*}}copy_to_member
// CHECK: call void @llvm.memcpy{{.*}}, !tbaa.struct [[CHAR_FIELD]]
// NEW-LABEL: define {{.*}}copy_to_member
// NEW: call void @llvm.memcpy{{.*}}, !tbaa [[NEW_CHAR]], !tbaa.struct
void copy_to_member(union U *u, struct B *s) { u->b = *s; }

// CHECK-LABEL: define {{.*}}init_from_member
// CHECK: call void @llvm.memcpy{{.*}}, !tbaa.struct [[CHAR_FIELD]]
// NEW-LABEL: define {{.*}}init_from_member
// NEW: call void @llvm.memcpy{{.*}}, !tbaa [[NEW_CHAR]], !tbaa.struct
float init_from_member(union U *u) {
  struct B b = u->b;
  return b.f;
}

// CHECK-LABEL: define {{.*}}copy_struct
// CHECK: call void @llvm.memcpy{{.*}}, !tbaa.struct [[FLOAT_FIELD:![0-9]+]]
// NEW-LABEL: define {{.*}}copy_struct
// NEW: call void @llvm.memcpy{{.*}}, !tbaa [[NEW_B:![0-9]+]], !tbaa.struct
void copy_struct(struct B *d, struct B *s) { *d = *s; }

// CHECK-DAG: [[CHAR_FIELD]] = !{i64 0, i64 4, [[CHAR_TAG:![0-9]+]]}
// CHECK-DAG: [[CHAR_TAG]] = !{[[CHAR:![0-9]+]], [[CHAR]], i64 0}
// CHECK-DAG: [[CHAR]] = !{!"omnipotent char",
// CHECK-DAG: [[FLOAT_FIELD]] = !{i64 0, i64 4, [[FLOAT_TAG:![0-9]+]]}
// CHECK-DAG: [[FLOAT_TAG]] = !{[[FLOAT:![0-9]+]], [[FLOAT]], i64 0}
// CHECK-DAG: [[FLOAT]] = !{!"float", [[CHAR]], i64 0}

// NEW-DAG: [[NEW_CHAR]] = !{[[NEW_CHAR_T:![0-9]+]], [[NEW_CHAR_T]], i64 0, i64 0}
// NEW-DAG: [[NEW_CHAR_T]] = !{{{.*}}, !"omnipotent char"}
// NEW-DAG: [[NEW_B]] = !{[[NEW_B_T:![0-9]+]], [[NEW_B_T]], i64 0, i64 4}
// NEW-DAG: [[NEW_B_T]] = !{{{.*}}, !"B", {{.*}}}
