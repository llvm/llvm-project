// RUN: %clang_cc1 -triple x86_64-linux-gnu -O1 -disable-llvm-passes -emit-llvm -o - %s | FileCheck %s
// RUN: %clang_cc1 -triple x86_64-linux-gnu -O1 -disable-llvm-passes -emit-llvm -o - %s -new-struct-path-tbaa | FileCheck %s
// RUN: %if asserts %{ %clang_cc1 -triple x86_64-linux-gnu -O1 -disable-llvm-passes -emit-llvm -o /dev/null %s \
// RUN:     -mllvm -debug-only=codegen-tbaa 2>&1 | FileCheck %s --check-prefix=COLLECT %}

// LLVM uniques identical metadata even if Clang rebuilds it. Check the number
// of field walks as well as the tags on the copies.
// COLLECT-COUNT-3: Collecting !tbaa.struct fields for
// COLLECT-NOT: Collecting !tbaa.struct fields for

struct S { int field; };
typedef struct S Plain;
typedef struct S __attribute__((may_alias)) Alias;
struct Flex { int field; char tail[]; };

void copy(struct S *p, Plain *q, Alias *a, struct Flex *x, struct Flex *y) {
  // The plain typedef shares the entry for S. The may_alias typedef needs
  // its own entry with a character access tag.
  // CHECK: call void @llvm.memcpy{{.*}}!tbaa.struct [[PLAIN:![0-9]+]]
  // CHECK: call void @llvm.memcpy{{.*}}!tbaa.struct [[ALIAS:![0-9]+]]
  // CHECK: call void @llvm.memcpy{{.*}}!tbaa.struct [[PLAIN]]
  // CHECK: call void @llvm.memcpy{{.*}}!tbaa.struct [[ALIAS]]
  p[1] = p[0];
  a[1] = a[0];
  q[2] = q[0];
  a[2] = a[0];

  // Cache the absence of metadata for unsupported records, too.
  // CHECK: call void @llvm.memcpy
  // CHECK-NOT: !tbaa.struct
  // CHECK: call void @llvm.memcpy
  // CHECK-NOT: !tbaa.struct
  // CHECK: ret void
  *x = *y;
  *y = *x;
}

// CHECK-DAG: [[INT:![0-9]+]] = !{{.*}}!"int"
// CHECK-DAG: [[CHAR:![0-9]+]] = !{{.*}}!"omnipotent char"
// CHECK-DAG: [[PLAIN]] = !{i64 0, i64 4, [[INT_TAG:![0-9]+]]}
// CHECK-DAG: [[INT_TAG]] = !{[[INT]], [[INT]], i64 0
// CHECK-DAG: [[ALIAS]] = !{i64 0, i64 4, [[CHAR_TAG:![0-9]+]]}
// CHECK-DAG: [[CHAR_TAG]] = !{[[CHAR]], [[CHAR]], i64 0
