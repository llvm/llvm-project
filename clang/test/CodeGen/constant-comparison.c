// RUN: %clang_cc1 -emit-llvm %s -o - 2>&1 | FileCheck --check-prefix=WARN %s
// RUN: %clang_cc1 -fno-ident -emit-llvm %s -o - | FileCheck %s

// WARN-NOT: warning

// CHECK: @c1 = {{.*}}global ptr @a, align
// CHECK: @c2 = {{.*}}global ptr @a, align
// CHECK: @c3 = {{.*}}global ptr @a, align
// CHECK: @c4 = {{.*}}global ptr @a, align
// CHECK: @c5 = {{.*}}global ptr getelementptr (i8, ptr @a, i{{32|64}} 4), align
// CHECK: @c6 = {{.*}}global i32 0, align
// CHECK: @b = {{.*}}global i32 0, align
// CHECK-NOT: @b

int a, b;
int *c1 = 1 < 2 ? &a : &b;
int *c2 = 3 != 3LL ? &b : &a;
int *c3 = !(3 <= 4.0) ? &b : &a;
int *c4 = &a - (6 * 5 > 30);
int *c5 = &a + (6 * 5 >= 30);
int c6 = 44 < 33;


