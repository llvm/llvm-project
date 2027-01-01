// RUN: %clang_cc1 -emit-llvm < %s | FileCheck %s

// CHECK-LABEL: @a(
// CHECK: call {{.*}}i32 @puts(ptr noundef @{{.*}})
// CHECK-NOT: puts
// CHECK: ret i32
// CHECK: declare {{.*}}i32 @puts(ptr noundef)

// CHECK-LABEL: @b(
// CHECK: call {{.*}}i32 @puts(ptr noundef @{{.*}})
// CHECK-NOT: puts

// CHECK-LABEL: @c(
// CHECK: call {{.*}}i32 @puts(ptr noundef @{{.*}})
// CHECK-NOT: puts

int puts(const char *);

// PR3248
int a(int x)
{
  int (*y)[x];
  return sizeof(*(puts("asdf"),y));
}

// PR3247
int b(void) {
  return sizeof(*(char(*)[puts("asdf")])0);
}

// PR3247
int c(void) {
  static int (*y)[puts("asdf")];
  return sizeof(*y);
}
