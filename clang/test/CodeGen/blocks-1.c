// RUN: %clang_cc1 -triple thumbv7-apple-ios %s -emit-llvm -o - -fblocks | \
// RUN:   FileCheck --implicit-check-not='{{_Block_object_|__(copy|destroy)_helper_block_|__Block_byref_object_}}' %s
// RUN: %clang_cc1 -triple thumbv7-unknown-windows %s -emit-llvm -o - -fblocks | \
// RUN:   FileCheck --implicit-check-not='{{_Block_object_|__(copy|destroy)_helper_block_|__Block_byref_object_}}' \
// RUN:   --check-prefixes=CHECK,WINDOWS %s

int printf(const char *, ...);

void test1(void) {
  __block int a;
  int b=2;
  a=1;
  printf("a is %d, b is %d\n", a, b);
  ^{ a = 10; printf("a is %d, b is %d\n", a, b); }(); // needs copy/dispose
  printf("a is %d, b is %d\n", a, b);
  a = 1;
  printf("a is %d, b is %d\n", a, b);
}

void test2(void) {
  __block int a;
  a=1;
  printf("a is %d\n", a);
  ^{ // needs copy/dispose
    ^{ // needs copy/dispose
      a = 10;
    }();
  }();
  printf("a is %d\n", a);
  a = 1;
  printf("a is %d\n", a);
}

void test3(void) {
  __block int k;
  __block int (^j)(int);
  ^{j=0; k=0;}(); // needs copy/dispose
}

int test4(void) {
  extern int g;
  static int i = 1;
  ^(int j){ i = j; g = 0; }(0); // does not need copy/dispose
  return i + g;
}

int g;

void test5(void) {
  __block struct { int i; } i;
  ^{ (void)i; }(); // needs copy/dispose
}

void test6(void) {
  __block int i;
  ^{ i=1; }(); // needs copy/dispose
  ^{}(); // does not need copy/dispose
}

void test7(void) {
  ^{ // does not need copy/dispose
    __block int i;
    ^{ i = 1; }(); // needs copy/dispose
  }();
}

int main(void) {
  int rv = 0;
  test1();
  test2();
  test3();
  rv += test4();
  test5();
  return rv;
}

// WINDOWS: $__copy_helper_block_4_20r = comdat any
// WINDOWS: $__destroy_helper_block_4_20r = comdat any
// WINDOWS: $__copy_helper_block_4_20r24r = comdat any
// WINDOWS: $__destroy_helper_block_4_20r24r = comdat any
// CHECK: __block_descriptor_{{.*}} ptr @__copy_helper_block_4_20r, ptr @__destroy_helper_block_4_20r,
// CHECK: __block_descriptor_{{.*}} ptr @__copy_helper_block_4_20r, ptr @__destroy_helper_block_4_20r,
// CHECK: __block_descriptor_{{.*}} ptr @__copy_helper_block_4_20r, ptr @__destroy_helper_block_4_20r,
// CHECK: __block_descriptor_{{.*}} ptr @__copy_helper_block_4_20r24r, ptr @__destroy_helper_block_4_20r24r,
// CHECK: __block_descriptor_{{.*}} ptr @__copy_helper_block_4_20r, ptr @__destroy_helper_block_4_20r,
// CHECK: __block_descriptor_{{.*}} ptr @__copy_helper_block_4_20r, ptr @__destroy_helper_block_4_20r,
// CHECK: __block_descriptor_{{.*}} ptr @__copy_helper_block_4_20r, ptr @__destroy_helper_block_4_20r,

// CHECK-LABEL: define {{.*}}@test1(
// CHECK: call {{.*}}@_Block_object_dispose(ptr {{.*}}, i32 8)

// CHECK: define {{.*}}@__copy_helper_block_4_20r(
// CHECK: call {{.*}}@_Block_object_assign(ptr {{.*}}, i32 8)
// CHECK: declare {{.*}}@_Block_object_assign(

// CHECK: define {{.*}}@__destroy_helper_block_4_20r(
// CHECK: call {{.*}}@_Block_object_dispose(ptr {{.*}}, i32 8)
// CHECK: declare {{.*}}@_Block_object_dispose(

// CHECK-LABEL: define {{.*}}@test2(
// CHECK: call {{.*}}@_Block_object_dispose(ptr {{.*}}, i32 8)

// CHECK-LABEL: define {{.*}}@test3(
// CHECK: store ptr @__Block_byref_object_copy_,
// CHECK: store ptr @__Block_byref_object_dispose_,
// CHECK: call {{.*}}@_Block_object_dispose(ptr {{.*}}, i32 8)
// CHECK: call {{.*}}@_Block_object_dispose(ptr {{.*}}, i32 8)

// CHECK: define {{.*}}@__Block_byref_object_copy_(
// CHECK: call {{.*}}@_Block_object_assign(ptr {{.*}}, i32 135)

// CHECK: define {{.*}}@__Block_byref_object_dispose_(
// CHECK: call {{.*}}@_Block_object_dispose(ptr {{.*}}, i32 135)

// CHECK: define {{.*}}@__copy_helper_block_4_20r24r(
// CHECK: call {{.*}}@_Block_object_assign(ptr {{.*}}, i32 8)
// CHECK: call {{.*}}@_Block_object_assign(ptr {{.*}}, i32 8)

// CHECK: define {{.*}}@__destroy_helper_block_4_20r24r(
// CHECK: call {{.*}}@_Block_object_dispose(ptr {{.*}}, i32 8)
// CHECK: call {{.*}}@_Block_object_dispose(ptr {{.*}}, i32 8)

// CHECK-LABEL: define {{.*}}@test5(
// CHECK: call {{.*}}@_Block_object_dispose(ptr {{.*}}, i32 8)

// CHECK-LABEL: define {{.*}}@test6(
// CHECK: call {{.*}}@_Block_object_dispose(ptr {{.*}}, i32 8)

// CHECK-LABEL: define {{.*}}@__test7_block_invoke(
// CHECK: call {{.*}}@_Block_object_dispose(ptr {{.*}}, i32 8)
