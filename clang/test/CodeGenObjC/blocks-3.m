// RUN: %clang_cc1 -triple x86_64-apple-darwin9 -fobjc-runtime=macosx-fragile-10.5 -emit-llvm -fblocks -o - %s | \
// RUN:   FileCheck --implicit-check-not='{{_Block_object_|__(copy|destroy)_helper_block_|__Block_byref_object_}}' %s

int main(void) {
  typedef id aid __attribute__((aligned(1)));
  __block aid a1;
  __block id a2 __attribute__((aligned(2)));
  __block id a3 __attribute__((aligned(4)));
  __block id a4 __attribute__((aligned(8)));
  __block id a5, a6, a7;
  __block void (^b)(void);
  ^{ a1=a2=a3=a4=a5=a6=a7=0; b = 0; }();
  return 0;
}

// CHECK: __block_descriptor_{{.*}} ptr @__copy_helper_block_8_32r40r48r56r64r72r80r88r, ptr @__destroy_helper_block_8_32r40r48r56r64r72r80r88r,

// CHECK-LABEL: define {{.*}}@main(
// CHECK: store ptr @__Block_byref_object_copy_,
// CHECK: store ptr @__Block_byref_object_dispose_,
// CHECK: store ptr @__Block_byref_object_copy_,
// CHECK: store ptr @__Block_byref_object_dispose_,
// CHECK: store ptr @__Block_byref_object_copy_,
// CHECK: store ptr @__Block_byref_object_dispose_,
// CHECK: store ptr @__Block_byref_object_copy_,
// CHECK: store ptr @__Block_byref_object_dispose_,
// CHECK: store ptr @__Block_byref_object_copy_,
// CHECK: store ptr @__Block_byref_object_dispose_,
// CHECK: store ptr @__Block_byref_object_copy_,
// CHECK: store ptr @__Block_byref_object_dispose_,
// CHECK: store ptr @__Block_byref_object_copy_,
// CHECK: store ptr @__Block_byref_object_dispose_,
// CHECK: store ptr @__Block_byref_object_copy_.1,
// CHECK: store ptr @__Block_byref_object_dispose_.2,
// CHECK: call {{.*}}@_Block_object_dispose(ptr {{.*}}, i32 8)
// CHECK: call {{.*}}@_Block_object_dispose(ptr {{.*}}, i32 8)
// CHECK: call {{.*}}@_Block_object_dispose(ptr {{.*}}, i32 8)
// CHECK: call {{.*}}@_Block_object_dispose(ptr {{.*}}, i32 8)
// CHECK: call {{.*}}@_Block_object_dispose(ptr {{.*}}, i32 8)
// CHECK: call {{.*}}@_Block_object_dispose(ptr {{.*}}, i32 8)
// CHECK: call {{.*}}@_Block_object_dispose(ptr {{.*}}, i32 8)
// CHECK: call {{.*}}@_Block_object_dispose(ptr {{.*}}, i32 8)

// CHECK: define {{.*}}@__Block_byref_object_copy_(
// CHECK: call {{.*}}@_Block_object_assign(ptr {{.*}}, i32 131)
// CHECK: declare {{.*}}@_Block_object_assign(

// CHECK: define {{.*}}@__Block_byref_object_dispose_(
// CHECK: call {{.*}}@_Block_object_dispose(ptr {{.*}}, i32 131)
// CHECK: declare {{.*}}@_Block_object_dispose(

// CHECK: define {{.*}}@__Block_byref_object_copy_.1(
// CHECK: call {{.*}}@_Block_object_assign(ptr {{.*}}, i32 135)

// CHECK: define {{.*}}@__Block_byref_object_dispose_.2(
// CHECK: call {{.*}}@_Block_object_dispose(ptr {{.*}}, i32 135)

// CHECK: define {{.*}}@__copy_helper_block_8_32r40r48r56r64r72r80r88r(
// CHECK: call {{.*}}@_Block_object_assign(ptr {{.*}}, i32 8)
// CHECK: call {{.*}}@_Block_object_assign(ptr {{.*}}, i32 8)
// CHECK: call {{.*}}@_Block_object_assign(ptr {{.*}}, i32 8)
// CHECK: call {{.*}}@_Block_object_assign(ptr {{.*}}, i32 8)
// CHECK: call {{.*}}@_Block_object_assign(ptr {{.*}}, i32 8)
// CHECK: call {{.*}}@_Block_object_assign(ptr {{.*}}, i32 8)
// CHECK: call {{.*}}@_Block_object_assign(ptr {{.*}}, i32 8)
// CHECK: call {{.*}}@_Block_object_assign(ptr {{.*}}, i32 8)

// CHECK: define {{.*}}@__destroy_helper_block_8_32r40r48r56r64r72r80r88r(
// CHECK: call {{.*}}@_Block_object_dispose(ptr {{.*}}, i32 8)
// CHECK: call {{.*}}@_Block_object_dispose(ptr {{.*}}, i32 8)
// CHECK: call {{.*}}@_Block_object_dispose(ptr {{.*}}, i32 8)
// CHECK: call {{.*}}@_Block_object_dispose(ptr {{.*}}, i32 8)
// CHECK: call {{.*}}@_Block_object_dispose(ptr {{.*}}, i32 8)
// CHECK: call {{.*}}@_Block_object_dispose(ptr {{.*}}, i32 8)
// CHECK: call {{.*}}@_Block_object_dispose(ptr {{.*}}, i32 8)
// CHECK: call {{.*}}@_Block_object_dispose(ptr {{.*}}, i32 8)
