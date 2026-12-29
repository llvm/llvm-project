// RUN: %clang_cc1 %s -fptrauth-function-pointer-type-discrimination -triple arm64e-apple-ios13 -fptrauth-calls -fptrauth-intrinsics \
// RUN:   -disable-llvm-passes -emit-llvm -o- | FileCheck %s --check-prefixes=CHECK,TYPE

// RUN: %clang_cc1 %s -fptrauth-function-pointer-type-discrimination -triple aarch64-linux-gnu  -fptrauth-calls -fptrauth-intrinsics \
// RUN:   -disable-llvm-passes -emit-llvm -o- | FileCheck %s --check-prefixes=CHECK,TYPE

// RUN: %clang_cc1 %s -fptrauth-function-pointer-type-discrimination -triple aarch64-linux-pauthtest  -fptrauth-calls -fptrauth-intrinsics \
// RUN:   -disable-llvm-passes -emit-llvm -o- | FileCheck %s --check-prefixes=CHECK,TYPE

// RUN: %clang_cc1 %s -triple arm64e-apple-ios13 -fptrauth-calls -fptrauth-intrinsics \
// RUN:   -disable-llvm-passes -emit-llvm -o- | FileCheck %s --check-prefixes=CHECK,ZERO

// RUN: %clang_cc1 %s -triple aarch64-linux-gnu  -fptrauth-calls -fptrauth-intrinsics \
// RUN:   -disable-llvm-passes -emit-llvm -o- | FileCheck %s --check-prefixes=CHECK,ZERO

// RUN: %clang_cc1 %s -triple aarch64-linux-pauthtest  -fptrauth-calls -fptrauth-intrinsics \
// RUN:   -disable-llvm-passes -emit-llvm -o- | FileCheck %s --check-prefixes=CHECK,ZERO

// A conversion from a constant integer to a function pointer type never results
// in a signed pointer. Cast must leave the integer value unsigned. This is
// already the case for constant initializers.

#define SIG_IGN ((void (*)(int))1)

void (*handler)(int);
void (*fptr)(void);
unsigned long uintptr;

// CHECK: @static_ign = global ptr inttoptr (i64 1 to ptr)
void (*static_ign)(int) = SIG_IGN;

// CHECK-LABEL: define{{.*}} void @test_store_ign
void test_store_ign(void) {
  handler = SIG_IGN;
  // CHECK-NOT: @llvm.ptrauth
  // CHECK: store ptr inttoptr (i64 1 to ptr), ptr @handler
  // CHECK-NOT: @llvm.ptrauth
  // CHECK: ret void
}

// CHECK-LABEL: define{{.*}} i32 @test_compare_ign
int test_compare_ign(void) {
  return handler == SIG_IGN;
  // CHECK-NOT: @llvm.ptrauth
  // CHECK: [[LOAD:%.*]] = load ptr, ptr @handler
  // CHECK-NOT: @llvm.ptrauth
  // CHECK: icmp eq ptr [[LOAD]], inttoptr (i64 1 to ptr)
  // CHECK-NOT: @llvm.ptrauth
  // CHECK: ret i32
}

// CHECK-LABEL: define{{.*}} void @test_ign_to_int
void test_ign_to_int(void) {
  uintptr = (unsigned long)SIG_IGN;
  // CHECK-NOT: @llvm.ptrauth
  // CHECK: store i64 1, ptr @uintptr
  // CHECK-NOT: @llvm.ptrauth
  // CHECK: ret void
}

// CHECK-LABEL: define{{.*}} void @test_ign_through_opaque
void test_ign_through_opaque(void) {
  handler = (void (*)(int))(void *)1;
  // CHECK-NOT: @llvm.ptrauth
  // CHECK: store ptr inttoptr (i64 1 to ptr), ptr @handler
  // CHECK-NOT: @llvm.ptrauth
  // CHECK: ret void
}

// CHECK-LABEL: define{{.*}} void @test_enum_constant
void test_enum_constant(void) {
  enum { IGN = 1 };
  handler = (void (*)(int))IGN;
  // CHECK-NOT: @llvm.ptrauth
  // CHECK: store ptr inttoptr (i64 1 to ptr), ptr @handler
  // CHECK-NOT: @llvm.ptrauth
  // CHECK: ret void
}

// A function's address must be signed, a cast resigns it.
void handler_fn(int);

// CHECK-LABEL: define{{.*}} void @test_function_address
void test_function_address(void) {
  fptr = (void (*)(void))handler_fn;
  // TYPE: call i64 @llvm.ptrauth.resign(i64 ptrtoint (ptr ptrauth (ptr @handler_fn, i32 0, i64 2712) to i64), i32 0, i64 2712, i32 0, i64 18983)
  // ZERO: store ptr ptrauth (ptr @handler_fn, i32 0), ptr @fptr
  // CHECK: ret void
}

// An integer that is not a constant may hold a code address, resign on cast.
// CHECK-LABEL: define{{.*}} void @test_int_variable
void test_int_variable(void) {
  handler = (void (*)(int))uintptr;
  // TYPE: call i64 @llvm.ptrauth.resign(i64 {{.*}}, i32 0, i64 0, i32 0, i64 2712)
  // ZERO-NOT: @llvm.ptrauth
  // CHECK: ret void
}
