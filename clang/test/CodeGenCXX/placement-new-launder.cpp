// RUN: %clang_cc1 -triple=x86_64-linux-gnu -emit-llvm -fstrict-vtable-pointers -o - %s \
// RUN: | FileCheck --check-prefixes=CHECK,CHECK-STRICT %s
// RUN: %clang_cc1 -triple=x86_64-linux-gnu -emit-llvm -o - %s \
// RUN: | FileCheck --check-prefixes=CHECK,CHECK-NONSTRICT %s

// ------------------------------------
//
//          No launder cases
//
// ------------------------------------

using size_t = decltype(sizeof(0));
void *operator new(size_t, void*) noexcept;
void *operator new[](size_t, void*) noexcept;

// CHECK-LABEL: define{{.*}} void @test_placement_new_launder_int(
extern "C" void test_placement_new_launder_int(void *p) {
  // CHECK-NOT: @llvm.launder.invariant.group
  new (p) int(42);

  // CHECK: ret void
}

// CHECK-LABEL: define{{.*}} void @test_placement_new_launder_int_array(
extern "C" void test_placement_new_launder_int_array(void *p) {
  // CHECK-NOT: @llvm.launder.invariant.group
  new (p) int[4];

  // CHECK: ret void
}

struct PlainStruct {};

// CHECK-LABEL: define{{.*}} void @test_placement_new_launder_plain_struct(
extern "C" void test_placement_new_launder_plain_struct(void *p) {
  // CHECK-NOT: @llvm.launder.invariant.group
  new (p) PlainStruct {};

  // CHECK: ret void
}

struct DerivedPlainStruct : PlainStruct {};

// CHECK-LABEL: define{{.*}} void @test_placement_new_launder_derived_plain_struct(
extern "C" void test_placement_new_launder_derived_plain_struct(void *p) {
  // CHECK-NOT: @llvm.launder.invariant.group
  new (p) DerivedPlainStruct {};

  // CHECK: ret void
}

// ------------------------------------
//
//     Launder under strict cases
//
// ------------------------------------

struct Dynamic {
  virtual void function();
};

// CHECK-LABEL: define{{.*}} void @test_placement_new_launder_dynamic(
extern "C" void test_placement_new_launder_dynamic(void *p) {
  // CHECK-STRICT: @llvm.launder.invariant.group
  // CHECK-NONSTRICT-NOT: @llvm.launder.invariant.group
  new (p) Dynamic {};

  // CHECK: ret void
}

// CHECK-LABEL: define{{.*}} void @test_placement_new_launder_dynamic_array(
extern "C" void test_placement_new_launder_dynamic_array(void *p) {
  // CHECK-STRICT: @llvm.launder.invariant.group
  // CHECK-NONSTRICT-NOT: @llvm.launder.invariant.group
  new (p) Dynamic[2];

  // CHECK: ret void
}

struct HoldsDynamic {
  Dynamic dynamic;
};

// CHECK-LABEL: define{{.*}} void @test_placement_new_launder_holds_dynamic(
extern "C" void test_placement_new_launder_holds_dynamic(void *p) {
  // CHECK-STRICT: @llvm.launder.invariant.group
  // CHECK-NONSTRICT-NOT: @llvm.launder.invariant.group
  new (p) HoldsDynamic {};

  // CHECK: ret void
}

struct HoldsDynamicDerived : HoldsDynamic {};

// CHECK-LABEL: define{{.*}} void @test_placement_new_launder_holds_dynamic_derived(
extern "C" void test_placement_new_launder_holds_dynamic_derived(void *p) {
  // CHECK-STRICT: @llvm.launder.invariant.group
  // CHECK-NONSTRICT-NOT: @llvm.launder.invariant.group
  new (p) HoldsDynamicDerived {};

  // CHECK: ret void
}

union UnionWithDynamic {
  Dynamic dynamic;
};

// CHECK-LABEL: define{{.*}} void @test_placement_new_launder_union_with_dynamic(
extern "C" void test_placement_new_launder_union_with_dynamic(void *p) {
  // CHECK-STRICT: @llvm.launder.invariant.group
  // CHECK-NONSTRICT-NOT: @llvm.launder.invariant.group
  new (p) UnionWithDynamic {};

  // CHECK: ret void
}
