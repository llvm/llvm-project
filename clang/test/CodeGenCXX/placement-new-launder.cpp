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
  // CHECK: ret void

  new (p) int(42);
}

// CHECK-LABEL: define{{.*}} void @test_placement_new_launder_int_array(
extern "C" void test_placement_new_launder_int_array(void *p) {
  // CHECK-NOT: @llvm.launder.invariant.group
  // CHECK: ret void

  new (p) int[4];
}

struct PlainStruct {};

// CHECK-LABEL: define{{.*}} void @test_placement_new_launder_plain_struct(
extern "C" void test_placement_new_launder_plain_struct(void *p) {
  // CHECK-NOT: @llvm.launder.invariant.group
  // CHECK: ret void

  new (p) PlainStruct {};
}

struct DerivedPlainStruct : PlainStruct {};

// CHECK-LABEL: define{{.*}} void @test_placement_new_launder_derived_plain_struct(
extern "C" void test_placement_new_launder_derived_plain_struct(void *p) {
  // CHECK-NOT: @llvm.launder.invariant.group
  // CHECK: ret void

  new (p) DerivedPlainStruct {};
}

// ------------------------------------
//
//     Launder under strict cases
//
// ------------------------------------

struct Dynamic {
  virtual void function();
};

// CHECK-LABEL: define{{.*}} ptr @test_placement_new_launder_dynamic(
extern "C" Dynamic *test_placement_new_launder_dynamic(void *p) {
  // CHECK-NONSTRICT-NOT: call ptr @llvm.launder.invariant.group

  // CHECK-STRICT: [[P:%.*]] = load ptr, ptr %p.addr
  // CHECK-STRICT: [[L:%.*]] = call ptr @llvm.launder.invariant.group.p0(ptr [[P]])
  // CHECK-STRICT-NOT: @llvm.launder.invariant.group
  // CHECK-STRICT: call void @_ZN7DynamicC1Ev(ptr {{.*}} [[L]])
  // CHECK-STRICT-NOT: @llvm.launder.invariant.group
  // CHECK-STRICT: ret ptr [[L]]

  // CHECK-LABEL: {{^}}}

  return new (p) Dynamic {};
}

// CHECK-LABEL: define{{.*}} ptr @test_placement_new_launder_dynamic_array(
extern "C" Dynamic *test_placement_new_launder_dynamic_array(void *p) {
  // CHECK-NONSTRICT-NOT: call ptr @llvm.launder.invariant.group

  // CHECK-STRICT: [[P:%.*]] = load ptr, ptr %p.addr
  // CHECK-STRICT: [[L:%.*]] = call ptr @llvm.launder.invariant.group.p0(ptr [[P]])
  // CHECK-STRICT-NOT: @llvm.launder.invariant.group
  // CHECK-STRICT: [[CUR:%.*]] = phi ptr [ [[L]],
  // CHECK-STRICT: call void @_ZN7DynamicC1Ev(ptr {{.*}} [[CUR]])
  // CHECK-STRICT-NOT: @llvm.launder.invariant.group
  // CHECK-STRICT: ret ptr [[L]]

  // CHECK-LABEL: {{^}}}

  return new (p) Dynamic[2];
}

struct HoldsDynamic {
  Dynamic dynamic;
};

// CHECK-LABEL: define{{.*}} ptr @test_placement_new_launder_holds_dynamic(
extern "C" HoldsDynamic *test_placement_new_launder_holds_dynamic(void *p) {
  // CHECK-NONSTRICT-NOT: call ptr @llvm.launder.invariant.group

  // CHECK-STRICT: [[P:%.*]] = load ptr, ptr %p.addr
  // CHECK-STRICT: [[L:%.*]] = call ptr @llvm.launder.invariant.group.p0(ptr [[P]])
  // CHECK-STRICT-NOT: @llvm.launder.invariant.group
  // CHECK-STRICT: [[DYN:%.*]] = getelementptr {{.*}} ptr [[L]], i32 0, i32 0
  // CHECK-STRICT: call void @_ZN7DynamicC1Ev(ptr {{.*}} [[DYN]])
  // CHECK-STRICT-NOT: @llvm.launder.invariant.group
  // CHECK-STRICT: ret ptr [[L]]

  // CHECK-LABEL: {{^}}}

  return new (p) HoldsDynamic {};
}

struct HoldsDynamicDerived : HoldsDynamic {};

// CHECK-LABEL: define{{.*}} ptr @test_placement_new_launder_holds_dynamic_derived(
extern "C" HoldsDynamicDerived *
test_placement_new_launder_holds_dynamic_derived(void *p) {
  // CHECK-NONSTRICT-NOT: call ptr @llvm.launder.invariant.group

  // CHECK-STRICT: [[P:%.*]] = load ptr, ptr %p.addr
  // CHECK-STRICT: [[L:%.*]] = call ptr @llvm.launder.invariant.group.p0(ptr [[P]])
  // CHECK-STRICT-NOT: @llvm.launder.invariant.group
  // CHECK-STRICT: [[DYN:%.*]] = getelementptr {{.*}} ptr [[L]], i32 0, i32 0
  // CHECK-STRICT: call void @_ZN7DynamicC1Ev(ptr {{.*}} [[DYN]])
  // CHECK-STRICT-NOT: @llvm.launder.invariant.group
  // CHECK-STRICT: ret ptr [[L]]

  // CHECK-LABEL: {{^}}}

  return new (p) HoldsDynamicDerived {};
}

union UnionWithDynamic {
  Dynamic dynamic;
};

// CHECK-LABEL: define{{.*}} ptr @test_placement_new_launder_union_with_dynamic(
extern "C" UnionWithDynamic *
test_placement_new_launder_union_with_dynamic(void *p) {
  // CHECK-NONSTRICT-NOT: call ptr @llvm.launder.invariant.group

  // CHECK-STRICT: [[P:%.*]] = load ptr, ptr %p.addr
  // CHECK-STRICT: [[L1:%.*]] = call ptr @llvm.launder.invariant.group.p0(ptr [[P]])
  // CHECK-STRICT: [[L2:%.*]] = call ptr @llvm.launder.invariant.group.p0(ptr [[L1]])
  // CHECK-STRICT-NOT: @llvm.launder.invariant.group
  // CHECK-STRICT: call void @_ZN7DynamicC1Ev(ptr {{.*}} [[L2]])
  // CHECK-STRICT-NOT: @llvm.launder.invariant.group
  // CHECK-STRICT: ret ptr [[L1]]

  // CHECK-LABEL: {{^}}}

  return new (p) UnionWithDynamic {};
}
