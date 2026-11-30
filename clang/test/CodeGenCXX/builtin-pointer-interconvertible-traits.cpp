// RUN: %clang_cc1 -triple x86_64-linux-gnu -std=c++20 -emit-llvm -o - %s | FileCheck %s --check-prefixes=CHECK,ITANIUM -DINT=i64
// RUN: %clang_cc1 -triple x86_64-windows-msvc -std=c++20 -emit-llvm -o - %s | FileCheck %s --check-prefixes=CHECK,MSABI -DINT=i32
// RUN: %clang_cc1 -triple x86_64-windows-msvc -fms-extensions -std=c++20 -emit-llvm -o - %s -DVIRTUAL_MODEL | FileCheck %s --check-prefix=VIRTUAL

// Pointers to members that are not constants are compared with a pointer to
// member at the offset of each member that the trait accepts.

struct A { int x; int y; };
struct B { int p; int q; };
struct Base { int b0; int b1; };
struct D : Base {};
union V { int a; float b; };
union VI { int a; int b; };
struct Anon { int x; struct { int a; int b; }; };
struct E1 {};
struct E2 {};
struct Emp : E1, E2 { int x; };

// ITANIUM-LABEL: define {{.*}} @_Z16interconvertibleM1Ai(
// MSABI-LABEL: define {{.*}} @"?interconvertible@@
// CHECK: [[M:%.*]] = load [[INT]]
// CHECK-NEXT: [[EQ:%.*]] = icmp eq [[INT]] [[M]], 0
// CHECK-NEXT: ret i1 [[EQ]]
bool interconvertible(int A::*m) {
  return __builtin_is_pointer_interconvertible_with_class(m);
}

// ITANIUM-LABEL: define {{.*}} @_Z22interconvertible_unionM1Vi(
// MSABI-LABEL: define {{.*}} @"?interconvertible_union@@
// CHECK: [[M:%.*]] = load [[INT]]
// CHECK-NEXT: [[EQ:%.*]] = icmp eq [[INT]] [[M]], 0
// CHECK-NEXT: ret i1 [[EQ]]
bool interconvertible_union(int V::*m) {
  return __builtin_is_pointer_interconvertible_with_class(m);
}

// Each member of a union is at offset 0, so one comparison is enough.
// ITANIUM-LABEL: define {{.*}} @_Z27interconvertible_union_bothM2VIi(
// MSABI-LABEL: define {{.*}} @"?interconvertible_union_both@@
// CHECK: [[M:%.*]] = load [[INT]]
// CHECK-NEXT: [[EQ:%.*]] = icmp eq [[INT]] [[M]], 0
// CHECK-NEXT: ret i1 [[EQ]]
bool interconvertible_union_both(int VI::*m) {
  return __builtin_is_pointer_interconvertible_with_class(m);
}

// The members of D are those of its base.
// ITANIUM-LABEL: define {{.*}} @_Z26interconvertible_inheritedM1Di(
// MSABI-LABEL: define {{.*}} @"?interconvertible_inherited@@
// CHECK: [[M:%.*]] = load [[INT]]
// CHECK-NEXT: [[EQ:%.*]] = icmp eq [[INT]] [[M]], 0
// CHECK-NEXT: ret i1 [[EQ]]
bool interconvertible_inherited(int D::*m) {
  return __builtin_is_pointer_interconvertible_with_class(m);
}

// In the Microsoft ABI, the second empty base takes a byte, so x is at
// offset 4.
// ITANIUM-LABEL: define {{.*}} @_Z26interconvertible_emptybaseM3Empi(
// MSABI-LABEL: define {{.*}} @"?interconvertible_emptybase@@
// CHECK: [[M:%.*]] = load [[INT]]
// ITANIUM-NEXT: [[EQ:%.*]] = icmp eq [[INT]] [[M]], 0
// MSABI-NEXT: [[EQ:%.*]] = icmp eq [[INT]] [[M]], 4
// CHECK-NEXT: ret i1 [[EQ]]
bool interconvertible_emptybase(int Emp::*m) {
  return __builtin_is_pointer_interconvertible_with_class(m);
}

// No member of A has type float.
// ITANIUM-LABEL: define {{.*}} @_Z21interconvertible_noneM1Af(
// MSABI-LABEL: define {{.*}} @"?interconvertible_none@@
// CHECK-NOT: icmp
// CHECK: ret i1 false
bool interconvertible_none(float A::*m) {
  return __builtin_is_pointer_interconvertible_with_class(m);
}

// ITANIUM-LABEL: define {{.*}} @_Z13correspondingM1AiM1Bi(
// MSABI-LABEL: define {{.*}} @"?corresponding@@
// CHECK: [[M1:%.*]] = load [[INT]]
// CHECK-NEXT: [[M2:%.*]] = load [[INT]]
// CHECK-NEXT: [[EQ1:%.*]] = icmp eq [[INT]] [[M1]], 0
// CHECK-NEXT: [[EQ2:%.*]] = icmp eq [[INT]] [[M2]], 0
// CHECK-NEXT: [[AND1:%.*]] = and i1 [[EQ1]], [[EQ2]]
// CHECK-NEXT: [[EQ3:%.*]] = icmp eq [[INT]] [[M1]], 4
// CHECK-NEXT: [[EQ4:%.*]] = icmp eq [[INT]] [[M2]], 4
// CHECK-NEXT: [[AND2:%.*]] = and i1 [[EQ3]], [[EQ4]]
// CHECK-NEXT: [[R:%.*]] = or i1 [[AND1]], [[AND2]]
// CHECK-NEXT: ret i1 [[R]]
bool corresponding(int A::*m1, int B::*m2) {
  return __builtin_is_corresponding_member(m1, m2);
}

// ITANIUM-LABEL: define {{.*}} @_Z23corresponding_inheritedM1AiM1Di(
// MSABI-LABEL: define {{.*}} @"?corresponding_inherited@@
// CHECK: [[M1:%.*]] = load [[INT]]
// CHECK-NEXT: [[M2:%.*]] = load [[INT]]
// CHECK-NEXT: icmp eq [[INT]] [[M1]], 0
// CHECK-NEXT: icmp eq [[INT]] [[M2]], 0
// CHECK-NEXT: and i1
// CHECK-NEXT: icmp eq [[INT]] [[M1]], 4
// CHECK-NEXT: icmp eq [[INT]] [[M2]], 4
// CHECK-NEXT: and i1
// CHECK-NEXT: [[R:%.*]] = or i1
// CHECK-NEXT: ret i1 [[R]]
bool corresponding_inherited(int A::*m1, int D::*m2) {
  return __builtin_is_corresponding_member(m1, m2);
}

// Anon::a and Anon::b are members of an anonymous struct at offset 4.
// ITANIUM-LABEL: define {{.*}} @_Z23corresponding_anonymousM4AnoniS0_(
// MSABI-LABEL: define {{.*}} @"?corresponding_anonymous@@
// CHECK: [[M1:%.*]] = load [[INT]]
// CHECK-NEXT: [[M2:%.*]] = load [[INT]]
// CHECK-NEXT: icmp eq [[INT]] [[M1]], 0
// CHECK-NEXT: icmp eq [[INT]] [[M2]], 0
// CHECK-NEXT: and i1
// CHECK-NEXT: icmp eq [[INT]] [[M1]], 4
// CHECK-NEXT: icmp eq [[INT]] [[M2]], 4
// CHECK-NEXT: and i1
// CHECK-NEXT: or i1
// CHECK-NEXT: icmp eq [[INT]] [[M1]], 8
// CHECK-NEXT: icmp eq [[INT]] [[M2]], 8
// CHECK-NEXT: and i1
// CHECK-NEXT: [[R:%.*]] = or i1
// CHECK-NEXT: ret i1 [[R]]
bool corresponding_anonymous(int Anon::*m1, int Anon::*m2) {
  return __builtin_is_corresponding_member(m1, m2);
}

// ITANIUM-LABEL: define {{.*}} @_Z9constantsv(
// MSABI-LABEL: define {{.*}} @"?constants@@
// CHECK-NOT: icmp
// CHECK: ret i1 true
bool constants() {
  return __builtin_is_pointer_interconvertible_with_class(&A::x) &&
         !__builtin_is_corresponding_member(&A::x, &B::q);
}

#ifdef VIRTUAL_MODEL
// A class with the virtual inheritance model has three-field pointers to data
// members; the comparison is the ABI's.
#pragma pointers_to_members(full_generality, virtual_inheritance)
struct Virt { int a; int b; };

// VIRTUAL-LABEL: define {{.*}} @"?interconvertible_virtual_model@@
// VIRTUAL: [[M:%.*]] = load { i32, i32, i32 }, ptr %m.addr
// VIRTUAL: [[F0:%.*]] = extractvalue { i32, i32, i32 } [[M]], 0
// VIRTUAL-NEXT: icmp eq i32 [[F0]], 0
// VIRTUAL-NEXT: [[F1:%.*]] = extractvalue { i32, i32, i32 } [[M]], 1
// VIRTUAL-NEXT: icmp eq i32 [[F1]], 0
// VIRTUAL-NEXT: [[F2:%.*]] = extractvalue { i32, i32, i32 } [[M]], 2
// VIRTUAL-NEXT: icmp eq i32 [[F2]], 0
// VIRTUAL-NOT: extractvalue
// VIRTUAL: ret i1
bool interconvertible_virtual_model(int Virt::*m) {
  return __builtin_is_pointer_interconvertible_with_class(m);
}
#endif
