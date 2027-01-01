// RUN: %clang_cc1 -std=c++23 %s -emit-llvm -O1 -o - -triple x86_64-linux-gnu | FileCheck %s --check-prefixes=CHECK,CHECK-ITANIUM
// RUN: %clang_cc1 -std=c++23 %s -emit-llvm -O1 -o - -triple x86_64-windows-msvc | FileCheck %s --check-prefixes=CHECK,CHECK-WINDOWS

// C++17 [over.match.oper]p2 sequences an overloaded operator's operands in the
// order prescribed for the built-in operator. Both the subscript and the call
// operator evaluate the left operand first, so the object argument must be
// read before the index/argument is evaluated.

struct Obj {
  unsigned long long a, b, c, d;
  int operator[](this Obj self, int i);
  int operator()(this Obj self, int i);
  int operator()(this Obj self, int i, int j);
};

int bump(Obj *p);
int idx();
extern Obj go;

// CHECK-LABEL: define {{.*}}@{{.*}}subscript{{.*}}(
int subscript() { return go[bump(&go)]; }
// CHECK: call void @llvm.memcpy.p0.p0.i64(ptr {{.*}}, ptr {{.*}}@{{.*}}go{{.*}}, i64 32,
// CHECK: call {{.*}}@{{.*}}bump{{.*}}(
// CHECK: call {{.*}}@{{.*}}({{.*}}, i32 {{.*}})

// CHECK-LABEL: define {{.*}}@{{.*}}call_op{{.*}}(
int call_op() { return go(bump(&go)); }
// CHECK: call void @llvm.memcpy.p0.p0.i64(ptr {{.*}}, ptr {{.*}}@{{.*}}go{{.*}}, i64 32,
// CHECK: call {{.*}}@{{.*}}bump{{.*}}(
// CHECK: call {{.*}}@{{.*}}({{.*}}, i32 {{.*}})

// The arguments after the first are only required to be evaluated after it;
// they stay in the ABI's order.
// CHECK-LABEL: define {{.*}}@{{.*}}call_op_two_args{{.*}}(
int call_op_two_args() { return go(idx(), bump(&go)); }
// CHECK: call void @llvm.memcpy.p0.p0.i64(ptr {{.*}}, ptr {{.*}}@{{.*}}go{{.*}}, i64 32,
// CHECK-ITANIUM: call {{.*}}@{{.*}}idx{{.*}}(
// CHECK-ITANIUM: call {{.*}}@{{.*}}bump{{.*}}(
// CHECK-WINDOWS: call {{.*}}@{{.*}}bump{{.*}}(
// CHECK-WINDOWS: call {{.*}}@{{.*}}idx{{.*}}(
// CHECK: call {{.*}}@{{.*}}({{.*}}, i32 {{.*}}, i32 {{.*}})
