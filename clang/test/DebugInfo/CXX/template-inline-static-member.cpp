// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -std=c++17 \
// RUN:   -debug-info-kind=limited -emit-llvm -o - %s | FileCheck %s
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -std=c++14 \
// RUN:   -debug-info-kind=limited -gcodeview -emit-llvm -o - %s | FileCheck %s

// A constexpr static data member is implicitly inline in C++17, and in the
// Microsoft ABI. The initializer of an inline static data member of a class
// template is only instantiated if the member is used, so for the unused
// members below the constant value can only come from the template.

// Neither the initializer nor the type is dependent: the value is the same in
// every instantiation.
template <typename T> struct NonDep {
  static constexpr int ival = 2;
  static constexpr double dval = 0.5;
  static constexpr int arr[3] = {1, 2, 3};
};
NonDep<int> non_dep;
// CHECK-DAG: !DIDerivedType(tag: DW_TAG_member, name: "ival",{{.*}} flags: DIFlagStaticMember, extraData: i32 2)
// CHECK-DAG: !DIDerivedType(tag: DW_TAG_member, name: "dval",{{.*}} flags: DIFlagStaticMember, extraData: double 5.000000e-01)
// CHECK-DAG: !DIDerivedType(tag: DW_TAG_member, name: "arr",{{.*}} flags: DIFlagStaticMember, extraData: [3 x i32] [i32 1, i32 2, i32 3])

// The initializer is value-dependent, so it can't be evaluated in the
// template. Evaluating it used to assert.
// FIXME: Emit the value.
template <int N> struct ValueDep {
  static constexpr int nval = N;
};
ValueDep<10> value_dep;
// CHECK-DAG: !DIDerivedType(tag: DW_TAG_member, name: "nval",{{.*}} flags: DIFlagStaticMember){{$}}

// The type is dependent, so in the template the initializer isn't converted
// to it: its value would be an int 1 for a double, and -1 not widened to 64
// bits. Don't emit these wrong values.
template <typename T> struct TypeDep {
  static constexpr T one = 1;
  static constexpr T neg = -1;
};
TypeDep<double> type_dep_double;
TypeDep<unsigned long long> type_dep_ull;
// CHECK-DAG: !DIDerivedType(tag: DW_TAG_member, name: "one",{{.*}} flags: DIFlagStaticMember){{$}}
// CHECK-DAG: !DIDerivedType(tag: DW_TAG_member, name: "one",{{.*}} flags: DIFlagStaticMember){{$}}
// CHECK-DAG: !DIDerivedType(tag: DW_TAG_member, name: "neg",{{.*}} flags: DIFlagStaticMember){{$}}
// CHECK-DAG: !DIDerivedType(tag: DW_TAG_member, name: "neg",{{.*}} flags: DIFlagStaticMember){{$}}

// The type is dependent and the initializer is a struct. Evaluating it in the
// template used to assert, because its type isn't a record type there.
struct Rec {
  int x;
};
template <typename T> struct RecDep {
  static constexpr T rec = Rec{3};
};
RecDep<Rec> rec_dep;
// CHECK-DAG: !DIDerivedType(tag: DW_TAG_member, name: "rec",{{.*}} flags: DIFlagStaticMember){{$}}

// An explicit specialization of the member has its own initializer. Don't use
// the one in the template, which would emit 1 instead of 5.
template <typename T> struct Spec {
  static constexpr int sval = 1;
};
template <> constexpr int Spec<int>::sval = 5;
Spec<int> spec;
// CHECK-DAG: !DIDerivedType(tag: DW_TAG_member, name: "sval",{{.*}} flags: DIFlagStaticMember){{$}}
