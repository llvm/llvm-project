// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -fms-extensions -debug-info-kind=constructor -emit-llvm %s -o - | FileCheck %s --check-prefixes=CHECK,CTOR
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -fms-extensions -debug-info-kind=limited -emit-llvm %s -o - | FileCheck %s --check-prefixes=CHECK,LIMITED

// Dynamic classes marked __declspec(novtable) never have their own vftable
// emitted, so they are not vtable-homed. In constructor homing mode they must
// therefore be homed with their constructor, otherwise no object file ever
// contains their definition.

struct __declspec(novtable) I { virtual void f() = 0; };

// User-declared constructor emitted in this TU.
struct __declspec(novtable) B : I {
  B(int);
  int field;
};
B::B(int x) : field(x) {}
struct D final : B {
  D(int x) : B(x) {}
  void f() override {}
};
I *makeD(int x) { return new D(x); }
// CHECK-DAG: distinct !DICompositeType(tag: DW_TAG_structure_type, name: "B",{{.*}}elements:{{.*}}identifier: ".?AUB@@")

// Implicit default constructor emitted in this TU.
struct __declspec(novtable) C : I {
  int field;
};
struct DC final : C {
  void f() override {}
};
I *makeDC() { return new DC(); }
// CHECK-DAG: distinct !DICompositeType(tag: DW_TAG_structure_type, name: "C",{{.*}}elements:{{.*}}identifier: ".?AUC@@")

// The constructor is not emitted in this TU, so constructor homing still
// omits the definition here.
struct __declspec(novtable) E : I {
  E();
  int field;
};
int useE(E &e) { return e.field; }
// CTOR-DAG: !DICompositeType(tag: DW_TAG_structure_type, name: "E",{{.*}}flags: DIFlagFwdDecl{{.*}}identifier: ".?AUE@@")
// LIMITED-DAG: distinct !DICompositeType(tag: DW_TAG_structure_type, name: "E",{{.*}}elements:{{.*}}identifier: ".?AUE@@")

// Dynamic classes without novtable are still vtable-homed: the vftable is not
// emitted in this TU, so only a declaration is emitted.
struct V {
  virtual void g();
  V(int);
  int field;
};
int useV(V &v) { return v.field; }
// CHECK-DAG: !DICompositeType(tag: DW_TAG_structure_type, name: "V",{{.*}}flags: DIFlagFwdDecl{{.*}}identifier: ".?AUV@@")
