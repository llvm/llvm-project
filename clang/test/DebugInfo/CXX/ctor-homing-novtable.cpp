// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -fms-extensions -debug-info-kind=constructor -emit-llvm %s -o - | FileCheck %s

// NoVTable is not vtable-homed, so emit its definition with its constructor.
struct __declspec(novtable) NoVTable {
  virtual void f() = 0;
  NoVTable(int);
  int field;
};
NoVTable::NoVTable(int x) : field(x) {}
// CHECK-DAG: distinct !DICompositeType(tag: DW_TAG_structure_type, name: "NoVTable",{{.*}}elements:{{.*}}identifier: ".?AUNoVTable@@")

// Dynamic classes without novtable are still vtable-homed: the vftable is not
// emitted in this TU, so only a declaration is emitted.
struct WithVTable {
  virtual void g();
  WithVTable(int);
  int field;
};
int useWithVTable(WithVTable &v) { return v.field; }
// CHECK-DAG: !DICompositeType(tag: DW_TAG_structure_type, name: "WithVTable",{{.*}}flags: DIFlagFwdDecl{{.*}}identifier: ".?AUWithVTable@@")
