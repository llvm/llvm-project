// Check that with -fmodules-debuginfo the PCH object contains the definitions
// of dynamic __declspec(novtable) classes. PCH users defer all PCH types to the
// PCH object, and novtable classes never have their own vftable emitted, so
// nothing else would ever emit them.

// RUN: rm -rf %t
// RUN: mkdir -p %t
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -fms-extensions -fmodules-debuginfo -x c++-header -building-pch-with-obj -emit-pch %s -o %t/novtable.pch
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -fms-extensions -debug-info-kind=constructor -emit-llvm -o - -x precompiled-header %t/novtable.pch | FileCheck %s --check-prefix=PCH
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -fms-extensions -debug-info-kind=limited -emit-llvm -o - -x precompiled-header %t/novtable.pch | FileCheck %s --check-prefix=PCH
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -fms-extensions -debug-info-kind=constructor -emit-llvm -o - -include-pch %t/novtable.pch %s | FileCheck %s --check-prefix=USE

#ifndef HEADER
#define HEADER

struct __declspec(novtable) IFoo {
  virtual void f() = 0;
  int x;
};

struct __declspec(novtable) Base : IFoo {
  Base(int);
  int field;
};

#else

int useFoo(IFoo &foo) { return foo.x; }
int useBase(Base &b) { return b.field; }

#endif

// PCH-DAG: distinct !DICompositeType(tag: DW_TAG_structure_type, name: "IFoo",{{.*}}elements:
// PCH-DAG: distinct !DICompositeType(tag: DW_TAG_structure_type, name: "Base",{{.*}}elements:

// USE-DAG: !DICompositeType(tag: DW_TAG_structure_type, name: "IFoo",{{.*}}flags: DIFlagFwdDecl
// USE-DAG: !DICompositeType(tag: DW_TAG_structure_type, name: "Base",{{.*}}flags: DIFlagFwdDecl
