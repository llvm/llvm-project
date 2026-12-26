// With -fmodules-debuginfo, the PCH object owns the full debug type for Base.
// The PCH consumer uses only a forward declaration.

// RUN: rm -rf %t
// RUN: mkdir -p %t
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -fms-extensions -fmodules-debuginfo -x c++-header -building-pch-with-obj -emit-pch %s -o %t/novtable.pch
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -fms-extensions -debug-info-kind=constructor -emit-llvm -o - -x precompiled-header %t/novtable.pch | FileCheck %s --check-prefix=PCH
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -fms-extensions -debug-info-kind=limited -emit-llvm -o - -x precompiled-header %t/novtable.pch | FileCheck %s --check-prefix=PCH
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -fms-extensions -debug-info-kind=constructor -emit-llvm -o - -include-pch %t/novtable.pch %s | FileCheck %s --check-prefix=USE

#ifndef HEADER
#define HEADER

struct __declspec(novtable) Base {
  virtual void f() = 0;
  Base(int);
  int field;
};

#else

int useBase(Base &b) { return b.field; }

#endif

// PCH: distinct !DICompositeType(tag: DW_TAG_structure_type, name: "Base",{{.*}}elements:

// USE: !DICompositeType(tag: DW_TAG_structure_type, name: "Base",{{.*}}flags: DIFlagFwdDecl
