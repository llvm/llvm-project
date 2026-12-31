// Check that the object file built for a chained PCH with
// -building-pch-with-obj only contains the code and debug info for the
// declarations in that PCH, and not those of the PCH it is chained on, which
// are provided by the parent PCH's own object file.

// RUN: rm -rf %t
// RUN: split-file %s %t

// RUN: %clang_cc1 -triple x86_64-linux-gnu -fmodules-codegen -fmodules-debuginfo \
// RUN:   -building-pch-with-obj -x c++-header -emit-pch %t/parent.h -o %t/parent.pch
// RUN: %clang_cc1 -triple x86_64-linux-gnu -fmodules-codegen -fmodules-debuginfo \
// RUN:   -building-pch-with-obj -include-pch %t/parent.pch -x c++-header -emit-pch \
// RUN:   %t/child.h -o %t/child.pch

// The parent PCH's object file provides the parent's declarations.
// RUN: %clang_cc1 -triple x86_64-linux-gnu -debug-info-kind=limited -emit-llvm \
// RUN:   -building-pch-with-obj -include-pch %t/parent.pch %t/empty.cpp -o - \
// RUN:   | FileCheck %s --check-prefix=PARENT

// The child PCH's object file provides only the child's declarations.
// RUN: %clang_cc1 -triple x86_64-linux-gnu -debug-info-kind=limited -emit-llvm \
// RUN:   -building-pch-with-obj -include-pch %t/child.pch %t/empty.cpp -o - \
// RUN:   | FileCheck %s --check-prefix=CHILD

// Same when the object file is built by compiling the child PCH itself. Here
// -building-pch-with-obj is in effect because it is part of the language
// options stored in the PCH.
// RUN: %clang_cc1 -triple x86_64-linux-gnu -debug-info-kind=limited -emit-llvm \
// RUN:   -x precompiled-header %t/child.pch -o - \
// RUN:   | FileCheck %s --check-prefix=CHILD

// A user of the child PCH relies on both objects.
// RUN: %clang_cc1 -triple x86_64-linux-gnu -debug-info-kind=limited -emit-llvm \
// RUN:   -include-pch %t/child.pch %t/use.cpp -o - \
// RUN:   | FileCheck %s --check-prefix=USE

// PARENT-DAG: define weak_odr {{.*}}@_Z8parentFn10ParentType(
// PARENT-DAG: define weak_odr {{.*}}@_ZNK10ParentType3getEv(
// PARENT-DAG: distinct !DICompositeType(tag: DW_TAG_structure_type, name: "ParentType"

// CHILD-NOT: define {{.*}}ParentType
// CHILD:     define weak_odr {{.*}}@_ZNK9ChildType3getEv(
// CHILD-NOT: define {{.*}}ParentType
// CHILD:     declare {{.*}}@_ZNK10ParentType3getEv(
// CHILD-NOT: define {{.*}}ParentType
// CHILD-DAG: distinct !DICompositeType(tag: DW_TAG_structure_type, name: "ChildType"
// CHILD-DAG: !DICompositeType(tag: DW_TAG_structure_type, name: "ParentType", {{.*}}flags: DIFlagFwdDecl

// use.cpp relies on the PCH objects: it does not define the functions homed in
// the PCHs (matched by their mangled names), and its debug info only declares
// their types.
// USE-NOT: define {{.*}}ParentType
// USE-NOT: define {{.*}}@_ZNK9ChildType3getEv(
// USE-DAG: !DICompositeType(tag: DW_TAG_structure_type, name: "ParentType", {{.*}}flags: DIFlagFwdDecl
// USE-DAG: !DICompositeType(tag: DW_TAG_structure_type, name: "ChildType", {{.*}}flags: DIFlagFwdDecl

//--- parent.h
struct ParentType {
  int p;
  int get() const { return p; }
};
inline int parentFn(ParentType t) { return t.get() + 1; }

//--- child.h
struct ChildType {
  ParentType p;
  int get() const { return p.get() * 2; }
};

//--- empty.cpp

//--- use.cpp
int use(ChildType c) {
  ParentType p = c.p;
  return c.get() + parentFn(p);
}
