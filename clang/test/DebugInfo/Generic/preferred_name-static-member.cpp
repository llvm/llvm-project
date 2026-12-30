// RUN: %clang_cc1 -triple x86_64-unk-unk -std=c++20 -emit-llvm -debug-info-kind=limited -dwarf-version=5 -debugger-tuning=lldb -o %t.lldb.ll %s
// RUN: FileCheck %s --input-file=%t.lldb.ll
// RUN: FileCheck %s --input-file=%t.lldb.ll --check-prefix=COUNT
// RUN: %clang_cc1 -triple x86_64-unk-unk -std=c++20 -emit-llvm -debug-info-kind=limited -dwarf-version=5 -debugger-tuning=gdb -o %t.gdb.ll %s
// RUN: FileCheck %s --input-file=%t.gdb.ll
// RUN: FileCheck %s --input-file=%t.gdb.ll --check-prefix=COUNT
// RUN: %clang_cc1 -triple x86_64-windows -std=c++20 -emit-llvm -debug-info-kind=limited -gcodeview -debugger-tuning=lldb -o /dev/null %s

// Check that the declaration of a static data member is always a member of the
// record, even when the preferred name of the record is used to describe it.

template <class T> struct Explicit;
using ExplicitInt = Explicit<int>;
template <class T> struct [[clang::preferred_name(ExplicitInt)]] Explicit {
  static int s1;
};
template <> int Explicit<int>::s1 = 1;

template <class T> struct Inline;
template <class T> using InlineAlias = Inline<T>;
template <class T>
struct [[clang::preferred_name(InlineAlias<int>)]] Inline {
  static inline int s2 = 2;
};
int *p2 = &Inline<int>::s2;

template <class T> struct VarTemplate;
using VarTemplateInt = VarTemplate<int>;
template <class T>
struct [[clang::preferred_name(VarTemplateInt)]] VarTemplate {
  template <class U> static inline U s3 = 3;
};
int *p3 = &VarTemplate<int>::s3<int>;

// CHECK-DAG: !DIGlobalVariable(name: "s1", {{.*}}isDefinition: true, declaration: ![[S1:[0-9]+]]
// CHECK-DAG: ![[S1]] = !DIDerivedType(tag: DW_TAG_variable, name: "s1", scope: ![[EXPLICIT:[0-9]+]],
// CHECK-DAG: ![[EXPLICIT]] = distinct !DICompositeType(tag: DW_TAG_structure_type, name: "Explicit<int>"

// CHECK-DAG: !DIGlobalVariable(name: "s2", {{.*}}isDefinition: true, declaration: ![[S2:[0-9]+]]
// CHECK-DAG: ![[S2]] = !DIDerivedType(tag: DW_TAG_variable, name: "s2", scope: ![[INLINE:[0-9]+]],
// CHECK-DAG: ![[INLINE]] = distinct !DICompositeType(tag: DW_TAG_structure_type, name: "Inline<int>"

// CHECK-DAG: !DIGlobalVariable(name: "s3", {{.*}}isDefinition: true, declaration: ![[S3:[0-9]+]]
// CHECK-DAG: ![[S3]] = !DIDerivedType(tag: DW_TAG_variable, name: "s3", scope: ![[VARTEMPLATE:[0-9]+]],
// CHECK-DAG: ![[VARTEMPLATE]] = distinct !DICompositeType(tag: DW_TAG_structure_type, name: "VarTemplate<int>"

// There is only one declaration for each of the members.
// COUNT-COUNT-3: !DIDerivedType(tag: DW_TAG_variable,
// COUNT-NOT:     !DIDerivedType(tag: DW_TAG_variable,
