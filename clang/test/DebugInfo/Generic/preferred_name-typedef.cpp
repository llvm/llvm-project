// RUN: %clang_cc1 -triple x86_64-unk-unk -o - -emit-llvm -debug-info-kind=standalone -debugger-tuning=lldb %s | FileCheck %s
// RUN: %clang_cc1 -triple x86_64-unk-unk -o - -emit-llvm -debug-info-kind=standalone -debugger-tuning=gdb %s | FileCheck %s --check-prefix=GDB

// With LLDB tuning a class is described by its preferred name. Each typedef is
// still described only once, whether it is emitted before or after the class,
// however the preferred_name argument and later uses of the typedef are
// spelled, and when it is part of a chain of typedefs.

template <typename T> struct Foo;
typedef Foo<char> Bar;
template <typename T> struct [[clang::preferred_name(Bar)]] Foo {};

namespace ns {
template <typename T> struct Baz;
typedef Baz<char> Qux;
template <typename T> struct [[clang::preferred_name(Qux)]] Baz {};
} // namespace ns

template <typename T> struct UFoo;
namespace un {
typedef UFoo<char> UBar;
} // namespace un
using un::UBar;
template <typename T> struct [[clang::preferred_name(UBar)]] UFoo {};

template <typename T> struct TFoo;
typedef TFoo<char> TBar;
template <typename T> struct [[clang::preferred_name(__typeof__(TBar))]] TFoo {};

template <typename T> struct CFoo;
typedef CFoo<int> CBase;
typedef CBase CTmp;
typedef CTmp CName;
template <typename T> struct [[clang::preferred_name(CName)]] CFoo {};

// The typedef is emitted before the class.
Bar b;

// The class is emitted first, then the typedef with a qualified spelling.
ns::Baz<char> baz;
ns::Qux qux;

// The preferred_name argument names the typedef through a using-declaration
// and through __typeof__.
UBar ub;
TBar tb;

// The preferred name is the end of a chain of typedefs.
CName cn;
CBase cb;

// CHECK-DAG: !DIGlobalVariable(name: "b", {{.*}}type: ![[BAR:[0-9]+]]
// CHECK-DAG: ![[BAR]] = !DIDerivedType(tag: DW_TAG_typedef, name: "Bar", {{.*}}baseType: ![[FOO:[0-9]+]])
// CHECK-DAG: ![[FOO]] = distinct !DICompositeType(tag: DW_TAG_structure_type, name: "Foo<char>"

// CHECK-DAG: !DIGlobalVariable(name: "baz", {{.*}}type: ![[QUX:[0-9]+]]
// CHECK-DAG: !DIGlobalVariable(name: "qux", {{.*}}type: ![[QUX]]
// CHECK-DAG: ![[QUX]] = !DIDerivedType(tag: DW_TAG_typedef, name: "Qux", {{.*}}baseType: ![[BAZ:[0-9]+]])
// CHECK-DAG: ![[BAZ]] = distinct !DICompositeType(tag: DW_TAG_structure_type, name: "Baz<char>"

// CHECK-DAG: !DIGlobalVariable(name: "ub", {{.*}}type: ![[UBAR:[0-9]+]]
// CHECK-DAG: ![[UBAR]] = !DIDerivedType(tag: DW_TAG_typedef, name: "UBar", {{.*}}baseType: ![[UFOO:[0-9]+]])
// CHECK-DAG: ![[UFOO]] = distinct !DICompositeType(tag: DW_TAG_structure_type, name: "UFoo<char>"

// CHECK-DAG: !DIGlobalVariable(name: "tb", {{.*}}type: ![[TBAR:[0-9]+]]
// CHECK-DAG: ![[TBAR]] = !DIDerivedType(tag: DW_TAG_typedef, name: "TBar", {{.*}}baseType: ![[TFOO:[0-9]+]])
// CHECK-DAG: ![[TFOO]] = distinct !DICompositeType(tag: DW_TAG_structure_type, name: "TFoo<char>"

// CHECK-DAG: !DIGlobalVariable(name: "cn", {{.*}}type: ![[CNAME:[0-9]+]]
// CHECK-DAG: !DIGlobalVariable(name: "cb", {{.*}}type: ![[CBASE:[0-9]+]]
// CHECK-DAG: ![[CNAME]] = !DIDerivedType(tag: DW_TAG_typedef, name: "CName", {{.*}}baseType: ![[CTMP:[0-9]+]])
// CHECK-DAG: ![[CTMP]] = !DIDerivedType(tag: DW_TAG_typedef, name: "CTmp", {{.*}}baseType: ![[CBASE]])
// CHECK-DAG: ![[CBASE]] = !DIDerivedType(tag: DW_TAG_typedef, name: "CBase", {{.*}}baseType: ![[CFOO:[0-9]+]])
// CHECK-DAG: ![[CFOO]] = distinct !DICompositeType(tag: DW_TAG_structure_type, name: "CFoo<int>"

// Without LLDB tuning, classes are not described by their preferred names.
// GDB-DAG: !DIGlobalVariable(name: "ub", {{.*}}type: ![[UBAR:[0-9]+]]
// GDB-DAG: ![[UBAR]] = !DIDerivedType(tag: DW_TAG_typedef, name: "UBar", {{.*}}baseType: ![[UFOO:[0-9]+]])
// GDB-DAG: ![[UFOO]] = distinct !DICompositeType(tag: DW_TAG_structure_type, name: "UFoo<char>"
// GDB-DAG: !DIGlobalVariable(name: "tb", {{.*}}type: ![[TBAR:[0-9]+]]
// GDB-DAG: ![[TBAR]] = !DIDerivedType(tag: DW_TAG_typedef, name: "TBar", {{.*}}baseType: ![[TFOO:[0-9]+]])
// GDB-DAG: ![[TFOO]] = distinct !DICompositeType(tag: DW_TAG_structure_type, name: "TFoo<char>"
