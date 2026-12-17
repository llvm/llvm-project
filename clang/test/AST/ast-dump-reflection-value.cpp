// RUN: %clang_cc1 -triple x86_64-unknown-unknown -std=c++26 -freflection \
// RUN:            -ast-dump %s -ast-dump-filter Test | FileCheck %s
// RUN: %clang_cc1 -triple x86_64-unknown-unknown -std=c++26 -freflection -emit-pch -o %t %s
// RUN: %clang_cc1 -x c++ -triple x86_64-unknown-unknown -std=c++26 -freflection \
// RUN:            -include-pch %t -ast-dump-all -ast-dump-filter Test /dev/null \
// RUN: | FileCheck %s

// Crashes on 32-bit Arm, disabled waiting on a fix.
// UNSUPPORTED: target=arm{{.*}}

template <decltype(^^int) R> consteval auto Test() { return R; }

constexpr auto x = Test<^^int>();
// CHECK:      FunctionDecl {{.*}} Test 'std::meta::info ()' implicit_instantiation
// CHECK-NEXT: TemplateArgument structural value '^^int'
// CHECK-NEXT: CompoundStmt
// CHECK-NEXT: ReturnStmt
// CHECK-NEXT: SubstNonTypeTemplateParmExpr {{.*}} 'std::meta::info'
// CHECK-NEXT: NonTypeTemplateParmDecl
// CHECK-NEXT: ConstantExpr {{.*}} 'std::meta::info'
// CHECK-NEXT: value: Reflection ^^int
// CHECK-NEXT: OpaqueValueExpr {{.*}} 'std::meta::info'

constexpr auto y = Test<decltype(^^int){}>();
// CHECK:      FunctionDecl {{.*}} Test 'std::meta::info ()' implicit_instantiation
// CHECK-NEXT: TemplateArgument structural value 'std::meta::info{}'
// CHECK-NEXT: CompoundStmt
// CHECK-NEXT: ReturnStmt
// CHECK-NEXT: SubstNonTypeTemplateParmExpr {{.*}} 'std::meta::info'
// CHECK-NEXT: NonTypeTemplateParmDecl
// CHECK-NEXT: ConstantExpr {{.*}} 'std::meta::info'
// CHECK-NEXT: value: Reflection std::meta::info{}
// CHECK-NEXT: OpaqueValueExpr {{.*}} 'std::meta::info'
