// RUN: %clang_cc1 -std=c++26 -freflection -ast-dump %s | FileCheck %s
// RUN: %clang_cc1 -std=c++26 -freflection -ast-print %s | FileCheck %s --check-prefix=PRINT

using info = decltype(^^int);

using IntAlias = [:^^int:];
// CHECK:      TypeAliasDecl {{.*}} IntAlias 'typename [: ^^int :]':'int'
// CHECK-NEXT: `-SpliceType {{.*}} 'typename [: ^^int :]' sugar
// CHECK-NEXT:   |-CXXReflectExpr {{.*}} 'std::meta::info'
// CHECK-NEXT:   `-BuiltinType {{.*}} 'int'
// PRINT: using IntAlias = typename [: ^^int :];

template <info R> using X = [:R:];
// CHECK:      TypeAliasDecl {{.*}} X 'typename [: R :]'
// CHECK-NEXT: `-SpliceType {{.*}} 'typename [: R :]' dependent
// CHECK:      DeclRefExpr {{.*}} NonTypeTemplateParm {{.*}} 'R'
// PRINT: template <info R> using X = typename [: R :];

using Y = const typename [:^^long:] *;
// PRINT: using Y = const typename [: ^^long :] *;

using U = int;
using V = [:^^U:];
// CHECK:      TypeAliasDecl {{.*}} V 'typename [: ^^U :]':'int'
// CHECK-NEXT: `-SpliceType {{.*}} 'typename [: ^^U :]' sugar
// CHECK-NEXT:   |-CXXReflectExpr {{.*}} 'std::meta::info'
// CHECK-NEXT:   `-TypedefType {{.*}} 'U' sugar
// PRINT: using V = typename [: ^^U :];

struct A {
  template <info R> operator typename [:R:]() const;
};

struct B {
  template <info S> operator typename [:S:]() const;
};
// CHECK:      CXXConversionDecl {{.*}} operator typename [: value-parameter-0-0 :] 'typename [: R :] () const'
// CHECK:      CXXConversionDecl {{.*}} operator typename [: value-parameter-0-0 :] 'typename [: S :] () const'
