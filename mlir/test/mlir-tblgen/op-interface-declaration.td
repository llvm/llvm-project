// RUN: mlir-tblgen -gen-op-interface-decls -I %S/../../include %s | FileCheck %s --check-prefix=DECL
// RUN: mlir-tblgen -gen-op-interface-defs -I %S/../../include %s | FileCheck %s --check-prefix=DEF

include "mlir/IR/OpBase.td"

def DeclaredMethod : InterfaceMethodDeclaration<"", "int", "declaredMethod"> {
  let defaultBody = [{ return 42; }];
}

def TestInterfaceDeclaration : OpInterface<"TestInterfaceDeclaration"> {
  let methods = [DeclaredMethod, InterfaceMethod<"", "int", "generatedMethod">];
}

def TestInterfaceDerived
    : OpInterface<"TestInterfaceDerived", [TestInterfaceDeclaration]>;

// DECL: int declaredMethod();
// DECL: int declaredMethod() {
// DECL: return 42;
// DECL: Model<ConcreteOp>::declaredMethod(
// DECL: .declaredMethod();
// DEF-NOT: TestInterfaceDeclaration::declaredMethod
// DEF: int TestInterfaceDeclaration::generatedMethod() {
// DEF-NOT: TestInterfaceDeclaration::declaredMethod

// DEF: int TestInterfaceDerived::declaredMethod() {
// DEF-NEXT: return static_cast<TestInterfaceDeclaration>(*this).declaredMethod();
