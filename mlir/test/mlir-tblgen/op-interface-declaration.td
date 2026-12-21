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

// The interface wrapper declares the method for an out-of-line definition.
// DECL-LABEL: class TestInterfaceDeclaration : public
// DECL:        int declaredMethod();
// DECL-NEXT:   int generatedMethod();

// The trait provides a default implementation for concrete operations.
// DECL-LABEL: struct TestInterfaceDeclarationTrait : public
// DECL-NEXT:   int declaredMethod() {
// DECL-NEXT:     return 42;
// DECL-NEXT:   }

// The model dispatches to the method on the concrete operation.
// DECL:      int detail::TestInterfaceDeclarationInterfaceTraits::Model<ConcreteOp>::declaredMethod(
// DECL-NEXT:   return (llvm::cast<ConcreteOp>(tablegen_opaque_val)).declaredMethod();
// DECL-NEXT: }

// Only the ordinary method gets a generated definition on the base interface.
// DEF-NOT: TestInterfaceDeclaration::declaredMethod
// DEF: int TestInterfaceDeclaration::generatedMethod() {
// DEF-NEXT: return getImpl()->generatedMethod(getImpl(), getOperation());
// DEF-NEXT: }
// DEF-NOT: TestInterfaceDeclaration::declaredMethod

// The derived interface forwards to the base interface's out-of-line method.
// DEF: int TestInterfaceDerived::declaredMethod() {
// DEF-NEXT: return static_cast<TestInterfaceDeclaration>(*this).declaredMethod();
// DEF-NEXT: }
// DEF-NOT: TestInterfaceDeclaration::declaredMethod
