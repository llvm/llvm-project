// RUN: mlir-tblgen -gen-pass-decls -name=Test -I %S/../../include %s | FileCheck %s
// RUN: mlir-tblgen -gen-pass-capi-impl -prefix=Test -I %S/../../include %s | FileCheck %s --check-prefix=CAPI
// RUN: mlir-tblgen -gen-pass-decls -name=Test -I %S/../../include -DMIXED %s | FileCheck %s --check-prefix=MIXED
// RUN: mlir-tblgen -gen-pass-capi-impl -prefix=Test -I %S/../../include -DMIXED %s | FileCheck %s --check-prefix=MIXED-CAPI
// RUN: mlir-tblgen -gen-pass-decls -name=Test -I %S/../../include -DPREFIX %s | FileCheck %s --check-prefix=PREFIX
// RUN: mlir-tblgen -gen-pass-capi-impl -prefix=Test -I %S/../../include -DPREFIX %s | FileCheck %s --check-prefix=PREFIX-CAPI

include "mlir/Pass/PassBase.td"

def TestPassA : Pass<"test-pass-a"> {
  let cppNamespace = "::mlir::test";
  let options = [
    Option<"option", "option", "int", "0", "An option">
  ];
}

def TestPassB : Pass<"test-pass-b"> {
#ifdef MIXED
  let cppNamespace = "other";
#else
#ifdef PREFIX
  let cppNamespace = "mlir::test::nested";
#else
  let cppNamespace = "mlir::test";
#endif
#endif
}

#ifdef MIXED
def TestPassC : Pass<"test-pass-c">;
#endif

#ifdef PREFIX
def TestPassC : Pass<"test-pass-c"> {
  let cppNamespace = "mlir::testing";
}
#endif

// The namespace is opened inside of each macro guard.

// CHECK-LABEL: #ifdef GEN_PASS_DECL_TESTPASSA
// CHECK-NEXT:  #undef GEN_PASS_DECL_TESTPASSA
// CHECK-EMPTY:
// CHECK-NEXT:  namespace mlir::test {
// CHECK:       struct TestPassAOptions {
// CHECK:       std::unique_ptr<::mlir::Pass> createTestPassA();
// CHECK-NEXT:  std::unique_ptr<::mlir::Pass> createTestPassA(TestPassAOptions options);
// CHECK-EMPTY:
// CHECK-NEXT:  } // namespace mlir::test
// CHECK-EMPTY:
// CHECK-NEXT:  #endif // GEN_PASS_DECL_TESTPASSA

// CHECK-LABEL: #ifdef GEN_PASS_DEF_TESTPASSA
// CHECK-NEXT:  #undef GEN_PASS_DEF_TESTPASSA
// CHECK-EMPTY:
// CHECK-NEXT:  namespace mlir::test {
// CHECK:       namespace impl {
// CHECK:       class TestPassABase
// CHECK:       } // namespace impl
// CHECK:       std::unique_ptr<::mlir::Pass> createTestPassA() {
// CHECK:       } // namespace mlir::test
// CHECK-EMPTY:
// CHECK-NEXT:  #endif // GEN_PASS_DEF_TESTPASSA

// CHECK-LABEL: #ifdef GEN_PASS_REGISTRATION_TESTPASSA
// CHECK-NEXT:  #undef GEN_PASS_REGISTRATION_TESTPASSA
// CHECK-EMPTY:
// CHECK-NEXT:  namespace mlir::test {
// CHECK:       inline void registerTestPassA() {
// CHECK:       } // namespace mlir::test
// CHECK-EMPTY:
// CHECK-NEXT:  #endif // GEN_PASS_REGISTRATION_TESTPASSA

// All passes share a namespace, so the group registration is placed in it.

// CHECK-LABEL: #endif // GEN_PASS_REGISTRATION_TESTPASSB
// CHECK-EMPTY:
// CHECK-NEXT:  #ifdef GEN_PASS_REGISTRATION{{$}}
// CHECK-NEXT:  #undef GEN_PASS_REGISTRATION{{$}}
// CHECK-EMPTY:
// CHECK-NEXT:  namespace mlir::test {
// CHECK:       inline void registerTestPasses() {
// CHECK-NEXT:    registerTestPassA();
// CHECK-NEXT:    registerTestPassB();
// CHECK-NEXT:  }
// CHECK-EMPTY:
// CHECK-NEXT:  } // namespace mlir::test
// CHECK-EMPTY:
// CHECK-NEXT:  #endif // GEN_PASS_REGISTRATION{{$}}

// CAPI:      void mlirRegisterTestPasses(void) {
// CAPI-NEXT:   ::mlir::test::registerTestPasses();
// CAPI:      MlirPass mlirCreateTestTestPassA(void) {
// CAPI-NEXT:   return wrap(::mlir::test::createTestPassA().release());
// CAPI:      void mlirRegisterTestTestPassA(void) {
// CAPI-NEXT:   ::mlir::test::registerTestPassA();

// Passes without a namespace stay in the scope of the include site.

// MIXED-LABEL: #ifdef GEN_PASS_DECL_TESTPASSC
// MIXED-NEXT:  #undef GEN_PASS_DECL_TESTPASSC
// MIXED-EMPTY:
// MIXED-NEXT:  std::unique_ptr<::mlir::Pass> createTestPassC();
// MIXED-EMPTY:
// MIXED-NEXT:  #endif // GEN_PASS_DECL_TESTPASSC

// The namespaces of the passes have no common prefix, so the group registration
// is placed in the scope of the include site and refers to the passes by
// qualified name.

// MIXED-LABEL: #endif // GEN_PASS_REGISTRATION_TESTPASSC
// MIXED-EMPTY:
// MIXED-NEXT:  #ifdef GEN_PASS_REGISTRATION{{$}}
// MIXED-NEXT:  #undef GEN_PASS_REGISTRATION{{$}}
// MIXED-EMPTY:
// MIXED-EMPTY:
// MIXED-NEXT:  //===
// MIXED-NEXT:  // Test Registration
// MIXED-NEXT:  //===
// MIXED-EMPTY:
// MIXED-NEXT:  inline void registerTestPasses() {
// MIXED-NEXT:    ::mlir::test::registerTestPassA();
// MIXED-NEXT:    ::other::registerTestPassB();
// MIXED-NEXT:    registerTestPassC();
// MIXED-NEXT:  }
// MIXED-EMPTY:
// MIXED-NEXT:  #endif // GEN_PASS_REGISTRATION{{$}}

// MIXED-CAPI:      void mlirRegisterTestPasses(void) {
// MIXED-CAPI-NEXT:   registerTestPasses();
// MIXED-CAPI:      MlirPass mlirCreateTestTestPassB(void) {
// MIXED-CAPI-NEXT:   return wrap(::other::createTestPassB().release());
// MIXED-CAPI:      void mlirRegisterTestTestPassB(void) {
// MIXED-CAPI-NEXT:   ::other::registerTestPassB();
// MIXED-CAPI:      MlirPass mlirCreateTestTestPassC(void) {
// MIXED-CAPI-NEXT:   return wrap(createTestPassC().release());
// MIXED-CAPI:      void mlirRegisterTestTestPassC(void) {
// MIXED-CAPI-NEXT:   registerTestPassC();

// The group registration is placed in the longest common prefix of the
// namespaces of the passes, which only consists of whole namespaces.

// PREFIX-LABEL: #endif // GEN_PASS_REGISTRATION_TESTPASSC
// PREFIX-EMPTY:
// PREFIX-NEXT:  #ifdef GEN_PASS_REGISTRATION{{$}}
// PREFIX-NEXT:  #undef GEN_PASS_REGISTRATION{{$}}
// PREFIX-EMPTY:
// PREFIX-NEXT:  namespace mlir {
// PREFIX:       inline void registerTestPasses() {
// PREFIX-NEXT:    ::mlir::test::registerTestPassA();
// PREFIX-NEXT:    ::mlir::test::nested::registerTestPassB();
// PREFIX-NEXT:    ::mlir::testing::registerTestPassC();
// PREFIX-NEXT:  }
// PREFIX-EMPTY:
// PREFIX-NEXT:  } // namespace mlir

// PREFIX-CAPI:      void mlirRegisterTestPasses(void) {
// PREFIX-CAPI-NEXT:   ::mlir::registerTestPasses();
