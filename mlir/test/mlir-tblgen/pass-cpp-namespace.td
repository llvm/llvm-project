// RUN: mlir-tblgen -gen-pass-decls -name=Test -I %S/../../include %s | FileCheck %s --check-prefixes=CHECK,SHARED
// RUN: mlir-tblgen -gen-pass-capi-impl -prefix=Test -I %S/../../include %s | FileCheck %s --check-prefixes=CAPI,SHARED-CAPI
// RUN: mlir-tblgen -gen-pass-decls -name=Test -I %S/../../include -DMIXED %s | FileCheck %s --check-prefixes=CHECK,MIXED
// RUN: mlir-tblgen -gen-pass-capi-impl -prefix=Test -I %S/../../include -DMIXED %s | FileCheck %s --check-prefixes=CAPI,MIXED-CAPI
// RUN: mlir-tblgen -gen-pass-decls -name=Test -I %S/../../include -DPREFIX %s | FileCheck %s --check-prefixes=CHECK,PREFIX
// RUN: mlir-tblgen -gen-pass-capi-impl -prefix=Test -I %S/../../include -DPREFIX %s | FileCheck %s --check-prefixes=CAPI,PREFIX-CAPI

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

// Passes without a namespace stay in the scope of the include site.

// MIXED-LABEL: #ifdef GEN_PASS_DECL_TESTPASSC
// MIXED-NEXT:  #undef GEN_PASS_DECL_TESTPASSC
// MIXED-EMPTY:
// MIXED-NEXT:  std::unique_ptr<::mlir::Pass> createTestPassC();
// MIXED-EMPTY:
// MIXED-NEXT:  #endif // GEN_PASS_DECL_TESTPASSC

// CHECK-LABEL: #ifdef GEN_PASS_REGISTRATION_TESTPASSA
// CHECK-NEXT:  #undef GEN_PASS_REGISTRATION_TESTPASSA
// CHECK-EMPTY:
// CHECK-NEXT:  namespace mlir::test {
// CHECK:       inline void registerTestPassA() {
// CHECK:       } // namespace mlir::test
// CHECK-EMPTY:
// CHECK-NEXT:  #endif // GEN_PASS_REGISTRATION_TESTPASSA

// All passes share a namespace, so the group registration is placed in it.

// SHARED-LABEL: #endif // GEN_PASS_REGISTRATION_TESTPASSB
// SHARED-EMPTY:
// SHARED-NEXT:  #ifdef GEN_PASS_REGISTRATION{{$}}
// SHARED-NEXT:  #undef GEN_PASS_REGISTRATION{{$}}
// SHARED-EMPTY:
// SHARED-NEXT:  namespace mlir::test {
// SHARED:       inline void registerTestPasses() {
// SHARED-NEXT:    registerTestPassA();
// SHARED-NEXT:    registerTestPassB();
// SHARED-NEXT:  }
// SHARED-EMPTY:
// SHARED-NEXT:  } // namespace mlir::test
// SHARED-EMPTY:
// SHARED-NEXT:  #endif // GEN_PASS_REGISTRATION{{$}}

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

// The C API calls the group registration in the namespace it was placed in and
// the passes by their qualified name.

// SHARED-CAPI:      void mlirRegisterTestPasses(void) {
// SHARED-CAPI-NEXT:   ::mlir::test::registerTestPasses();
// MIXED-CAPI:       void mlirRegisterTestPasses(void) {
// MIXED-CAPI-NEXT:    registerTestPasses();
// PREFIX-CAPI:      void mlirRegisterTestPasses(void) {
// PREFIX-CAPI-NEXT:   ::mlir::registerTestPasses();

// CAPI:             MlirPass mlirCreateTestTestPassA(void) {
// CAPI-NEXT:          return wrap(::mlir::test::createTestPassA().release());
// CAPI:             void mlirRegisterTestTestPassA(void) {
// CAPI-NEXT:          ::mlir::test::registerTestPassA();

// MIXED-CAPI:       MlirPass mlirCreateTestTestPassB(void) {
// MIXED-CAPI-NEXT:    return wrap(::other::createTestPassB().release());
// MIXED-CAPI:       void mlirRegisterTestTestPassB(void) {
// MIXED-CAPI-NEXT:    ::other::registerTestPassB();
// MIXED-CAPI:       MlirPass mlirCreateTestTestPassC(void) {
// MIXED-CAPI-NEXT:    return wrap(createTestPassC().release());
// MIXED-CAPI:       void mlirRegisterTestTestPassC(void) {
// MIXED-CAPI-NEXT:    registerTestPassC();

// PREFIX-CAPI:      MlirPass mlirCreateTestTestPassB(void) {
// PREFIX-CAPI-NEXT:   return wrap(::mlir::test::nested::createTestPassB().release());
// PREFIX-CAPI:      void mlirRegisterTestTestPassB(void) {
// PREFIX-CAPI-NEXT:   ::mlir::test::nested::registerTestPassB();
// PREFIX-CAPI:      MlirPass mlirCreateTestTestPassC(void) {
// PREFIX-CAPI-NEXT:   return wrap(::mlir::testing::createTestPassC().release());
// PREFIX-CAPI:      void mlirRegisterTestTestPassC(void) {
// PREFIX-CAPI-NEXT:   ::mlir::testing::registerTestPassC();
