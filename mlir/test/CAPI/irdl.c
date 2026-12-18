//===- irdl.c - Test for the C bindings for IRDL registration -------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM
// Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

/* RUN: mlir-capi-irdl-test 2>&1 | FileCheck %s
 */

#include "mlir-c/Dialect/IRDL.h"
#include "mlir-c/ExtensibleDialect.h"
#include "mlir-c/IR.h"
#include "mlir-c/Support.h"
#include <stdio.h>

const char irdlDialect[] = "\
  irdl.dialect @foo {\
    irdl.operation @op {\
      %i32 = irdl.is i32\
      irdl.results(baz: %i32)\
    }\
  }\
  irdl.dialect @bar {\
    irdl.operation @op {\
      %i32 = irdl.is i32\
      irdl.operands(baz: %i32)\
    }\
  }";

// CHECK:      module {
// CHECK-NEXT:   %[[RES:.*]] = "foo.op"() : () -> i32
// CHECK-NEXT:   "bar.op"(%[[RES]]) :  (i32) -> ()
// CHECK-NEXT: }
const char newDialectUsage[] = "\
  module {\
    %res = \"foo.op\"() : () -> i32\
    \"bar.op\"(%res) : (i32) -> ()\
  }";

static void testDynamicOpTraitAttachment(MlirContext ctx) {
  MlirStringRef opName = mlirStringRefCreateFromCString("foo.op");
  MlirDynamicOpDefinition def = mlirDynamicOpDefinitionLookup(opName, ctx);
  // CHECK: Add trait: 1
  bool added = mlirDynamicOpDefinitionAddTrait(
      def, mlirDynamicOpTraitRecursiveMemoryEffectsCreate());
  fprintf(stderr, "Add trait: %d\n", added);

  // The deprecated name-based API sees the same trait.
  // CHECK-NEXT: Attach duplicate trait: 0
  added = mlirDynamicOpTraitAttach(
      mlirDynamicOpTraitRecursiveMemoryEffectsCreate(), opName, ctx);
  fprintf(stderr, "Attach duplicate trait: %d\n", added);
}

static void populatePatterns(MlirRewritePatternSet patterns, MlirContext ctx,
                             void *userData) {}

static void destroyHook(void *userData) { ++*(int *)userData; }

static void testDynamicOpDefinition(MlirContext ctx, int *numDestroyed) {
  // CHECK:      foo.op is dynamic: 1
  // CHECK-NEXT: foo.missing is dynamic: 0
  // CHECK-NEXT: builtin.module is dynamic: 0
  const char *names[] = {"foo.op", "foo.missing", "builtin.module"};
  for (int i = 0; i < 3; ++i) {
    MlirDynamicOpDefinition def = mlirDynamicOpDefinitionLookup(
        mlirStringRefCreateFromCString(names[i]), ctx);
    fprintf(stderr, "%s is dynamic: %d\n", names[i],
            !mlirDynamicOpDefinitionIsNull(def));
  }

  MlirDynamicOpDefinition def = mlirDynamicOpDefinitionLookup(
      mlirStringRefCreateFromCString("foo.op"), ctx);
  // CHECK-NEXT: After registration: 0
  // CHECK-NEXT: After registration: 1
  for (int i = 0; i < 2; ++i) {
    mlirDynamicOpDefinitionSetGetCanonicalizationPatternsFn(
        def, populatePatterns, destroyHook, numDestroyed);
    fprintf(stderr, "After registration: %d\n", *numDestroyed);
  }
  // CHECK-NEXT: After clearing: 2
  mlirDynamicOpDefinitionSetGetCanonicalizationPatternsFn(def, NULL, NULL,
                                                          NULL);
  fprintf(stderr, "After clearing: %d\n", *numDestroyed);
  mlirDynamicOpDefinitionSetGetCanonicalizationPatternsFn(
      def, populatePatterns, destroyHook, numDestroyed);
}

void testVariadicityAttributes(MlirContext ctx) {
  MlirAttribute variadicitySingle =
      mlirIRDLVariadicityAttrGet(ctx, mlirStringRefCreateFromCString("single"));

  // CHECK: #irdl.variadicity<single>
  mlirAttributeDump(variadicitySingle);

  MlirAttribute variadicityOptional = mlirIRDLVariadicityAttrGet(
      ctx, mlirStringRefCreateFromCString("optional"));

  // CHECK: #irdl.variadicity<optional>
  mlirAttributeDump(variadicityOptional);

  MlirAttribute variadicityVariadic = mlirIRDLVariadicityAttrGet(
      ctx, mlirStringRefCreateFromCString("variadic"));

  // CHECK: #irdl.variadicity<variadic>
  mlirAttributeDump(variadicityVariadic);

  MlirAttribute variadicities[] = {variadicitySingle, variadicityOptional,
                                   variadicityVariadic};
  MlirAttribute variadicityArray =
      mlirIRDLVariadicityArrayAttrGet(ctx, 3, variadicities);

  // CHECK: #irdl<variadicity_array[<single>, <optional>, <variadic>]>
  mlirAttributeDump(variadicityArray);
}

int main(void) {
  MlirContext ctx = mlirContextCreate();
  mlirDialectHandleLoadDialect(mlirGetDialectHandle__irdl__(), ctx);

  // Test loading an IRDL dialect and using it.
  MlirModule dialectDecl =
      mlirModuleCreateParse(ctx, mlirStringRefCreateFromCString(irdlDialect));

  mlirLoadIRDLDialects(dialectDecl);
  mlirModuleDestroy(dialectDecl);

  MlirModule usingModule = mlirModuleCreateParse(
      ctx, mlirStringRefCreateFromCString(newDialectUsage));

  mlirOperationDump(mlirModuleGetOperation(usingModule));

  mlirModuleDestroy(usingModule);

  testDynamicOpTraitAttachment(ctx);
  int numDestroyed = 0;
  testDynamicOpDefinition(ctx, &numDestroyed);

  // Test variadicity attributes.
  testVariadicityAttributes(ctx);

  mlirContextDestroy(ctx);
  // CHECK: After context destruction: 3
  fprintf(stderr, "After context destruction: %d\n", numDestroyed);
  return 0;
}
