//===- pdl.c - Test of PDL dialect C API ----------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM
// Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: mlir-capi-pdl-test 2>&1 | FileCheck %s

#include "mlir-c/Dialect/PDL.h"
#include "mlir-c/BuiltinTypes.h"
#include "mlir-c/IR.h"
#include "mlir-c/Rewrite.h"

#include <assert.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>

// CHECK-LABEL: testAttributeType
void testAttributeType(MlirContext ctx) {
  fprintf(stderr, "testAttributeType\n");

  MlirType parsedType = mlirTypeParseGet(
      ctx, mlirStringRefCreateFromCString("!pdl.attribute"));
  MlirType constructedType = mlirPDLAttributeTypeGet(ctx);

  assert(!mlirTypeIsNull(parsedType) && "couldn't parse PDLAttributeType");
  assert(!mlirTypeIsNull(constructedType) && "couldn't construct PDLAttributeType");

  // CHECK: parsedType isa PDLType: 1
  fprintf(stderr, "parsedType isa PDLType: %d\n", 
      mlirTypeIsAPDLType(parsedType));
  // CHECK: parsedType isa PDLAttributeType: 1
  fprintf(stderr, "parsedType isa PDLAttributeType: %d\n", 
      mlirTypeIsAPDLAttributeType(parsedType));
  // CHECK: parsedType isa PDLBlockType: 0
  fprintf(stderr, "parsedType isa PDLBlockType: %d\n",
          mlirTypeIsAPDLBlockType(parsedType));
  // CHECK: parsedType isa PDLOperationType: 0
  fprintf(stderr, "parsedType isa PDLOperationType: %d\n", 
      mlirTypeIsAPDLOperationType(parsedType));
  // CHECK: parsedType isa PDLRangeType: 0
  fprintf(stderr, "parsedType isa PDLRangeType: %d\n", 
      mlirTypeIsAPDLRangeType(parsedType));
  // CHECK: parsedType isa PDLRegionType: 0
  fprintf(stderr, "parsedType isa PDLRegionType: %d\n",
          mlirTypeIsAPDLRegionType(parsedType));
  // CHECK: parsedType isa PDLTypeType: 0
  fprintf(stderr, "parsedType isa PDLTypeType: %d\n", 
      mlirTypeIsAPDLTypeType(parsedType));
  // CHECK: parsedType isa PDLValueType: 0
  fprintf(stderr, "parsedType isa PDLValueType: %d\n", 
      mlirTypeIsAPDLValueType(parsedType));

  // CHECK: constructedType isa PDLType: 1
  fprintf(stderr, "constructedType isa PDLType: %d\n", 
      mlirTypeIsAPDLType(constructedType));
  // CHECK: constructedType isa PDLAttributeType: 1
  fprintf(stderr, "constructedType isa PDLAttributeType: %d\n", 
      mlirTypeIsAPDLAttributeType(constructedType));
  // CHECK: constructedType isa PDLBlockType: 0
  fprintf(stderr, "constructedType isa PDLBlockType: %d\n",
          mlirTypeIsAPDLBlockType(constructedType));
  // CHECK: constructedType isa PDLOperationType: 0
  fprintf(stderr, "constructedType isa PDLOperationType: %d\n", 
      mlirTypeIsAPDLOperationType(constructedType));
  // CHECK: constructedType isa PDLRangeType: 0
  fprintf(stderr, "constructedType isa PDLRangeType: %d\n", 
      mlirTypeIsAPDLRangeType(constructedType));
  // CHECK: constructedType isa PDLRegionType: 0
  fprintf(stderr, "constructedType isa PDLRegionType: %d\n",
          mlirTypeIsAPDLRegionType(constructedType));
  // CHECK: constructedType isa PDLTypeType: 0
  fprintf(stderr, "constructedType isa PDLTypeType: %d\n", 
      mlirTypeIsAPDLTypeType(constructedType));
  // CHECK: constructedType isa PDLValueType: 0
  fprintf(stderr, "constructedType isa PDLValueType: %d\n", 
      mlirTypeIsAPDLValueType(constructedType));

  // CHECK: equal: 1
  fprintf(stderr, "equal: %d\n", mlirTypeEqual(parsedType, constructedType));

  // CHECK: !pdl.attribute
  mlirTypeDump(parsedType);
  // CHECK: !pdl.attribute
  mlirTypeDump(constructedType);

  fprintf(stderr, "\n\n");
}

// CHECK-LABEL: testBlockType
void testBlockType(MlirContext ctx) {
  fprintf(stderr, "testBlockType\n");

  MlirType parsedType =
      mlirTypeParseGet(ctx, mlirStringRefCreateFromCString("!pdl.block"));
  MlirType constructedType = mlirPDLBlockTypeGet(ctx);

  assert(!mlirTypeIsNull(parsedType) && "couldn't parse PDLBlockType");
  assert(!mlirTypeIsNull(constructedType) && "couldn't construct PDLBlockType");

  // CHECK: parsedType isa PDLType: 1
  fprintf(stderr, "parsedType isa PDLType: %d\n",
          mlirTypeIsAPDLType(parsedType));
  // CHECK: parsedType isa PDLAttributeType: 0
  fprintf(stderr, "parsedType isa PDLAttributeType: %d\n",
          mlirTypeIsAPDLAttributeType(parsedType));
  // CHECK: parsedType isa PDLBlockType: 1
  fprintf(stderr, "parsedType isa PDLBlockType: %d\n",
          mlirTypeIsAPDLBlockType(parsedType));
  // CHECK: parsedType isa PDLOperationType: 0
  fprintf(stderr, "parsedType isa PDLOperationType: %d\n",
          mlirTypeIsAPDLOperationType(parsedType));
  // CHECK: parsedType isa PDLRangeType: 0
  fprintf(stderr, "parsedType isa PDLRangeType: %d\n",
          mlirTypeIsAPDLRangeType(parsedType));
  // CHECK: parsedType isa PDLRegionType: 0
  fprintf(stderr, "parsedType isa PDLRegionType: %d\n",
          mlirTypeIsAPDLRegionType(parsedType));
  // CHECK: parsedType isa PDLTypeType: 0
  fprintf(stderr, "parsedType isa PDLTypeType: %d\n",
          mlirTypeIsAPDLTypeType(parsedType));
  // CHECK: parsedType isa PDLValueType: 0
  fprintf(stderr, "parsedType isa PDLValueType: %d\n",
          mlirTypeIsAPDLValueType(parsedType));

  // CHECK: constructedType isa PDLType: 1
  fprintf(stderr, "constructedType isa PDLType: %d\n",
          mlirTypeIsAPDLType(constructedType));
  // CHECK: constructedType isa PDLAttributeType: 0
  fprintf(stderr, "constructedType isa PDLAttributeType: %d\n",
          mlirTypeIsAPDLAttributeType(constructedType));
  // CHECK: constructedType isa PDLBlockType: 1
  fprintf(stderr, "constructedType isa PDLBlockType: %d\n",
          mlirTypeIsAPDLBlockType(constructedType));
  // CHECK: constructedType isa PDLOperationType: 0
  fprintf(stderr, "constructedType isa PDLOperationType: %d\n",
          mlirTypeIsAPDLOperationType(constructedType));
  // CHECK: constructedType isa PDLRangeType: 0
  fprintf(stderr, "constructedType isa PDLRangeType: %d\n",
          mlirTypeIsAPDLRangeType(constructedType));
  // CHECK: constructedType isa PDLRegionType: 0
  fprintf(stderr, "constructedType isa PDLRegionType: %d\n",
          mlirTypeIsAPDLRegionType(constructedType));
  // CHECK: constructedType isa PDLTypeType: 0
  fprintf(stderr, "constructedType isa PDLTypeType: %d\n",
          mlirTypeIsAPDLTypeType(constructedType));
  // CHECK: constructedType isa PDLValueType: 0
  fprintf(stderr, "constructedType isa PDLValueType: %d\n",
          mlirTypeIsAPDLValueType(constructedType));

  // CHECK: equal: 1
  fprintf(stderr, "equal: %d\n", mlirTypeEqual(parsedType, constructedType));
  // CHECK: typeID equal: 1
  fprintf(stderr, "typeID equal: %d\n",
          mlirTypeIDEqual(mlirTypeGetTypeID(constructedType),
                          mlirPDLBlockTypeGetTypeID()));
  // CHECK: name: pdl.block
  MlirStringRef name = mlirPDLBlockTypeGetName();
  fprintf(stderr, "name: %.*s\n", (int)name.length, name.data);

  // CHECK: !pdl.block
  mlirTypeDump(parsedType);
  // CHECK: !pdl.block
  mlirTypeDump(constructedType);

  fprintf(stderr, "\n\n");
}

// CHECK-LABEL: testOperationType
void testOperationType(MlirContext ctx) {
  fprintf(stderr, "testOperationType\n");

  MlirType parsedType = mlirTypeParseGet(
      ctx, mlirStringRefCreateFromCString("!pdl.operation"));
  MlirType constructedType = mlirPDLOperationTypeGet(ctx);

  assert(!mlirTypeIsNull(parsedType) && "couldn't parse PDLAttributeType");
  assert(!mlirTypeIsNull(constructedType) && "couldn't construct PDLAttributeType");

  // CHECK: parsedType isa PDLType: 1
  fprintf(stderr, "parsedType isa PDLType: %d\n", 
      mlirTypeIsAPDLType(parsedType));
  // CHECK: parsedType isa PDLAttributeType: 0
  fprintf(stderr, "parsedType isa PDLAttributeType: %d\n", 
      mlirTypeIsAPDLAttributeType(parsedType));
  // CHECK: parsedType isa PDLBlockType: 0
  fprintf(stderr, "parsedType isa PDLBlockType: %d\n",
          mlirTypeIsAPDLBlockType(parsedType));
  // CHECK: parsedType isa PDLOperationType: 1 
  fprintf(stderr, "parsedType isa PDLOperationType: %d\n", 
      mlirTypeIsAPDLOperationType(parsedType));
  // CHECK: parsedType isa PDLRangeType: 0
  fprintf(stderr, "parsedType isa PDLRangeType: %d\n", 
      mlirTypeIsAPDLRangeType(parsedType));
  // CHECK: parsedType isa PDLRegionType: 0
  fprintf(stderr, "parsedType isa PDLRegionType: %d\n",
          mlirTypeIsAPDLRegionType(parsedType));
  // CHECK: parsedType isa PDLTypeType: 0
  fprintf(stderr, "parsedType isa PDLTypeType: %d\n", 
      mlirTypeIsAPDLTypeType(parsedType));
  // CHECK: parsedType isa PDLValueType: 0
  fprintf(stderr, "parsedType isa PDLValueType: %d\n", 
      mlirTypeIsAPDLValueType(parsedType));

  // CHECK: constructedType isa PDLType: 1
  fprintf(stderr, "constructedType isa PDLType: %d\n", 
      mlirTypeIsAPDLType(constructedType));
  // CHECK: constructedType isa PDLAttributeType: 0
  fprintf(stderr, "constructedType isa PDLAttributeType: %d\n", 
      mlirTypeIsAPDLAttributeType(constructedType));
  // CHECK: constructedType isa PDLBlockType: 0
  fprintf(stderr, "constructedType isa PDLBlockType: %d\n",
          mlirTypeIsAPDLBlockType(constructedType));
  // CHECK: constructedType isa PDLOperationType: 1
  fprintf(stderr, "constructedType isa PDLOperationType: %d\n", 
      mlirTypeIsAPDLOperationType(constructedType));
  // CHECK: constructedType isa PDLRangeType: 0
  fprintf(stderr, "constructedType isa PDLRangeType: %d\n", 
      mlirTypeIsAPDLRangeType(constructedType));
  // CHECK: constructedType isa PDLRegionType: 0
  fprintf(stderr, "constructedType isa PDLRegionType: %d\n",
          mlirTypeIsAPDLRegionType(constructedType));
  // CHECK: constructedType isa PDLTypeType: 0
  fprintf(stderr, "constructedType isa PDLTypeType: %d\n", 
      mlirTypeIsAPDLTypeType(constructedType));
  // CHECK: constructedType isa PDLValueType: 0
  fprintf(stderr, "constructedType isa PDLValueType: %d\n", 
      mlirTypeIsAPDLValueType(constructedType));

  // CHECK: equal: 1
  fprintf(stderr, "equal: %d\n", mlirTypeEqual(parsedType, constructedType));

  // CHECK: !pdl.operation
  mlirTypeDump(parsedType);
  // CHECK: !pdl.operation
  mlirTypeDump(constructedType);

  fprintf(stderr, "\n\n");
}

// CHECK-LABEL: testRangeType
void testRangeType(MlirContext ctx) {
  fprintf(stderr, "testRangeType\n");

  MlirType typeType = mlirPDLTypeTypeGet(ctx);
  MlirType parsedType = mlirTypeParseGet(
      ctx, mlirStringRefCreateFromCString("!pdl.range<type>"));
  MlirType constructedType = mlirPDLRangeTypeGet(typeType);
  MlirType elementType = mlirPDLRangeTypeGetElementType(constructedType);

  assert(!mlirTypeIsNull(typeType) && "couldn't get PDLTypeType");
  assert(!mlirTypeIsNull(parsedType) && "couldn't parse PDLAttributeType");
  assert(!mlirTypeIsNull(constructedType) && "couldn't construct PDLAttributeType");

  // CHECK: parsedType isa PDLType: 1
  fprintf(stderr, "parsedType isa PDLType: %d\n", 
      mlirTypeIsAPDLType(parsedType));
  // CHECK: parsedType isa PDLAttributeType: 0
  fprintf(stderr, "parsedType isa PDLAttributeType: %d\n", 
      mlirTypeIsAPDLAttributeType(parsedType));
  // CHECK: parsedType isa PDLBlockType: 0
  fprintf(stderr, "parsedType isa PDLBlockType: %d\n",
          mlirTypeIsAPDLBlockType(parsedType));
  // CHECK: parsedType isa PDLOperationType: 0
  fprintf(stderr, "parsedType isa PDLOperationType: %d\n", 
      mlirTypeIsAPDLOperationType(parsedType));
  // CHECK: parsedType isa PDLRangeType: 1 
  fprintf(stderr, "parsedType isa PDLRangeType: %d\n", 
      mlirTypeIsAPDLRangeType(parsedType));
  // CHECK: parsedType isa PDLRegionType: 0
  fprintf(stderr, "parsedType isa PDLRegionType: %d\n",
          mlirTypeIsAPDLRegionType(parsedType));
  // CHECK: parsedType isa PDLTypeType: 0
  fprintf(stderr, "parsedType isa PDLTypeType: %d\n", 
      mlirTypeIsAPDLTypeType(parsedType));
  // CHECK: parsedType isa PDLValueType: 0
  fprintf(stderr, "parsedType isa PDLValueType: %d\n", 
      mlirTypeIsAPDLValueType(parsedType));

  // CHECK: constructedType isa PDLType: 1
  fprintf(stderr, "constructedType isa PDLType: %d\n", 
      mlirTypeIsAPDLType(constructedType));
  // CHECK: constructedType isa PDLAttributeType: 0
  fprintf(stderr, "constructedType isa PDLAttributeType: %d\n", 
      mlirTypeIsAPDLAttributeType(constructedType));
  // CHECK: constructedType isa PDLBlockType: 0
  fprintf(stderr, "constructedType isa PDLBlockType: %d\n",
          mlirTypeIsAPDLBlockType(constructedType));
  // CHECK: constructedType isa PDLOperationType: 0
  fprintf(stderr, "constructedType isa PDLOperationType: %d\n", 
      mlirTypeIsAPDLOperationType(constructedType));
  // CHECK: constructedType isa PDLRangeType: 1 
  fprintf(stderr, "constructedType isa PDLRangeType: %d\n", 
      mlirTypeIsAPDLRangeType(constructedType));
  // CHECK: constructedType isa PDLRegionType: 0
  fprintf(stderr, "constructedType isa PDLRegionType: %d\n",
          mlirTypeIsAPDLRegionType(constructedType));
  // CHECK: constructedType isa PDLTypeType: 0
  fprintf(stderr, "constructedType isa PDLTypeType: %d\n", 
      mlirTypeIsAPDLTypeType(constructedType));
  // CHECK: constructedType isa PDLValueType: 0
  fprintf(stderr, "constructedType isa PDLValueType: %d\n", 
      mlirTypeIsAPDLValueType(constructedType));

  // CHECK: equal: 1
  fprintf(stderr, "equal: %d\n", mlirTypeEqual(parsedType, constructedType));
  // CHECK: equal: 1
  fprintf(stderr, "equal: %d\n", mlirTypeEqual(typeType, elementType));

  // CHECK: !pdl.range<type>
  mlirTypeDump(parsedType);
  // CHECK: !pdl.range<type>
  mlirTypeDump(constructedType);
  // CHECK: !pdl.type
  mlirTypeDump(elementType);

  fprintf(stderr, "\n\n");
}

// CHECK-LABEL: testRegionType
void testRegionType(MlirContext ctx) {
  fprintf(stderr, "testRegionType\n");

  MlirType parsedType =
      mlirTypeParseGet(ctx, mlirStringRefCreateFromCString("!pdl.region"));
  MlirType constructedType = mlirPDLRegionTypeGet(ctx);

  assert(!mlirTypeIsNull(parsedType) && "couldn't parse PDLRegionType");
  assert(!mlirTypeIsNull(constructedType) &&
         "couldn't construct PDLRegionType");

  // CHECK: parsedType isa PDLType: 1
  fprintf(stderr, "parsedType isa PDLType: %d\n",
          mlirTypeIsAPDLType(parsedType));
  // CHECK: parsedType isa PDLAttributeType: 0
  fprintf(stderr, "parsedType isa PDLAttributeType: %d\n",
          mlirTypeIsAPDLAttributeType(parsedType));
  // CHECK: parsedType isa PDLBlockType: 0
  fprintf(stderr, "parsedType isa PDLBlockType: %d\n",
          mlirTypeIsAPDLBlockType(parsedType));
  // CHECK: parsedType isa PDLOperationType: 0
  fprintf(stderr, "parsedType isa PDLOperationType: %d\n",
          mlirTypeIsAPDLOperationType(parsedType));
  // CHECK: parsedType isa PDLRangeType: 0
  fprintf(stderr, "parsedType isa PDLRangeType: %d\n",
          mlirTypeIsAPDLRangeType(parsedType));
  // CHECK: parsedType isa PDLRegionType: 1
  fprintf(stderr, "parsedType isa PDLRegionType: %d\n",
          mlirTypeIsAPDLRegionType(parsedType));
  // CHECK: parsedType isa PDLTypeType: 0
  fprintf(stderr, "parsedType isa PDLTypeType: %d\n",
          mlirTypeIsAPDLTypeType(parsedType));
  // CHECK: parsedType isa PDLValueType: 0
  fprintf(stderr, "parsedType isa PDLValueType: %d\n",
          mlirTypeIsAPDLValueType(parsedType));

  // CHECK: constructedType isa PDLType: 1
  fprintf(stderr, "constructedType isa PDLType: %d\n",
          mlirTypeIsAPDLType(constructedType));
  // CHECK: constructedType isa PDLAttributeType: 0
  fprintf(stderr, "constructedType isa PDLAttributeType: %d\n",
          mlirTypeIsAPDLAttributeType(constructedType));
  // CHECK: constructedType isa PDLBlockType: 0
  fprintf(stderr, "constructedType isa PDLBlockType: %d\n",
          mlirTypeIsAPDLBlockType(constructedType));
  // CHECK: constructedType isa PDLOperationType: 0
  fprintf(stderr, "constructedType isa PDLOperationType: %d\n",
          mlirTypeIsAPDLOperationType(constructedType));
  // CHECK: constructedType isa PDLRangeType: 0
  fprintf(stderr, "constructedType isa PDLRangeType: %d\n",
          mlirTypeIsAPDLRangeType(constructedType));
  // CHECK: constructedType isa PDLRegionType: 1
  fprintf(stderr, "constructedType isa PDLRegionType: %d\n",
          mlirTypeIsAPDLRegionType(constructedType));
  // CHECK: constructedType isa PDLTypeType: 0
  fprintf(stderr, "constructedType isa PDLTypeType: %d\n",
          mlirTypeIsAPDLTypeType(constructedType));
  // CHECK: constructedType isa PDLValueType: 0
  fprintf(stderr, "constructedType isa PDLValueType: %d\n",
          mlirTypeIsAPDLValueType(constructedType));

  // CHECK: equal: 1
  fprintf(stderr, "equal: %d\n", mlirTypeEqual(parsedType, constructedType));
  // CHECK: typeID equal: 1
  fprintf(stderr, "typeID equal: %d\n",
          mlirTypeIDEqual(mlirTypeGetTypeID(constructedType),
                          mlirPDLRegionTypeGetTypeID()));
  // CHECK: name: pdl.region
  MlirStringRef name = mlirPDLRegionTypeGetName();
  fprintf(stderr, "name: %.*s\n", (int)name.length, name.data);

  // CHECK: !pdl.region
  mlirTypeDump(parsedType);
  // CHECK: !pdl.region
  mlirTypeDump(constructedType);

  fprintf(stderr, "\n\n");
}

// CHECK-LABEL: testTypeType
void testTypeType(MlirContext ctx) {
  fprintf(stderr, "testTypeType\n");

  MlirType parsedType = mlirTypeParseGet(
      ctx, mlirStringRefCreateFromCString("!pdl.type"));
  MlirType constructedType = mlirPDLTypeTypeGet(ctx);

  assert(!mlirTypeIsNull(parsedType) && "couldn't parse PDLAttributeType");
  assert(!mlirTypeIsNull(constructedType) && "couldn't construct PDLAttributeType");

  // CHECK: parsedType isa PDLType: 1
  fprintf(stderr, "parsedType isa PDLType: %d\n", 
      mlirTypeIsAPDLType(parsedType));
  // CHECK: parsedType isa PDLAttributeType: 0
  fprintf(stderr, "parsedType isa PDLAttributeType: %d\n", 
      mlirTypeIsAPDLAttributeType(parsedType));
  // CHECK: parsedType isa PDLBlockType: 0
  fprintf(stderr, "parsedType isa PDLBlockType: %d\n",
          mlirTypeIsAPDLBlockType(parsedType));
  // CHECK: parsedType isa PDLOperationType: 0
  fprintf(stderr, "parsedType isa PDLOperationType: %d\n", 
      mlirTypeIsAPDLOperationType(parsedType));
  // CHECK: parsedType isa PDLRangeType: 0
  fprintf(stderr, "parsedType isa PDLRangeType: %d\n", 
      mlirTypeIsAPDLRangeType(parsedType));
  // CHECK: parsedType isa PDLRegionType: 0
  fprintf(stderr, "parsedType isa PDLRegionType: %d\n",
          mlirTypeIsAPDLRegionType(parsedType));
  // CHECK: parsedType isa PDLTypeType: 1 
  fprintf(stderr, "parsedType isa PDLTypeType: %d\n", 
      mlirTypeIsAPDLTypeType(parsedType));
  // CHECK: parsedType isa PDLValueType: 0
  fprintf(stderr, "parsedType isa PDLValueType: %d\n", 
      mlirTypeIsAPDLValueType(parsedType));

  // CHECK: constructedType isa PDLType: 1
  fprintf(stderr, "constructedType isa PDLType: %d\n", 
      mlirTypeIsAPDLType(constructedType));
  // CHECK: constructedType isa PDLAttributeType: 0
  fprintf(stderr, "constructedType isa PDLAttributeType: %d\n", 
      mlirTypeIsAPDLAttributeType(constructedType));
  // CHECK: constructedType isa PDLBlockType: 0
  fprintf(stderr, "constructedType isa PDLBlockType: %d\n",
          mlirTypeIsAPDLBlockType(constructedType));
  // CHECK: constructedType isa PDLOperationType: 0
  fprintf(stderr, "constructedType isa PDLOperationType: %d\n", 
      mlirTypeIsAPDLOperationType(constructedType));
  // CHECK: constructedType isa PDLRangeType: 0
  fprintf(stderr, "constructedType isa PDLRangeType: %d\n", 
      mlirTypeIsAPDLRangeType(constructedType));
  // CHECK: constructedType isa PDLRegionType: 0
  fprintf(stderr, "constructedType isa PDLRegionType: %d\n",
          mlirTypeIsAPDLRegionType(constructedType));
  // CHECK: constructedType isa PDLTypeType: 1
  fprintf(stderr, "constructedType isa PDLTypeType: %d\n", 
      mlirTypeIsAPDLTypeType(constructedType));
  // CHECK: constructedType isa PDLValueType: 0
  fprintf(stderr, "constructedType isa PDLValueType: %d\n", 
      mlirTypeIsAPDLValueType(constructedType));

  // CHECK: equal: 1
  fprintf(stderr, "equal: %d\n", mlirTypeEqual(parsedType, constructedType));

  // CHECK: !pdl.type
  mlirTypeDump(parsedType);
  // CHECK: !pdl.type
  mlirTypeDump(constructedType);

  fprintf(stderr, "\n\n");
}

// CHECK-LABEL: testValueType
void testValueType(MlirContext ctx) {
  fprintf(stderr, "testValueType\n");

  MlirType parsedType = mlirTypeParseGet(
      ctx, mlirStringRefCreateFromCString("!pdl.value"));
  MlirType constructedType = mlirPDLValueTypeGet(ctx);

  assert(!mlirTypeIsNull(parsedType) && "couldn't parse PDLAttributeType");
  assert(!mlirTypeIsNull(constructedType) && "couldn't construct PDLAttributeType");

  // CHECK: parsedType isa PDLType: 1
  fprintf(stderr, "parsedType isa PDLType: %d\n", 
      mlirTypeIsAPDLType(parsedType));
  // CHECK: parsedType isa PDLAttributeType: 0
  fprintf(stderr, "parsedType isa PDLAttributeType: %d\n", 
      mlirTypeIsAPDLAttributeType(parsedType));
  // CHECK: parsedType isa PDLBlockType: 0
  fprintf(stderr, "parsedType isa PDLBlockType: %d\n",
          mlirTypeIsAPDLBlockType(parsedType));
  // CHECK: parsedType isa PDLOperationType: 0
  fprintf(stderr, "parsedType isa PDLOperationType: %d\n", 
      mlirTypeIsAPDLOperationType(parsedType));
  // CHECK: parsedType isa PDLRangeType: 0
  fprintf(stderr, "parsedType isa PDLRangeType: %d\n", 
      mlirTypeIsAPDLRangeType(parsedType));
  // CHECK: parsedType isa PDLRegionType: 0
  fprintf(stderr, "parsedType isa PDLRegionType: %d\n",
          mlirTypeIsAPDLRegionType(parsedType));
  // CHECK: parsedType isa PDLTypeType: 0
  fprintf(stderr, "parsedType isa PDLTypeType: %d\n", 
      mlirTypeIsAPDLTypeType(parsedType));
  // CHECK: parsedType isa PDLValueType: 1
  fprintf(stderr, "parsedType isa PDLValueType: %d\n", 
      mlirTypeIsAPDLValueType(parsedType));

  // CHECK: constructedType isa PDLType: 1
  fprintf(stderr, "constructedType isa PDLType: %d\n", 
      mlirTypeIsAPDLType(constructedType));
  // CHECK: constructedType isa PDLAttributeType: 0
  fprintf(stderr, "constructedType isa PDLAttributeType: %d\n", 
      mlirTypeIsAPDLAttributeType(constructedType));
  // CHECK: constructedType isa PDLBlockType: 0
  fprintf(stderr, "constructedType isa PDLBlockType: %d\n",
          mlirTypeIsAPDLBlockType(constructedType));
  // CHECK: constructedType isa PDLOperationType: 0
  fprintf(stderr, "constructedType isa PDLOperationType: %d\n", 
      mlirTypeIsAPDLOperationType(constructedType));
  // CHECK: constructedType isa PDLRangeType: 0
  fprintf(stderr, "constructedType isa PDLRangeType: %d\n", 
      mlirTypeIsAPDLRangeType(constructedType));
  // CHECK: constructedType isa PDLRegionType: 0
  fprintf(stderr, "constructedType isa PDLRegionType: %d\n",
          mlirTypeIsAPDLRegionType(constructedType));
  // CHECK: constructedType isa PDLTypeType: 0
  fprintf(stderr, "constructedType isa PDLTypeType: %d\n", 
      mlirTypeIsAPDLTypeType(constructedType));
  // CHECK: constructedType isa PDLValueType: 1
  fprintf(stderr, "constructedType isa PDLValueType: %d\n", 
      mlirTypeIsAPDLValueType(constructedType));

  // CHECK: equal: 1
  fprintf(stderr, "equal: %d\n", mlirTypeEqual(parsedType, constructedType));

  // CHECK: !pdl.value
  mlirTypeDump(parsedType);
  // CHECK: !pdl.value
  mlirTypeDump(constructedType);

  fprintf(stderr, "\n\n");
}

#if MLIR_ENABLE_PDL_IN_PATTERNMATCH
static MlirLogicalResult createNullAttr(MlirPatternRewriter rewriter,
                                        MlirPDLResultList results,
                                        size_t nValues, MlirPDLValue *values,
                                        void *userData) {
  MlirAttribute nullAttr = {NULL};
  mlirPDLResultListPushBackAttribute(results, nullAttr);
  return mlirLogicalResultSuccess();
}

static MlirLogicalResult printNullness(MlirPatternRewriter rewriter,
                                       MlirPDLResultList results,
                                       size_t nValues, MlirPDLValue *values,
                                       void *userData) {
  fprintf(stderr,
          "value: %d type: %d operation: %d attribute: %d block: %d region: "
          "%d\n",
          mlirValueIsNull(mlirPDLValueAsValue(values[0])),
          mlirTypeIsNull(mlirPDLValueAsType(values[0])),
          mlirOperationIsNull(mlirPDLValueAsOperation(values[0])),
          mlirAttributeIsNull(mlirPDLValueAsAttribute(values[0])),
          mlirBlockIsNull(mlirPDLValueAsBlock(values[0])),
          mlirRegionIsNull(mlirPDLValueAsRegion(values[0])));
  return mlirLogicalResultSuccess();
}

// CHECK-LABEL: testNullPDLValueArg
void testNullPDLValueArg(MlirContext ctx) {
  fprintf(stderr, "testNullPDLValueArg\n");

  const char *patternString =
      "pdl.pattern : benefit(1) {\n"
      "  %root = pdl.operation \"test.op\"\n"
      "  pdl.rewrite %root {\n"
      "    %attr = pdl.apply_native_rewrite \"create_null_attr\" "
      ": !pdl.attribute\n"
      "    pdl.apply_native_rewrite \"print_nullness\"(%attr : "
      "!pdl.attribute)\n"
      "    pdl.erase %root\n"
      "  }\n"
      "}\n";
  MlirModule patternModule =
      mlirModuleCreateParse(ctx, mlirStringRefCreateFromCString(patternString));
  assert(!mlirModuleIsNull(patternModule) && "couldn't parse pattern module");

  MlirPDLPatternModule pdlModule =
      mlirPDLPatternModuleFromModule(patternModule);
  mlirPDLPatternModuleRegisterRewriteFunction(
      pdlModule, mlirStringRefCreateFromCString("create_null_attr"),
      createNullAttr, NULL);
  mlirPDLPatternModuleRegisterRewriteFunction(
      pdlModule, mlirStringRefCreateFromCString("print_nullness"),
      printNullness, NULL);
  MlirRewritePatternSet patternSet =
      mlirRewritePatternSetFromPDLPatternModule(pdlModule);
  mlirPDLPatternModuleDestroy(pdlModule);
  MlirFrozenRewritePatternSet patterns = mlirFreezeRewritePattern(patternSet);
  mlirRewritePatternSetDestroy(patternSet);

  MlirModule module = mlirModuleCreateParse(
      ctx, mlirStringRefCreateFromCString("\"test.op\"() : () -> ()\n"));
  assert(!mlirModuleIsNull(module) && "couldn't parse payload module");

  // A null attribute is absent under every accessor.
  // CHECK: value: 1 type: 1 operation: 1 attribute: 1 block: 1 region: 1
  MlirGreedyRewriteDriverConfig config = mlirGreedyRewriteDriverConfigCreate();
  mlirApplyPatternsAndFoldGreedily(module, patterns, config);
  mlirGreedyRewriteDriverConfigDestroy(config);

  // The rewrite erased the root.
  // CHECK: module {
  // CHECK-NEXT: }
  mlirOperationDump(mlirModuleGetOperation(module));

  mlirModuleDestroy(module);
  mlirFrozenRewritePatternSetDestroy(patterns);
}

static MlirLogicalResult
returnRegionAndBlock(MlirPatternRewriter rewriter, MlirPDLResultList results,
                     size_t nValues, MlirPDLValue *values, void *userData) {
  assert(nValues == 2 && "expected region and block arguments");
  MlirRegion region = mlirPDLValueAsRegion(values[0]);
  MlirBlock block = mlirPDLValueAsBlock(values[1]);
  assert(!mlirRegionIsNull(region) && "expected non-null region");
  assert(mlirBlockIsNull(mlirPDLValueAsBlock(values[0])) &&
         "region PDLValue should not cast to block");
  assert(!mlirBlockIsNull(block) && "expected non-null block");
  assert(mlirRegionIsNull(mlirPDLValueAsRegion(values[1])) &&
         "block PDLValue should not cast to region");
  mlirPDLResultListPushBackRegion(results, region);
  mlirPDLResultListPushBackBlock(results, block);
  return mlirLogicalResultSuccess();
}

static MlirLogicalResult
verifyRegionAndBlock(MlirPatternRewriter rewriter, MlirPDLResultList results,
                     size_t nValues, MlirPDLValue *values, void *userData) {
  assert(nValues == 5 && "expected 5 arguments");
  MlirOperation root = mlirPDLValueAsOperation(values[0]);
  MlirRegion origRegion = mlirPDLValueAsRegion(values[1]);
  MlirBlock origBlock = mlirPDLValueAsBlock(values[2]);
  MlirRegion retRegion = mlirPDLValueAsRegion(values[3]);
  MlirBlock retBlock = mlirPDLValueAsBlock(values[4]);
  fprintf(
      stderr,
      "region_eq: %d block_eq: %d region_parent_eq: %d block_parent_eq: %d\n",
      mlirRegionEqual(origRegion, retRegion),
      mlirBlockEqual(origBlock, retBlock),
      mlirOperationEqual(mlirRegionGetParentOperation(retRegion), root),
      mlirRegionEqual(mlirBlockGetParentRegion(retBlock), retRegion));
  return mlirLogicalResultSuccess();
}

// CHECK-LABEL: testPDLBlockAndRegionCallbacks
void testPDLBlockAndRegionCallbacks(MlirContext ctx) {
  fprintf(stderr, "testPDLBlockAndRegionCallbacks\n");

  const char *patternString =
      "pdl.pattern : benefit(1) {\n"
      "  %root = pdl.operation \"test.container\"\n"
      "  %reg = pdl.region 0 of %root\n"
      "  %blk = pdl.block 0 of %reg\n"
      "  pdl.rewrite %root {\n"
      "    %r, %b = pdl.apply_native_rewrite \"return_region_and_block\"("
      "%reg, %blk : !pdl.region, !pdl.block) : !pdl.region, !pdl.block\n"
      "    pdl.apply_native_rewrite \"verify_region_and_block\"("
      "%root, %reg, %blk, %r, %b : !pdl.operation, !pdl.region, !pdl.block, "
      "!pdl.region, !pdl.block)\n"
      "    pdl.erase %root\n"
      "  }\n"
      "}\n";
  MlirModule patternModule =
      mlirModuleCreateParse(ctx, mlirStringRefCreateFromCString(patternString));
  assert(!mlirModuleIsNull(patternModule) && "couldn't parse pattern module");

  MlirPDLPatternModule pdlModule =
      mlirPDLPatternModuleFromModule(patternModule);
  mlirPDLPatternModuleRegisterRewriteFunction(
      pdlModule, mlirStringRefCreateFromCString("return_region_and_block"),
      returnRegionAndBlock, NULL);
  mlirPDLPatternModuleRegisterRewriteFunction(
      pdlModule, mlirStringRefCreateFromCString("verify_region_and_block"),
      verifyRegionAndBlock, NULL);
  MlirRewritePatternSet patternSet =
      mlirRewritePatternSetFromPDLPatternModule(pdlModule);
  mlirPDLPatternModuleDestroy(pdlModule);
  MlirFrozenRewritePatternSet patterns = mlirFreezeRewritePattern(patternSet);
  mlirRewritePatternSetDestroy(patternSet);

  MlirModule module = mlirModuleCreateParse(
      ctx, mlirStringRefCreateFromCString("\"test.container\"() ({\n"
                                          "  ^bb0:\n"
                                          "    \"test.inner\"() : () -> ()\n"
                                          "}) : () -> ()\n"));
  assert(!mlirModuleIsNull(module) && "couldn't parse payload module");

  // CHECK: region_eq: 1 block_eq: 1 region_parent_eq: 1 block_parent_eq: 1
  MlirGreedyRewriteDriverConfig config = mlirGreedyRewriteDriverConfigCreate();
  mlirApplyPatternsAndFoldGreedily(module, patterns, config);
  mlirGreedyRewriteDriverConfigDestroy(config);

  // CHECK: module {
  // CHECK-NEXT: }
  mlirOperationDump(mlirModuleGetOperation(module));

  mlirModuleDestroy(module);
  mlirFrozenRewritePatternSetDestroy(patterns);
}
#endif // MLIR_ENABLE_PDL_IN_PATTERNMATCH

int main(void) {
  MlirContext ctx = mlirContextCreate();
  mlirDialectHandleRegisterDialect(mlirGetDialectHandle__pdl__(), ctx);
  testAttributeType(ctx);
  testBlockType(ctx);
  testOperationType(ctx);
  testRangeType(ctx);
  testRegionType(ctx);
  testTypeType(ctx);
  testValueType(ctx);
#if MLIR_ENABLE_PDL_IN_PATTERNMATCH
  mlirContextSetAllowUnregisteredDialects(ctx, true);
  testNullPDLValueArg(ctx);
  testPDLBlockAndRegionCallbacks(ctx);
#endif
  mlirContextDestroy(ctx);
  return EXIT_SUCCESS;
}
