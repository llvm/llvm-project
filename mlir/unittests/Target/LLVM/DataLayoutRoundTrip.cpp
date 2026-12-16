//===- DataLayoutRoundTrip.cpp -------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/DLTI/DLTI.h"
#include "mlir/Dialect/LLVMIR/LLVMDialectDecl.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Target/LLVMIR/DataLayoutTranslator.h"
#include "mlir/Target/LLVMIR/Import.h"
#include "gtest/gtest.h"

using namespace mlir;

TEST(DataLayoutRoundTrip, PreservesLLVMLayout) {
  MLIRContext context;
  context.loadDialect<DLTIDialect, LLVM::LLVMDialect>();
  auto loc = UnknownLoc::get(&context);
  for (StringRef layoutString :
       {"",
        "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-"
        "n8:16:32:64-S128",
        "E-i8:8:32-i1:16-i64:32:64-a0:0:128-v24:32:64-f24:32-ve",
        "e-p:32:32-peuo7(capability):128:128:128:64-ni:5-P3-A1-A0-G1"
        "-n8:16-n32:64-Fn32-S128"}) {
    SCOPED_TRACE(layoutString.str());
    llvm::DataLayout original(layoutString);
    OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
    auto spec = importDataLayout(original, &context);
    ASSERT_TRUE(spec);
    (*module)->setDiscardableAttr(DLTIDialect::kDataLayoutAttrName, spec);
    ASSERT_TRUE(succeeded(verify(*module)));
    auto reconstructed = translateDataLayout(spec, DataLayout(*module), loc);
    ASSERT_TRUE(succeeded(reconstructed));
    EXPECT_EQ(original, *reconstructed)
        << reconstructed->getStringRepresentation();
  }
}
