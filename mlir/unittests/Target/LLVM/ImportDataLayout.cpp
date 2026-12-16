//===- ImportDataLayout.cpp -----------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/DLTI/DLTI.h"
#include "mlir/Dialect/LLVMIR/LLVMDialectDecl.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "mlir/Target/LLVMIR/Import.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "gtest/gtest.h"

using namespace mlir;

TEST(ImportDataLayout, PreservedProperties) {
  DialectRegistry registry;
  registry.insert<LLVM::LLVMDialect, DLTIDialect>();
  MLIRContext context(registry);
  context.loadDialect<LLVM::LLVMDialect, DLTIDialect>();
  llvm::LLVMContext llvmContext;
  auto llvmModule = std::make_unique<llvm::Module>("test", llvmContext);
  llvmModule->setDataLayout(llvm::DataLayout("f24:32-p1(custom):32:32:64:16"));

  DataLayoutSpecInterface expected =
      translateDataLayout(llvmModule->getDataLayout(), &context);
  ASSERT_TRUE(expected);
  EXPECT_TRUE(expected.getSpecForIdentifier(
      StringAttr::get(&context, "llvm.float_alignment.24")));
  DataLayoutEntryInterface pointerProperties = expected.getSpecForIdentifier(
      StringAttr::get(&context, "llvm.pointer_properties.1"));
  ASSERT_TRUE(pointerProperties);
  auto properties = cast<DictionaryAttr>(pointerProperties.getValue());
  EXPECT_EQ(properties.getAs<StringAttr>("name"),
            StringAttr::get(&context, "custom"));

  OwningOpRef<ModuleOp> module =
      translateLLVMIRToModule(std::move(llvmModule), &context);
  ASSERT_TRUE(module);
  EXPECT_EQ(module->getDataLayoutSpec(), expected);
}
