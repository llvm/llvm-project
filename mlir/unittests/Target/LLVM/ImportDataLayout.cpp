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
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "mlir/Target/LLVMIR/Import.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "gtest/gtest.h"

using namespace mlir;

TEST(ImportDataLayout, UnsupportedProperties) {
  DialectRegistry registry;
  registry.insert<LLVM::LLVMDialect, DLTIDialect>();
  MLIRContext context(registry);
  context.loadDialect<LLVM::LLVMDialect, DLTIDialect>();
  llvm::LLVMContext llvmContext;
  auto llvmModule = std::make_unique<llvm::Module>("test", llvmContext);
  llvmModule->setDataLayout(llvm::DataLayout("f24:32-p1(custom):32:32:64:16"));

  unsigned warnings = 0;
  ScopedDiagnosticHandler handler(&context, [&](Diagnostic &diag) {
    EXPECT_EQ(diag.getSeverity(), DiagnosticSeverity::Warning);
    ++warnings;
  });

  // Without a location, omit the pointer name silently.
  DataLayoutSpecInterface expected =
      importDataLayout(llvm::DataLayout("f24:32-p1:32:32:64:16"), &context);
  ASSERT_TRUE(expected);
  EXPECT_EQ(importDataLayout(llvmModule->getDataLayout(), &context), expected);
  EXPECT_EQ(warnings, 0u);

  // Module import supplies a location and warns about the omitted pointer name.
  OwningOpRef<ModuleOp> module =
      translateLLVMIRToModule(std::move(llvmModule), &context);
  ASSERT_TRUE(module);
  EXPECT_EQ(module->getDataLayoutSpec(), expected);
  EXPECT_EQ(warnings, 1u);
}
