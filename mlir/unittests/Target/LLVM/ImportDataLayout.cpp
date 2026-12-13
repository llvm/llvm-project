//===- ImportDataLayout.cpp -----------------------------------------------===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Target/LLVMIR/DataLayoutImporter.h"

#include "llvm/IR/DataLayout.h"

#include "gtest/gtest.h"

using namespace mlir::LLVM::detail;

TEST(ImportDataLayout, DefaultMatchesLLVMDefault) {
  EXPECT_EQ(llvm::DataLayout(kDefaultDataLayout), llvm::DataLayout());
}
