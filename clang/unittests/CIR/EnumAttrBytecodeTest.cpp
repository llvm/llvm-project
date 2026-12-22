//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Unit tests for the diagnostics of the enum attribute bytecode readers. The
// parser never builds an attribute with an invalid enum value, so these are
// built directly.
//
//===----------------------------------------------------------------------===//

#include "mlir/Bytecode/BytecodeReader.h"
#include "mlir/Bytecode/BytecodeWriter.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"
#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "llvm/Support/MemoryBufferRef.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"

using namespace mlir;
using namespace cir;
using ::testing::HasSubstr;

namespace {

/// Write a module holding the attribute `build` returns, read it back and
/// return the diagnostics.
std::string readBack(llvm::function_ref<Attribute(MLIRContext &)> build) {
  std::string bytecode;
  {
    MLIRContext context;
    context.loadDialect<CIRDialect>();
    OwningOpRef<ModuleOp> module = ModuleOp::create(UnknownLoc::get(&context));
    (*module)->setAttr("test.enum", build(context));
    llvm::raw_string_ostream os(bytecode);
    EXPECT_TRUE(succeeded(writeBytecodeToFile(*module, os)));
  }
  MLIRContext context;
  context.loadDialect<CIRDialect>();
  std::string diagnostics;
  ScopedDiagnosticHandler handler(&context, [&](Diagnostic &diag) {
    diagnostics += diag.str() + "\n";
    return success();
  });
  Block block;
  ParserConfig config(&context);
  EXPECT_TRUE(failed(readBytecodeFile(llvm::MemoryBufferRef(bytecode, "enums"),
                                      &block, config)));
  return diagnostics;
}

TEST(EnumAttrBytecodeTest, InvalidValue) {
  std::string diags = readBack([](MLIRContext &context) -> Attribute {
    return CmpOpKindAttr::get(&context, static_cast<CmpOpKind>(99));
  });
  EXPECT_THAT(diags, HasSubstr("invalid CmpOpKind value 99"));
}

TEST(EnumAttrBytecodeTest, UnknownFlag) {
  std::string diags = readBack([](MLIRContext &context) -> Attribute {
    return FastMathFlagsAttr::get(
        &context, FastMathFlags::nnan | static_cast<FastMathFlags>(1u << 7));
  });
  EXPECT_THAT(diags, HasSubstr("invalid FastMathFlags value 129"));
}

} // namespace
