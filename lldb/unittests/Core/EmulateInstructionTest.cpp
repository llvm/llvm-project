//===-- EmulateInstructionTest.cpp ----------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Core/EmulateInstruction.h"
#include "lldb/Register/RegisterContext.h"
#include "lldb/Register/RegisterSchemaBuilder.h"
#include "gtest/gtest.h"

using namespace lldb;
using namespace lldb_private;

namespace {

class TestContext : public RegisterContext {
public:
  RegisterSchema::SP schema;

  RegisterSchema::SP GetSchema() const override { return schema; }
  llvm::Expected<RegisterValue> ReadRegister(RegisterID) override {
    llvm_unreachable("unexpected read");
  }
  llvm::Error WriteRegister(RegisterID, const RegisterValue &) override {
    llvm_unreachable("unexpected write");
  }
};

} // namespace

TEST(EmulateInstructionTest, ResolveOperandsInDestinationSchema) {
  TestContext context;
  auto fp = DefineRegister(RegisterID{5}, "f0", nullptr, 8, 32, 32);
  auto vec = DefineRegister(RegisterID{7}, "w0", nullptr, 16, 32, 32,
                            LLDB_INVALID_REGNUM, eEncodingVector);
  auto control = DefineRegister(RegisterID{9}, "fcsr", nullptr, 4,
                                LLDB_INVALID_REGNUM, LLDB_INVALID_REGNUM);
  context.schema = llvm::cantFail(RegisterSchema::Create({fp, vec, control}));
  auto resolve = [&](RegisterDescriptor operand) {
    operand.id = RegisterID{1};
    operand.numbers[eRegisterKindLLDB] = LLDB_INVALID_REGNUM;
    return EmulateInstruction::ResolveRegister(context, operand);
  };
  EXPECT_EQ(resolve(fp), fp.id);
  EXPECT_EQ(resolve(vec), vec.id);
  EXPECT_EQ(resolve(control), control.id);
  context.schema = llvm::cantFail(RegisterSchema::Create({vec, fp}));
  EXPECT_EQ(resolve(fp), fp.id);
  EXPECT_EQ(resolve(vec), vec.id);
  EXPECT_FALSE(resolve(control));
  context.schema = llvm::cantFail(RegisterSchema::Create({fp}));
  EXPECT_FALSE(resolve(vec));
}
