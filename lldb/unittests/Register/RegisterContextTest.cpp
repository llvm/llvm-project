//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Register/RegisterContext.h"
#include "llvm/Testing/Support/Error.h"
#include "gtest/gtest.h"

using namespace lldb_private;
using namespace llvm;

namespace {
class TestContext : public RegisterContext {
public:
  TestContext() { SetWidth(4); }
  void SetWidth(uint32_t width) {
    schema = cantFail(
        RegisterSchema::Create({{RegisterID{0}, "r", "", width,
                                 lldb::eEncodingUint, lldb::eFormatHex}}));
  }

  RegisterSchema::SP GetSchema() const override { return schema; }
  Expected<RegisterValue> ReadRegister(RegisterID) override { return value; }
  Error WriteRegister(RegisterID, const RegisterValue &v) override {
    value = v;
    return Error::success();
  }
  void InvalidateAllRegisters() override {}

private:
  RegisterSchema::SP schema;
  RegisterValue value{uint32_t(17)};
};
} // namespace

TEST(RegisterContextTest, UnavailableMetadataCanBeEnumerated) {
  struct Unavailable : TestContext {
    RegisterSchema::SP GetSchema() const override { return nullptr; }
  };
  Unavailable context;
  EXPECT_FALSE(context.GetSchema());
  auto empty = context.GetSchemaOrEmpty();
  ASSERT_TRUE(empty);
  EXPECT_TRUE(empty->GetRegisters().empty());
  EXPECT_TRUE(empty->GetGroups().empty());
  EXPECT_THAT_EXPECTED(
      context.ResolveRegisterNumber(lldb::eRegisterKindDWARF, 0), Failed());
}
