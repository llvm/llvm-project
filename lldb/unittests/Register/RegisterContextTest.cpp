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
  Expected<RegisterCheckpoint> SaveCheckpoint() override {
    return CreateCheckpoint([this, saved = schema, image = value]() -> Error {
      schema = saved;
      value = image;
      return Error::success();
    });
  }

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

TEST(RegisterContextTest, RestoreOwnerAndConfiguration) {
  TestContext context, other;
  auto checkpoint = cantFail(context.SaveCheckpoint());
  auto original = context.GetSchema();
  context.SetWidth(8);
  cantFail(context.WriteRegister(RegisterID{0}, RegisterValue(uint64_t(80))));
  EXPECT_EQ(original->GetRegisters().front().byte_size, 4u);
  EXPECT_EQ(context.GetSchema()->GetRegisters().front().byte_size, 8u);
  EXPECT_THAT_ERROR(other.RestoreCheckpoint(checkpoint), Failed());
  EXPECT_THAT_ERROR(context.RestoreCheckpoint(checkpoint), Succeeded());
  EXPECT_EQ(context.GetSchema(), original);
  EXPECT_EQ(cantFail(context.ReadRegister(RegisterID{0})).GetAsUInt32(), 17u);
  EXPECT_THAT_ERROR(context.RestoreCheckpoint(checkpoint), Failed());
}

TEST(RegisterContextTest, ExpiredOwner) {
  auto checkpoint = cantFail(TestContext().SaveCheckpoint());
  TestContext replacement;
  EXPECT_THAT_ERROR(replacement.RestoreCheckpoint(checkpoint), Failed());
}

TEST(RegisterContextTest, FailedRestoreCanBeRetriedByOwner) {
  struct Backend : TestContext {
    unsigned attempts = 0;
    Expected<RegisterCheckpoint> SaveCheckpoint() override {
      return CreateCheckpoint([this]() -> Error {
        if (++attempts == 1)
          return createStringError("temporarily unavailable");
        return Error::success();
      });
    }
  };
  Backend owner, other;
  auto saved = cantFail(owner.SaveCheckpoint());
  EXPECT_FALSE(other.OwnsCheckpoint(saved));
  EXPECT_THAT_ERROR(owner.RestoreCheckpoint(saved), Failed());
  EXPECT_TRUE(owner.OwnsCheckpoint(saved));
  EXPECT_THAT_ERROR(owner.RestoreCheckpoint(saved), Succeeded());
  EXPECT_FALSE(owner.OwnsCheckpoint(saved));
  EXPECT_EQ(owner.attempts, 2u);
}
