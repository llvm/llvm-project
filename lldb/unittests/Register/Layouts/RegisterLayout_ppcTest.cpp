//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Register/PPC32/Schema.h"
#include "lldb/Register/PPC64/ID.h"
#include "lldb/Register/PPC64/Linux.h"
#include "lldb/Register/PPC64/Schema.h"
#include "lldb/Register/RegisterLayout.h"
#include "lldb/Utility/ArchSpec.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Testing/Support/Error.h"
#include "gtest/gtest.h"
#include <array>

using namespace lldb_private;
using namespace llvm;

TEST(RegisterLayout_ppcTest, LinuxPPC64LEAddsSavedState) {
  auto little =
      llvm::cantFail(registers::ppc64::CreateSchema({lldb::eByteOrderLittle}));
  auto native = std::make_unique<RegisterLayout>(
      llvm::cantFail(registers::ppc64::linux_::CreateLayout()));
  EXPECT_NE(native->GetSchema()->Find("origr3"), nullptr);
  EXPECT_NE(native->GetSchema()->Find("trap"), nullptr);
  EXPECT_EQ(native->GetBufferSize(registers::ppc::buffer::GPR), 352u);
  EXPECT_EQ(native->GetBufferSize(registers::ppc::buffer::FPR), 264u);
  EXPECT_EQ(native->GetSchema()->GetUserRegisterAtIndex(32)->id,
            registers::ppc64::id::PC);
  EXPECT_EQ(native->GetSchema()->GetUserRegisterAtIndex(34)->name, "origr3");
  EXPECT_EQ(native->GetSchema()->GetUserRegisterAtIndex(39)->name, "softe");
  EXPECT_EQ(native->GetSchema()->GetUserRegisterAtIndex(40)->name, "trap");
  EXPECT_EQ(native->GetSchema()
                ->Find(registers::ppc64::id::F(0))
                ->numbers[lldb::eRegisterKindLLDB],
            41u);
  EXPECT_EQ(native->GetSchema()->GetUserRegisterAtIndex(41)->id,
            registers::ppc64::id::F(0));
  EXPECT_EQ(native->Find(native->GetSchema()->Find("pc")->id)
                ->GetMappings()[0]
                .byte_offset,
            256u);
  EXPECT_EQ(native->GetSchema()->Find("pc")->id, little->Find("pc")->id);
}

TEST(RegisterLayout_ppcTest, BigEndianDescriptionUsesExplicitStorage) {
  auto description = llvm::cantFail(registers::ppc64::CreateSchema(
      {lldb::eByteOrderBig, registers::ppc64::Numbering::AIX}));
  RegisterID pc = description->Find("pc")->id;
  RegisterLayoutBuilder layout_builder(
      std::make_shared<RegisterSchema>(*description), lldb::eByteOrderBig);
  layout_builder.AddBuffer(RegisterBufferID{4}, 16);
  auto saved = RegisterLocation::InBuffer(RegisterBufferID{4}, 8, 8);
  layout_builder.AddLocation(pc, saved);
  std::array<uint8_t, 16> bytes{};
  MutableRegisterBuffer buffer{RegisterBufferID{4}, bytes};
  auto layout = llvm::cantFail(std::move(layout_builder).Build());

  ASSERT_THAT_ERROR(
      layout.Write(pc, RegisterValue(uint64_t(0x01020304)), buffer),
      Succeeded());
  EXPECT_EQ(bytes[12], 1);
  EXPECT_EQ(bytes[15], 4);
  RegisterBuffer data{RegisterBufferID{4}, bytes};
  auto value = layout.Read(pc, data);
  ASSERT_THAT_EXPECTED(value, Succeeded());
  EXPECT_EQ(value->GetAsUInt64(), 0x01020304u);
}

TEST(RegisterLayout_ppcTest, LinuxVSXUsesTheActualSplitBanks) {
  auto info = std::make_unique<RegisterLayout>(
      llvm::cantFail(registers::ppc64::linux_::CreateLayout()));
  const auto *descriptor = info->GetSchema()->Find("vs0");
  const auto *location = info->Find(descriptor->id);
  ASSERT_NE(location, nullptr);
  ASSERT_EQ(location->GetMappings().size(), 2u);
  EXPECT_EQ(location->GetMappings()[0].buffer, registers::ppc::buffer::VSX);
  EXPECT_EQ(location->GetMappings()[1].buffer, registers::ppc::buffer::FPR);
  std::array<uint8_t, 256> upper{}, floating{};
  upper[0] = 1;
  floating[0] = 2;
  const auto *reg = info->GetSchema()->FindByNumber(
      lldb::eRegisterKindLLDB, descriptor->numbers[lldb::eRegisterKindLLDB]);
  auto value = info->Read(reg->id, {{registers::ppc::buffer::VSX, upper},
                                    {registers::ppc::buffer::FPR, floating}});
  ASSERT_THAT_EXPECTED(value, Succeeded());
  const auto *bytes = static_cast<const uint8_t *>(value->GetBytes());
  EXPECT_EQ(bytes[0], 1);
  EXPECT_EQ(bytes[8], 2);
}
