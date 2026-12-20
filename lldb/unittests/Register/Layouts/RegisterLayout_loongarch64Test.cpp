//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Register/LoongArch/ID.h"
#include "lldb/Register/LoongArch/Linux.h"
#include "lldb/Register/LoongArch/Schema.h"
#include "lldb/Register/RegisterLayout.h"
#include "lldb/Utility/ArchSpec.h"
#include "llvm/Testing/Support/Error.h"
#include "gtest/gtest.h"
#include <array>

namespace buffer = lldb_private::registers::loongarch::linux_::buffer;
namespace reg_ids = lldb_private::registers::loongarch::id;
using namespace lldb_private;
using namespace llvm;

TEST(RegisterLayout_loongarch64Test, LinuxRejectsLA32) {
  EXPECT_THAT_EXPECTED(registers::loongarch::linux_::CreateLayout(
                           ArchSpec("loongarch32-unknown-linux")),
                       Failed());
}

TEST(RegisterLayout_loongarch64Test, LinuxStateIsAnExplicitExtension) {
  auto cpu = llvm::cantFail(lldb_private::registers::loongarch::CreateSchema());
  EXPECT_EQ(cpu->Find("orig_a0"), nullptr);
  EXPECT_EQ(cpu->Find("reserved0"), nullptr);
  ASSERT_NE(cpu->Find(RegisterID{reg_ids::gpr_pc}), nullptr);
  auto model = llvm::cantFail(registers::loongarch::linux_::CreateLayout(
      ArchSpec("loongarch64-unknown-linux")));
  auto linux_description = model.GetSchema();
  EXPECT_NE(linux_description->Find("orig_a0"), nullptr);
  EXPECT_NE(linux_description->Find("reserved9"), nullptr);
  auto linux_provider = std::move(model);
  EXPECT_EQ(linux_provider.GetBufferSize(buffer::GPR), 360u);
  EXPECT_EQ(linux_provider.GetBufferSize(buffer::FPR), 272u);
  EXPECT_EQ(linux_provider.GetSchema()->GetRegisters()[reg_ids::gpr_pc].name,
            "pc");
  EXPECT_EQ(linux_provider.Find(RegisterID{reg_ids::gpr_pc})
                ->GetMappings()[0]
                .byte_offset,
            264u);

  RegisterLayoutBuilder other_builder(cpu, lldb::eByteOrderLittle);
  auto other = llvm::cantFail(std::move(other_builder).Build());
  EXPECT_EQ(
      other.GetSchema()->GetRegisters()[32].numbers[lldb::eRegisterKindLLDB],
      reg_ids::gpr_pc);
  EXPECT_EQ(
      other.GetSchema()->FindGroupForRegister(RegisterID{reg_ids::fpr_fcsr}),
      other.GetSchema()->FindGroup("fpr"));
}

TEST(RegisterLayout_loongarch64Test,
     ArchitectureDescriptionAcceptsAnotherBankLayout) {
  auto description =
      llvm::cantFail(lldb_private::registers::loongarch::CreateSchema());
  RegisterLayoutBuilder layout_builder(
      std::make_shared<RegisterSchema>(*description), lldb::eByteOrderBig);
  layout_builder.AddBuffer(RegisterBufferID{9}, 8);
  auto pc = RegisterLocation::InBuffer(RegisterBufferID{9}, 0, 8);
  layout_builder.AddLocation(RegisterID{reg_ids::gpr_pc}, pc);
  std::array<uint8_t, 8> bytes{1, 2, 3, 4, 5, 6, 7, 8};
  RegisterBuffer buffer{RegisterBufferID{9}, bytes};
  auto layout = llvm::cantFail(std::move(layout_builder).Build());

  auto value = layout.Read(RegisterID{reg_ids::gpr_pc}, buffer);
  ASSERT_THAT_EXPECTED(value, Succeeded());
  EXPECT_EQ(value->GetAsUInt64(), 0x0102030405060708ULL);
}

TEST(RegisterLayout_loongarch64Test, VectorViewsShareFloatingPointNumbers) {
  auto cpu = cantFail(registers::loongarch::CreateSchema());
  auto layout = cantFail(registers::loongarch::linux_::CreateLayout(
      ArchSpec("loongarch64-unknown-linux")));
  for (const auto &schema : {cpu, layout.GetSchema()}) {
    for (uint32_t i = 0; i < 32; ++i) {
      const auto *fp = schema->Find(RegisterID{reg_ids::fpr_f0 + i});
      const auto *vr = schema->Find(RegisterID{reg_ids::lsx_vr0 + i});
      const auto *xr = schema->Find(RegisterID{reg_ids::lasx_xr0 + i});
      ASSERT_NE(fp, nullptr);
      ASSERT_NE(vr, nullptr);
      ASSERT_NE(xr, nullptr);
      EXPECT_EQ(fp->byte_size, 8u);
      EXPECT_EQ(vr->byte_size, 16u);
      EXPECT_EQ(xr->byte_size, 32u);
      for (auto kind : {lldb::eRegisterKindDWARF, lldb::eRegisterKindEHFrame}) {
        EXPECT_EQ(fp->numbers[kind], 32 + i);
        EXPECT_EQ(vr->numbers[kind], 32 + i);
        EXPECT_EQ(xr->numbers[kind], 32 + i);
        EXPECT_EQ(schema->FindByNumber(kind, 32 + i), fp);
      }
    }
  }
}
