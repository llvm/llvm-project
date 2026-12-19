//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Register/RISCV/ID.h"
#include "lldb/Register/RISCV/Linux.h"
#include "lldb/Register/RISCV/OpenBSD.h"
#include "lldb/Register/RISCV/Schema.h"
#include "lldb/Register/RegisterLayout.h"
#include "lldb/Utility/ArchSpec.h"
#include "llvm/Testing/Support/Error.h"
#include "gtest/gtest.h"
#include <array>

namespace reg_ids = lldb_private::registers::riscv::id;
using namespace lldb_private;
using namespace llvm;

TEST(RegisterLayout_riscv64Test, RV64LayoutsRejectRV32) {
  auto schema =
      cantFail(registers::riscv::CreateSchema({registers::riscv::XLEN::RV32}));
  EXPECT_THAT_EXPECTED(registers::riscv::linux_::CreateLayout(schema),
                       Failed());
  EXPECT_THAT_EXPECTED(registers::riscv::openbsd::CreateLayout(schema),
                       Failed());
}

TEST(RegisterLayout_riscv64Test, OneDescriptionSupportsDifferentStorage) {
  auto description = llvm::cantFail(
      registers::riscv::CreateSchema({registers::riscv::XLEN::RV64, 0}));
  auto linux_layout =
      llvm::cantFail(registers::riscv::linux_::CreateLayout(description));
  RegisterLayoutBuilder other_builder(description, lldb::eByteOrderBig);
  other_builder.AddBuffer(RegisterBufferID{10}, 24);
  auto pc = RegisterLocation::InBuffer(RegisterBufferID{10}, 16, 8);
  other_builder.AddLocation(RegisterID{reg_ids::gpr_pc}, pc);
  std::array<uint8_t, 256> linux_bytes{};
  std::array<uint8_t, 24> other_bytes{};
  MutableRegisterBuffer linux_data{registers::riscv::buffer::GPR, linux_bytes},
      other_data{RegisterBufferID{10}, other_bytes};
  RegisterValue value(uint64_t(0x0102030405060708));
  ASSERT_THAT_ERROR(
      linux_layout.Write(RegisterID{reg_ids::gpr_pc}, value, linux_data),
      Succeeded());
  auto other = llvm::cantFail(std::move(other_builder).Build());
  EXPECT_EQ(linux_layout.GetSchema(), other.GetSchema());

  ASSERT_THAT_ERROR(other.Write(RegisterID{reg_ids::gpr_pc}, value, other_data),
                    Succeeded());
  EXPECT_EQ(linux_bytes[0], 8);
  EXPECT_EQ(other_bytes[16], 1);
  RegisterBuffer linux_read{registers::riscv::buffer::GPR, linux_bytes},
      other_read{RegisterBufferID{10}, other_bytes};
  auto a = linux_layout.Read(RegisterID{reg_ids::gpr_pc}, linux_read);
  auto b = other.Read(RegisterID{reg_ids::gpr_pc}, other_read);
  ASSERT_THAT_EXPECTED(a, Succeeded());
  ASSERT_THAT_EXPECTED(b, Succeeded());
  EXPECT_EQ(a->GetAsUInt64(), b->GetAsUInt64());
  auto zero = linux_layout.Read(RegisterID{reg_ids::gpr_x0}, {});
  ASSERT_THAT_EXPECTED(zero, Succeeded());
  EXPECT_EQ(zero->GetAsUInt64(), 0u);
}

TEST(RegisterLayout_riscv64Test, FloatingPointAndConstantLocations) {
  Flags flags(registers::riscv::eRegsetMaskFP);
  auto model = llvm::cantFail(registers::riscv::linux_::CreateLayout(
      llvm::cantFail(registers::riscv::CreateSchema(
          {registers::riscv::XLEN::RV64, flags}))));
  auto description = model.GetSchema();
  const auto &layout = model;
  auto provider = model;
  EXPECT_EQ(provider.GetSchema().get(), description.get());
  EXPECT_TRUE(provider.GetSchema()->FindGroup("fpr") != nullptr);
  EXPECT_EQ(provider.GetBufferSize(registers::riscv::buffer::GPR), 256u);
  EXPECT_EQ(provider.GetBufferSize(registers::riscv::buffer::FPR), 264u);
  EXPECT_EQ(layout.Find(RegisterID{reg_ids::fpr_fcsr})->GetMappings()[0].buffer,
            registers::riscv::buffer::FPR);
  EXPECT_EQ(
      layout.Find(RegisterID{reg_ids::fpr_fcsr})->GetMappings()[0].byte_offset,
      256u);
  EXPECT_EQ(layout.Find(RegisterID{reg_ids::gpr_x0}), nullptr);
  auto zero = layout.Read(RegisterID{reg_ids::gpr_x0}, {});
  ASSERT_THAT_EXPECTED(zero, Succeeded());
  EXPECT_EQ(zero->GetAsUInt64(), 0u);
  EXPECT_EQ(provider.GetSchema()->FindGroupForRegister(
                provider.GetSchema()
                    ->FindByNumber(lldb::eRegisterKindLLDB, reg_ids::fpr_fcsr)
                    ->id),
            &provider.GetSchema()->GetGroups()[1]);
  // Padding after fcsr is not needed to decode its value.
  std::array<uint8_t, 260> fp{};
  fp[256] = 5;
  RegisterBuffer buffer{registers::riscv::buffer::FPR, fp};
  auto fcsr = layout.Read(RegisterID{reg_ids::fpr_fcsr}, buffer);
  ASSERT_THAT_EXPECTED(fcsr, Succeeded());
  EXPECT_EQ(fcsr->GetAsUInt32(), 5u);
}
