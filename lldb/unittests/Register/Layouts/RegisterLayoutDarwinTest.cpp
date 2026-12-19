//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Register/ARM32/Darwin.h"
#include "lldb/Register/ARM32/ID.h"
#include "lldb/Register/ARM64/Darwin.h"
#include "lldb/Register/RISCV/Darwin.h"
#include "lldb/Register/RISCV/ID.h"
#include "llvm/Support/Endian.h"
#include "llvm/Testing/Support/Error.h"
#include "gtest/gtest.h"
#include <array>
#include <cstddef>

using namespace lldb_private;
using llvm::Succeeded;

TEST(RegisterLayoutDarwinTest, Arm32FloatingPointSlotsStartAtS0) {
  namespace Layout = registers::arm32::darwin;
  auto layout = llvm::cantFail(Layout::CreateLayout());
  auto description = layout.GetSchema();
  const auto s0 = description->Find("s0")->id;
  const auto s31 = description->Find("s31")->id;
  std::array<uint8_t, sizeof(Layout::FPU)> bytes{};
  llvm::support::endian::write32le(bytes.data(), 0x3f800000);
  llvm::support::endian::write32le(bytes.data() + 31 * sizeof(uint32_t),
                                   0x40000000);

  auto first = layout.Read(s0, {{Layout::buffer::FPR, bytes}});
  ASSERT_THAT_EXPECTED(first, Succeeded());
  EXPECT_EQ(first->GetAsFloat(), 1.0f);
  auto last = layout.Read(s31, {{Layout::buffer::FPR, bytes}});
  ASSERT_THAT_EXPECTED(last, Succeeded());
  EXPECT_EQ(last->GetAsFloat(), 2.0f);

  ASSERT_THAT_ERROR(
      layout.Write(s0, RegisterValue(3.0f), {{Layout::buffer::FPR, bytes}}),
      Succeeded());
  EXPECT_EQ(llvm::support::endian::read32le(bytes.data()), 0x40400000u);
  EXPECT_EQ(
      llvm::support::endian::read32le(bytes.data() + 31 * sizeof(uint32_t)),
      0x40000000u);

  const auto *exception = description->Find("exception");
  ASSERT_NE(exception, nullptr);
  EXPECT_EQ(exception->id, RegisterID{registers::arm32::id::exc_exception});
  EXPECT_EQ(exception, description->FindByNumber(lldb::eRegisterKindLLDB, 50));
}

TEST(RegisterLayoutDarwinTest, Arm64AliasesUseTheSameSavedVectorSlot) {
  namespace Layout = registers::arm64::darwin;
  auto layout = llvm::cantFail(Layout::CreateLayout());
  auto description = layout.GetSchema();
  for (const char *name : {"v31", "s31", "d31"}) {
    const auto *reg = description->Find(name);
    ASSERT_NE(reg, nullptr);
    const auto *location = layout.Find(reg->id);
    ASSERT_NE(location, nullptr);
    ASSERT_EQ(location->GetMappings().size(), 1u);
    EXPECT_EQ(location->GetMappings().front().buffer, Layout::buffer::FPR);
    EXPECT_EQ(location->GetMappings().front().byte_offset,
              31 * sizeof(Layout::VReg));
    EXPECT_EQ(location->GetMappings().front().byte_size, reg->byte_size);
  }
  EXPECT_EQ(layout.GetBufferSize(Layout::buffer::DBG), sizeof(Layout::DBG));
}

TEST(RegisterLayoutDarwinTest, Riscv32UsesTheMachProgramCounterSlot) {
  namespace Layout = registers::riscv::darwin;
  auto layout = llvm::cantFail(Layout::CreateLayout());
  auto description = layout.GetSchema();
  std::array<uint8_t, sizeof(Layout::GPR)> bytes{};
  llvm::support::endian::write32le(bytes.data() + offsetof(Layout::GPR, pc),
                                   0x12345678);
  const auto *pc_reg = description->Find("pc");
  ASSERT_NE(pc_reg, nullptr);
  EXPECT_EQ(pc_reg->id, RegisterID{registers::riscv::id::gpr_pc});
  EXPECT_EQ(pc_reg, description->FindByNumber(lldb::eRegisterKindLLDB, 32));
  auto pc = layout.Read(pc_reg->id, {{Layout::buffer::GPR, bytes}});
  ASSERT_THAT_EXPECTED(pc, Succeeded());
  EXPECT_EQ(pc->GetAsUInt32(), 0x12345678u);
}
