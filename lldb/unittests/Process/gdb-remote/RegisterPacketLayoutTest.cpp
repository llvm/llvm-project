//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Plugins/Process/gdb-remote/RegisterPacketLayout.h"
#include "Plugins/Process/Linux/RegisterPacketOffsets_riscv64.h"
#include "lldb/Register/PPC64/FreeBSD.h"
#include "llvm/Testing/Support/Error.h"
#include "gtest/gtest.h"

using namespace lldb_private;
using namespace lldb_private::process_gdb_remote;
using namespace llvm;

namespace {
RegisterDescriptor Register(const char *name, RegisterID id, uint32_t size) {
  RegisterDescriptor result;
  result.id = id;
  result.name = name;
  result.byte_size = size;
  // An external number is neither the ID nor the packet index. Aliases may
  // even share this number; packet relationships must still use actual IDs.
  result.numbers[lldb::eRegisterKindLLDB] = 500;
  return result;
}
std::shared_ptr<const RegisterSchema>
Description(std::vector<RegisterDescriptor> registers) {
  return std::make_shared<RegisterSchema>(
      cantFail(RegisterSchema::Build(std::move(registers))));
}
} // namespace

TEST(RegisterPacketLayoutTest, FreeBSDPPC64NativeRegisterOrder) {
  using namespace registers::ppc64;
  for (auto order : {lldb::eByteOrderBig, lldb::eByteOrderLittle}) {
    for (auto vectors :
         {VectorState::None, VectorState::VMX, VectorState::VSX}) {
      SCOPED_TRACE(order);
      SCOPED_TRACE(static_cast<int>(vectors));
      auto layout =
          cantFail(registers::ppc64::freebsd::CreateLayout({order, vectors}));
      auto schema = layout.GetSchema();
      auto packet = cantFail(RegisterPacketLayout::Create(
          schema, schema->GetUserRegisters(), order));
      // The kernel always stores pc last. On the wire it follows r31 on LE.
      EXPECT_EQ(schema->Find("msr"), nullptr);
      EXPECT_EQ(packet.GetWireNumber(id::PC),
                order == lldb::eByteOrderBig ? 36u : 32u);
      EXPECT_EQ(packet.GetWireNumber(id::LR), 34u);
      EXPECT_EQ(packet.GetWireNumber(id::FPSCR), 69u);
      if (vectors == VectorState::None) {
        EXPECT_EQ(packet.GetEntries().size(), 70u);
        EXPECT_EQ(packet.GetWireNumber(id::VR(0)), std::nullopt);
      } else {
        EXPECT_EQ(packet.GetEntries().size(),
                  vectors == VectorState::VSX ? 168u : 104u);
        EXPECT_EQ(packet.GetWireNumber(id::VR(0)), 70u);
        EXPECT_EQ(packet.GetWireNumber(id::VRSAVE), 103u);
      }
      if (vectors == VectorState::VSX) {
        EXPECT_EQ(packet.GetWireNumber(id::VS(0)), 104u);
        EXPECT_EQ(packet.GetWireNumber(id::VS(63)), 167u);
      } else {
        EXPECT_EQ(packet.GetWireNumber(id::VS(0)), std::nullopt);
      }
    }
  }
}

TEST(RegisterPacketLayoutTest, ResolvesForwardAliasesWithoutCopyingMetadata) {
  auto high = Register("high", RegisterID{20}, 1);
  high.value_registers = {RegisterID{90}};
  high.value_byte_offset = 1;
  auto full = Register("full", RegisterID{90}, 8);
  full.invalidate_registers = {RegisterID{20}, RegisterID{90}};
  auto description =
      Description({high, Register("pc", RegisterID{42}, 8), full});
  auto packet = RegisterPacketLayout::Create(
      description, {RegisterID{20}, RegisterID{42}, RegisterID{90}},
      lldb::eByteOrderLittle);
  ASSERT_THAT_EXPECTED(packet, Succeeded());
  EXPECT_EQ(packet->GetByteSize(), 16u);
  EXPECT_FALSE(packet->GetEntries()[0].primary);
  EXPECT_EQ(packet->GetEntries()[0].id, RegisterID{20u});
  EXPECT_EQ(packet->GetEntries()[0].byte_offset, 9u);
  EXPECT_EQ(packet->GetEntries()[1].byte_offset, 0u);
  EXPECT_EQ(packet->GetEntries()[2].byte_offset, 8u);
  EXPECT_EQ(packet->GetWireNumber(RegisterID{90}), 2u);
  EXPECT_EQ(packet->GetWireNumbers(
                description->Find(RegisterID{90})->invalidate_registers),
            (std::vector<uint32_t>{0, 2}));
  // Projecting a relationship leaves its canonical IDs untouched.
  EXPECT_EQ(description->Find(RegisterID{20})->value_registers.front(),
            RegisterID{90u});
  EXPECT_EQ(description->Find(RegisterID{20})->numbers[lldb::eRegisterKindLLDB],
            500u);
  auto moved = std::move(*packet);
  auto copy = moved;
  description.reset();
  EXPECT_EQ(copy.GetSchema().Find(RegisterID{20})->name, "high");
  EXPECT_EQ(moved.GetWireNumber(RegisterID{90}), 2u);
}

TEST(RegisterPacketLayoutTest, AliasPositionsUseTargetByteOrder) {
  auto byte = Register("byte", RegisterID{9}, 1);
  byte.value_registers = {RegisterID{5}};
  byte.value_byte_offset = 1;
  auto description = Description({byte, Register("full", RegisterID{5}, 8)});
  auto little = RegisterPacketLayout::Create(
      description, {RegisterID{9}, RegisterID{5}}, lldb::eByteOrderLittle);
  auto big = RegisterPacketLayout::Create(
      description, {RegisterID{9}, RegisterID{5}}, lldb::eByteOrderBig);
  ASSERT_THAT_EXPECTED(little, Succeeded());
  ASSERT_THAT_EXPECTED(big, Succeeded());
  EXPECT_EQ(little->GetEntries()[0].byte_offset, 1u);
  EXPECT_EQ(big->GetEntries()[0].byte_offset, 6u);
}

TEST(RegisterPacketLayoutTest, RejectsCyclesAndOutOfBoundsAliases) {
  auto first = Register("a", RegisterID{9}, 8);
  auto second = Register("b", RegisterID{5}, 8);
  first.value_registers = {RegisterID{5}};
  second.value_registers = {RegisterID{9}};
  // Cycles are rejected before a description can reach packet placement.
  EXPECT_THAT_EXPECTED(RegisterSchema::Build({first, second}), Failed());
  second.value_registers.clear();
  first.value_byte_offset = 1;
  EXPECT_THAT_EXPECTED(RegisterSchema::Build({first, second}), Failed());
}

TEST(RegisterPacketLayoutTest,
     InvisibleParentsAndCompositesHaveOwnPacketSlots) {
  auto first = Register("a", RegisterID{10}, 4);
  first.value_registers = {RegisterID{99}};
  auto combined = Register("both", RegisterID{30}, 8);
  combined.value_registers = {RegisterID{10}, RegisterID{20}};
  auto description =
      Description({first, Register("b", RegisterID{20}, 4), combined,
                   Register("hidden", RegisterID{99}, 4)});
  auto packet = RegisterPacketLayout::Create(
      description, {RegisterID{10}, RegisterID{20}, RegisterID{30}},
      lldb::eByteOrderLittle);
  ASSERT_THAT_EXPECTED(packet, Succeeded());
  EXPECT_TRUE(packet->GetEntries()[0].primary);
  EXPECT_TRUE(packet->GetEntries()[2].primary);
  EXPECT_EQ(packet->GetEntries()[2].byte_offset, 8u);
  EXPECT_EQ(packet->GetByteSize(), 16u);
  EXPECT_EQ(packet->GetWireNumber(RegisterID{99}), std::nullopt);
  EXPECT_TRUE(packet->GetWireNumbers(first.value_registers).empty());
}

TEST(RegisterPacketLayoutTest, ValidatesVisibilityAndPreservesEmptyProjection) {
  auto description = Description({Register("value", RegisterID{91}, 8)});
  EXPECT_THAT_EXPECTED(RegisterPacketLayout::Create(
                           description, {RegisterID{91}, RegisterID{91}},
                           lldb::eByteOrderLittle),
                       Failed());
  EXPECT_THAT_EXPECTED(RegisterPacketLayout::Create(description,
                                                    {RegisterID{3}},
                                                    lldb::eByteOrderLittle),
                       Failed());
  EXPECT_THAT_EXPECTED(RegisterPacketLayout::Create(description,
                                                    {RegisterID{91}},
                                                    lldb::eByteOrderInvalid),
                       Failed());
  auto empty =
      RegisterPacketLayout::Create(description, {}, lldb::eByteOrderLittle);
  ASSERT_THAT_EXPECTED(empty, Succeeded());
  EXPECT_TRUE(empty->GetEntries().empty());
  EXPECT_EQ(empty->GetByteSize(), 0u);
}

TEST(RegisterPacketLayoutTest, LinuxRISCV64PreservesLegacyWireOffsets) {
  using namespace lldb_private::registers;
  for (auto mask : {riscv::eRegsetMaskDefault, riscv::eRegsetMaskFP}) {
    auto schema = cantFail(riscv::CreateSchema({riscv::XLEN::RV64, mask}));
    auto packet = cantFail(RegisterPacketLayout::Create(
        schema, schema->GetUserRegisters(), lldb::eByteOrderLittle,
        process_linux::GetRISCV64PacketOffsets(*schema)));
    auto entries = packet.GetEntries();
    const bool fp = mask == riscv::eRegsetMaskFP;
    ASSERT_EQ(entries.size(), fp ? 66u : 33u);
    EXPECT_EQ(entries[0].id, riscv::id::PC);
    for (unsigned i = 0; i < 32; ++i)
      EXPECT_EQ(entries[i].byte_offset, i * 8);
    EXPECT_EQ(entries[32].id, riscv::id::X(0));
    EXPECT_EQ(entries[32].byte_offset, 256u);
    EXPECT_EQ(packet.GetByteSize(), fp ? 516u : 264u);
    if (fp) {
      for (unsigned i = 0; i < 32; ++i) {
        EXPECT_EQ(entries[33 + i].id, riscv::id::F(i));
        EXPECT_EQ(entries[33 + i].byte_offset, 256u + i * 8);
      }
      EXPECT_EQ(entries.back().id, riscv::id::FCSR);
      EXPECT_EQ(entries.back().byte_offset, 512u);
    }
  }
}
