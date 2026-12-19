//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Register/RISCV/DWARF.h"
#include "lldb/Register/RISCV/FreeBSD.h"
#include "lldb/Register/RISCV/Linux.h"
#include "lldb/Register/RISCV/Schema.h"
#include "llvm/Testing/Support/Error.h"
#include "gtest/gtest.h"

using namespace lldb;
using namespace lldb_private;
using namespace lldb_private::registers::riscv;
using namespace llvm;

TEST(RISCV64Test, NamesNumbersAndGroups) {
  for (auto fp : {registers::riscv::eRegsetMaskDefault,
                  registers::riscv::eRegsetMaskFP}) {
    auto schema = cantFail(CreateSchema({XLEN::RV64, fp}));
    ASSERT_EQ(schema->GetRegisters().size(),
              fp == registers::riscv::eRegsetMaskFP ? 66u : 33u);
    ASSERT_EQ(schema->GetGroups().size(),
              fp == registers::riscv::eRegsetMaskFP ? 2u : 1u);
    EXPECT_EQ(schema->Find("ra")->id, id::X(1));
    EXPECT_EQ(schema->Find("sepc"), nullptr);
    for (const auto &group : schema->GetGroups())
      for (RegisterID id : group.registers) {
        const auto *reg = schema->Find(id);
        ASSERT_NE(reg, nullptr);
        EXPECT_EQ(schema->FindByNumber(eRegisterKindLLDB,
                                       reg->numbers[eRegisterKindLLDB]),
                  reg);
      }
    EXPECT_EQ(schema->Find("x0")->constant_value, std::vector<uint8_t>(8));
    EXPECT_EQ(
        schema
            ->FindByNumber(eRegisterKindDWARF, registers::riscv::dwarf::gpr_pc)
            ->id,
        id::PC);
    EXPECT_EQ(
        schema->FindByNumber(eRegisterKindGeneric, LLDB_REGNUM_GENERIC_ARG1)
            ->id,
        id::X(10));
  }
}

TEST(RISCV64Test, LinuxRegsets) {
  auto schema =
      cantFail(CreateSchema({XLEN::RV64, registers::riscv::eRegsetMaskFP}));
  auto layout = cantFail(registers::riscv::linux_::CreateLayout(schema));
  uint8_t gp[256] = {};
  gp[0] = 17;
  gp[8] = 18;
  gp[248] = 19;
  uint8_t fp[264] = {};
  fp[120] = 20;
  fp[256] = 21;
  RegisterBuffer buffers[] = {{buffer::GPR, gp}, {buffer::FPR, fp}};
  EXPECT_EQ(cantFail(layout.Read(id::PC, buffers)).GetAsUInt64(), 17u);
  EXPECT_EQ(cantFail(layout.Read(id::X(1), buffers)).GetAsUInt64(), 18u);
  EXPECT_EQ(cantFail(layout.Read(id::X(31), buffers)).GetAsUInt64(), 19u);
  EXPECT_EQ(cantFail(layout.Read(id::X(0), {})).GetAsUInt64(), 0u);
  EXPECT_EQ(cantFail(layout.Read(id::F(15), buffers)).GetAsUInt64(), 20u);
  EXPECT_EQ(cantFail(layout.Read(id::FCSR, buffers)).GetAsUInt32(), 21u);
  EXPECT_THAT_EXPECTED(layout.Read(id::FCSR, {{buffer::GPR, gp}}), Failed());
  auto integer = cantFail(registers::riscv::linux_::CreateLayout(cantFail(
      CreateSchema({XLEN::RV64, registers::riscv::eRegsetMaskDefault}))));
  EXPECT_THAT_EXPECTED(integer.Read(id::F(15), buffers), Failed());
}

TEST(RISCV64Test, FreeBSDRejectsRV32) {
  auto schema = cantFail(CreateSchema({XLEN::RV32}));
  EXPECT_THAT_EXPECTED(registers::riscv::freebsd::CreateLayout(schema),
                       Failed());
}

TEST(RISCV64Test, SameSchemaDifferentSavedFormats) {
  auto schema =
      cantFail(CreateSchema({XLEN::RV64, registers::riscv::eRegsetMaskFP}));
  auto linux_layout = cantFail(registers::riscv::linux_::CreateLayout(schema));
  auto freebsd = cantFail(registers::riscv::freebsd::CreateLayout(schema));
  uint8_t gp[264] = {};
  gp[0] = 17;
  gp[8] = 18;
  gp[248] = 19;
  uint8_t fp[520] = {};
  fp[8] = 20;
  fp[16] = 21;
  fp[256] = 22;
  fp[512] = 23;
  fp[516] = 0xff;
  RegisterBuffer buffers[] = {{buffer::GPR, gp}, {buffer::FPR, fp}};
  EXPECT_EQ(cantFail(linux_layout.Read(id::PC, buffers)).GetAsUInt64(), 17u);
  EXPECT_EQ(cantFail(freebsd.Read(id::PC, buffers)).GetAsUInt64(), 19u);
  EXPECT_EQ(cantFail(freebsd.Read(id::X(1), buffers)).GetAsUInt64(), 17u);
  EXPECT_EQ(cantFail(freebsd.Read(id::X(2), buffers)).GetAsUInt64(), 18u);
  EXPECT_EQ(cantFail(linux_layout.Read(id::F(1), buffers)).GetAsUInt64(), 20u);
  EXPECT_EQ(cantFail(freebsd.Read(id::F(1), buffers)).GetAsUInt64(), 21u);
  EXPECT_EQ(cantFail(linux_layout.Read(id::FCSR, buffers)).GetAsUInt32(), 22u);
  EXPECT_EQ(cantFail(freebsd.Read(id::FCSR, buffers)).GetAsUInt32(), 23u);
}

TEST(RISCV64Test, FreeBSDNativeWritePreservesUnexposedBytes) {
  auto layout = cantFail(registers::riscv::freebsd::CreateLayout(
      cantFail(CreateSchema({XLEN::RV64, registers::riscv::eRegsetMaskFP}))));
  uint8_t gp[264] = {};
  gp[256] = 42;
  uint8_t fp[520] = {};
  fp[24] = 43;
  fp[516] = 44;
  EXPECT_THAT_ERROR(
      layout.Write(id::PC, RegisterValue(uint64_t(7)), {{buffer::GPR, gp}}),
      Succeeded());
  EXPECT_EQ(gp[248], 7u);
  EXPECT_EQ(gp[256], 42u);
  EXPECT_THAT_ERROR(
      layout.Write(id::F(1), RegisterValue(uint64_t(9)), {{buffer::FPR, fp}}),
      Succeeded());
  EXPECT_THAT_ERROR(
      layout.Write(id::FCSR, RegisterValue(uint32_t(5)), {{buffer::FPR, fp}}),
      Succeeded());
  EXPECT_EQ(fp[16], 9u);
  EXPECT_EQ(fp[24], 43u);
  EXPECT_EQ(fp[512], 5u);
  EXPECT_EQ(fp[516], 44u);
  EXPECT_TRUE(cantFail(layout.GetRequiredBuffers(id::X(0),
                                                 RegisterLayout::Access::Read))
                  .empty());
}
