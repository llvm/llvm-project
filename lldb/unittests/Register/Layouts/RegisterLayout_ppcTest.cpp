//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Register/PPC32/ID.h"
#include "lldb/Register/PPC32/OpenBSD.h"
#include "lldb/Register/PPC32/FreeBSD.h"
#include "lldb/Register/PPC32/Schema.h"
#include "lldb/Register/PPC64/FreeBSD.h"
#include "lldb/Register/PPC64/ID.h"
#include "lldb/Register/PPC64/Linux.h"
#include "lldb/Register/PPC64/OpenBSD.h"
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

TEST(RegisterLayout_ppcTest, FreeBSD32ValuesIn64BitBigEndianSlots) {
  auto compat = llvm::cantFail(
      registers::ppc32::freebsd::CreateLayout({lldb::eByteOrderBig, 8}));
  auto *pc = compat.GetSchema()->Find("pc");
  ASSERT_NE(pc, nullptr);
  EXPECT_EQ(pc->byte_size, 4u);
  auto *location = compat.Find(pc->id);
  ASSERT_NE(location, nullptr);
  EXPECT_EQ(compat.GetBufferSize(registers::ppc::buffer::GPR), 296u);
  EXPECT_EQ(location->GetMappings()[0].byte_offset, 292u);
  EXPECT_EQ(location->GetMappings()[0].byte_size, 4u);
  auto native32 = llvm::cantFail(
      registers::ppc32::freebsd::CreateLayout({lldb::eByteOrderBig}));
  EXPECT_EQ(native32.GetBufferSize(registers::ppc::buffer::GPR), 148u);
  auto *native_pc = native32.GetSchema()->Find("pc");
  EXPECT_EQ(native32.Find(native_pc->id)->GetMappings()[0].byte_offset, 144u);
  auto generic = llvm::cantFail(registers::ppc32::CreateSchema());
  EXPECT_EQ(native_pc->id, generic->Find("pc")->id);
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

TEST(RegisterLayout_ppcTest, FreeBSDVariantsShareSaveFormats) {
  struct Case {
    const char *triple;
    uint32_t slot_size;
    const char *vector_name;
    bool vsx;
  };
  const Case cases[] = {
      {"powerpc-unknown-freebsd", 4, "v31", false},
      {"powerpc-unknown-freebsd", 8, "v31", false},
      {"powerpc64-unknown-freebsd", 8, "vr31", false},
      {"powerpc64-unknown-freebsd", 8, "vr31", true},
      {"powerpc64le-unknown-freebsd", 8, "vr31", false},
      {"powerpc64le-unknown-freebsd", 8, "vr31", true},
  };

  for (const auto &test : cases) {
    SCOPED_TRACE(test.triple);
    SCOPED_TRACE(test.slot_size);
    SCOPED_TRACE(test.vsx);
    ArchSpec arch(test.triple);
    auto layout = arch.GetMachine() == llvm::Triple::ppc
                      ? llvm::cantFail(registers::ppc32::freebsd::CreateLayout(
                            {arch.GetByteOrder(), test.slot_size}))
                      : llvm::cantFail(registers::ppc64::freebsd::CreateLayout(
                            {arch.GetByteOrder(),
                             test.vsx ? registers::ppc64::VectorState::VSX
                                      : registers::ppc64::VectorState::VMX}));
    EXPECT_EQ(layout.GetBufferSize(registers::ppc::buffer::GPR),
              37u * test.slot_size);
    EXPECT_EQ(layout.GetBufferSize(registers::ppc::buffer::FPR), 33u * 8);
    EXPECT_EQ(layout.GetBufferSize(registers::ppc::buffer::VMX), 528u);
    EXPECT_EQ(layout.GetBufferSize(registers::ppc::buffer::VSX),
              test.vsx ? 256u : 0u);

    const auto *vector = layout.GetSchema()->Find(test.vector_name);
    ASSERT_NE(vector, nullptr);
    const auto *location = layout.Find(vector->id);
    ASSERT_NE(location, nullptr);
    ASSERT_EQ(location->GetMappings().size(), 1u);
    EXPECT_EQ(location->GetMappings()[0].buffer, registers::ppc::buffer::VMX);
    EXPECT_EQ(location->GetMappings()[0].byte_offset, 31u * 16);

    const auto *pc = layout.GetSchema()->Find("pc");
    ASSERT_NE(pc, nullptr);
    location = layout.Find(pc->id);
    ASSERT_NE(location, nullptr);
    const auto adjust = arch.GetByteOrder() == lldb::eByteOrderBig
                            ? test.slot_size - pc->byte_size
                            : 0u;
    EXPECT_EQ(location->GetMappings()[0].byte_offset,
              36u * test.slot_size + adjust);
  }
}

TEST(RegisterLayout_ppcTest, OpenBSDPPC32UsesELFNumbersAndSavedWidths) {
  namespace cpu = registers::ppc32::id;
  namespace format = registers::ppc32::openbsd;
  auto layout = llvm::cantFail(format::CreateLayout());
  auto schema = layout.GetSchema();
  EXPECT_EQ(schema->GetGroups().size(), 2u);
  EXPECT_EQ(schema->GetUserRegisters().size(), 71u);
  EXPECT_EQ(schema->FindByNumber(lldb::eRegisterKindLLDB, 33)->id, cpu::MSR);
  EXPECT_EQ(schema->FindByNumber(lldb::eRegisterKindLLDB, 37)->id, cpu::PC);
  EXPECT_EQ(schema->FindByNumber(lldb::eRegisterKindLLDB, 38)->id, cpu::F(0));
  EXPECT_EQ(
      schema->FindByNumber(lldb::eRegisterKindGeneric, LLDB_REGNUM_GENERIC_PC)
          ->id,
      cpu::PC);
  EXPECT_EQ(
      schema->FindByNumber(lldb::eRegisterKindGeneric, LLDB_REGNUM_GENERIC_RA)
          ->id,
      cpu::LR);
  for (auto kind : {lldb::eRegisterKindDWARF, lldb::eRegisterKindEHFrame}) {
    EXPECT_EQ(schema->FindByNumber(kind, 65)->id, cpu::LR);
    EXPECT_EQ(schema->Find(cpu::PC)->numbers[kind], LLDB_INVALID_REGNUM);
    EXPECT_EQ(schema->Find(cpu::FPSCR)->numbers[kind], LLDB_INVALID_REGNUM);
  }
  std::array<uint8_t, 412> gp{};
  gp[384] = 0x81;
  gp[399] = 0x42;
  std::array<uint8_t, 260> fp{};
  fp[0] = 0x3f;
  fp[1] = 0xf0;
  fp[256] = 0x80;
  fp[259] = 0x42;
  auto read = [&](RegisterID reg) {
    return llvm::cantFail(layout.Read(reg, {{format::buffer::GPR, gp},
                                            {format::buffer::FPR, fp}}))
        .GetAsUInt64();
  };
  EXPECT_EQ(read(cpu::PC), 0x81000000u);
  EXPECT_EQ(read(cpu::LR), 0x42u);
  EXPECT_EQ(read(cpu::FPSCR), 0x80000042u);
  EXPECT_EQ(llvm::cantFail(layout.Read(cpu::F(0), {{format::buffer::FPR, fp}}))
                .GetAsDouble(),
            1.0);
  EXPECT_EQ(layout.Find(cpu::F(0))->GetMappings().front().buffer,
            format::buffer::FPR);
  EXPECT_EQ(schema->Find(cpu::F(0))->byte_size, 8u);
}

TEST(RegisterLayout_ppcTest, OpenBSDPPC64SharesVSXSlots) {
  namespace cpu = registers::ppc64::id;
  auto layout = llvm::cantFail(registers::ppc64::openbsd::CreateLayout());
  auto offset = [&](RegisterID id) {
    return layout.Find(id)->GetMappings().front().byte_offset;
  };
  EXPECT_EQ(layout.GetSchema()->Find(cpu::PC)->byte_size, 8u);
  EXPECT_EQ(offset(cpu::PC), 36u * 8);
  EXPECT_EQ(offset(cpu::F(31)), offset(cpu::VS(31)));
  EXPECT_EQ(offset(cpu::VR(0)), offset(cpu::VS(32)));
  EXPECT_EQ(offset(cpu::VSCR), 64u * 16 + 12);
  EXPECT_EQ(offset(cpu::VRSAVE), 64u * 16 + 20);
}

TEST(RegisterLayout_ppcTest, FreeBSDNativePPC32ExposesOnlySavedGroups) {
  auto native = llvm::cantFail(registers::ppc32::freebsd::CreateLayout(
      {lldb::eByteOrderBig, 8,
       registers::ppc32::freebsd::Presentation::Native}));
  auto schema = native.GetSchema();
  ASSERT_EQ(schema->GetGroups().size(), 2u);
  EXPECT_NE(schema->FindGroup("gpr"), nullptr);
  EXPECT_NE(schema->FindGroup("fpr"), nullptr);
  EXPECT_EQ(schema->FindGroup("vmx"), nullptr);
  EXPECT_FALSE(llvm::is_contained(schema->GetUserRegisters(),
                                  registers::ppc32::id::VR(0)));
}
