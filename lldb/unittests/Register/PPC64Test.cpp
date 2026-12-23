//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Register/PPC64/FreeBSD.h"
#include "lldb/Register/PPC64/Schema.h"
#include "llvm/Testing/Support/Error.h"
#include "gtest/gtest.h"

using namespace lldb;
using namespace lldb_private;
using namespace lldb_private::registers::ppc64;
using namespace lldb_private::registers::ppc64::freebsd;
using namespace llvm;

TEST(PPC64Test, ELFNumbersAndAvailability) {
  for (auto order : {eByteOrderBig, eByteOrderLittle}) {
    auto scalar = cantFail(CreateSchema(
        {order, registers::ppc64::Numbering::ELF, VectorState::None,
         registers::ppc64::Presentation::PPC64}));
    auto full = cantFail(CreateSchema({order}));
    for (const auto &reg : scalar->GetRegisters()) {
      ASSERT_NE(full->Find(reg.name), nullptr);
      EXPECT_EQ(reg.id, full->Find(reg.name)->id);
    }
    EXPECT_EQ(scalar->GetRegisters().size(), 70u);
    EXPECT_EQ(scalar->FindByNumber(eRegisterKindDWARF, 65)->id, id::LR);
    EXPECT_EQ(scalar->FindByNumber(eRegisterKindEHFrame, 68)->id, id::CR);
    EXPECT_EQ(scalar->FindByName("sp")->id, id::R(1));
    EXPECT_EQ(
        scalar->FindByNumber(eRegisterKindGeneric, LLDB_REGNUM_GENERIC_ARG8)
            ->id,
        id::R(10));
    EXPECT_EQ(scalar->GetIndex(id::PC), order == eByteOrderBig ? 36u : 32u);
    EXPECT_FALSE(scalar->Find(id::VR(0)));
    auto vmx = cantFail(
        CreateSchema({order, registers::ppc64::Numbering::ELF, VectorState::VMX,
                      registers::ppc64::Presentation::PPC64}));
    EXPECT_TRUE(vmx->Find(id::VR(31)));
    for (auto index : {0u, 31u, 32u, 63u})
      EXPECT_FALSE(vmx->Find(id::VS(index)));
    EXPECT_TRUE(vmx->Find(id::VR(31))->invalidate_registers.empty());
    auto vsx = cantFail(
        CreateSchema({order, registers::ppc64::Numbering::ELF, VectorState::VSX,
                      registers::ppc64::Presentation::PPC64}));
    EXPECT_EQ(vsx->Find(id::VS(63))->invalidate_registers,
              std::vector<RegisterID>{id::VR(31)});
    EXPECT_EQ(vsx->Find(id::F(0))->invalidate_registers,
              std::vector<RegisterID>{id::VS(0)});
  }
}

TEST(PPC64Test, FreeBSDRegisterSets) {
  for (auto order : {eByteOrderBig, eByteOrderLittle}) {
    auto layout = cantFail(
        registers::ppc64::freebsd::CreateLayout({order, VectorState::VSX}));
    uint8_t gp[296] = {}, fp[264] = {}, extra[256] = {}, vmx[528] = {};
    const bool big = order == eByteOrderBig;
    gp[36 * 8 + (big ? 7 : 0)] = 42;
    vmx[520 + (big ? 3 : 0)] = 43;
    vmx[524 + (big ? 3 : 0)] = 44;
    EXPECT_EQ(cantFail(layout.Read(id::PC, {{buffer::GPR, gp}})).GetAsUInt64(),
              42u);
    EXPECT_EQ(
        cantFail(layout.Read(id::VRSAVE, {{buffer::VMX, vmx}})).GetAsUInt32(),
        43u);
    EXPECT_EQ(
        cantFail(layout.Read(id::VSCR, {{buffer::VMX, vmx}})).GetAsUInt32(),
        44u);
    fp[8] = 0x11;
    extra[8] = 0x22;
    auto value = cantFail(
        layout.Read(id::VS(1), {{buffer::FPR, fp}, {buffer::VSX, extra}}));
    EXPECT_EQ(static_cast<const uint8_t *>(value.GetBytes())[0],
              big ? 0x11 : 0x22);
    EXPECT_EQ(static_cast<const uint8_t *>(value.GetBytes())[8],
              big ? 0x22 : 0x11);
    EXPECT_THAT_EXPECTED(layout.Read(id::VS(1), {{buffer::FPR, fp}}), Failed());
    EXPECT_THAT_EXPECTED(layout.Read(id::VS(1), {{buffer::VSX, extra}}),
                         Failed());
    EXPECT_THAT_ERROR(layout.Write(id::VS(2), value,
                                   {{buffer::FPR, fp}, {buffer::VSX, extra}}),
                      Succeeded());
    EXPECT_EQ(fp[16], 0x11);
    EXPECT_EQ(extra[16], 0x22);
    EXPECT_THAT_ERROR(layout.Write(id::VS(63), value, {{buffer::VMX, vmx}}),
                      Succeeded());
    auto alias = cantFail(layout.Read(id::VR(31), {{buffer::VMX, vmx}}));
    EXPECT_EQ(static_cast<const uint8_t *>(alias.GetBytes())[0],
              static_cast<const uint8_t *>(value.GetBytes())[0]);
    EXPECT_EQ(static_cast<const uint8_t *>(alias.GetBytes())[8],
              static_cast<const uint8_t *>(value.GetBytes())[8]);
    EXPECT_EQ(vmx[512], 0u);
  }
}

TEST(PPC64Test, VSXCanBeSavedWithoutVMX) {
  auto layout = cantFail(registers::ppc64::freebsd::CreateLayout(
      {eByteOrderLittle, VectorState::VSXWithoutVMX, Presentation::PowerPC}));
  EXPECT_FALSE(layout.GetSchema()->Find(id::VR(0)));
  EXPECT_FALSE(layout.GetSchema()->Find(id::VS(32)));
  uint8_t fp[264] = {}, extra[256] = {};
  extra[31 * 8] = 0xab;
  auto value = cantFail(
      layout.Read(id::VS(31), {{buffer::FPR, fp}, {buffer::VSX, extra}}));
  EXPECT_EQ(static_cast<const uint8_t *>(value.GetBytes())[0], 0xab);
}
