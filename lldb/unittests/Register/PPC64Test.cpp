//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Register/PPC64/Schema.h"
#include "llvm/Testing/Support/Error.h"
#include "gtest/gtest.h"

using namespace lldb;
using namespace lldb_private;
using namespace lldb_private::registers::ppc64;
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
