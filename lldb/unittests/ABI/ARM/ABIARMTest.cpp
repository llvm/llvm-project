//===-- ABIARMTest.cpp   --------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Plugins/ABI/ARM/ABIMacOSX_arm.h"
#include "Plugins/ABI/ARM/ABISysV_arm.h"
#include "lldb/Register/ARM32/DWARF.h"
#include "lldb/Register/ParsedRegister.h"
#include "lldb/Utility/ArchSpec.h"
#include "llvm/Support/TargetSelect.h"
#include "gtest/gtest.h"

using namespace lldb_private;

TEST(ABIARMTest, AugmentUserAndBankedRegisters) {
  LLVMInitializeARMTargetInfo();
  LLVMInitializeARMTargetMC();
  namespace dwarf = registers::arm32::dwarf;
  for (auto abi :
       {ABISysV_arm::CreateInstance({}, ArchSpec("arm-linux")),
        ABIMacOSX_arm::CreateInstance({}, ArchSpec("arm-apple-ios"))}) {
    ASSERT_TRUE(abi);
    std::vector<ParsedRegister> regs(6);
    regs[0].name = "r7";
    regs[1].name = "r11";
    regs[2].name = "r13";
    regs[3].name = "sp_svc";
    regs[4].name = "d31";
    regs[5].name = "r0";
    regs[5].regnum_dwarf = 999;
    abi->AugmentRegisterInfo(regs);
    EXPECT_EQ(regs[0].regnum_generic,
              static_cast<uint32_t>(LLDB_REGNUM_GENERIC_FP));
    EXPECT_EQ(regs[1].regnum_generic, LLDB_INVALID_REGNUM);
    EXPECT_EQ(regs[2].regnum_dwarf, dwarf::sp);
    EXPECT_EQ(regs[3].regnum_dwarf, dwarf::r13_svc);
    EXPECT_EQ(regs[3].regnum_ehframe, LLDB_INVALID_REGNUM);
    EXPECT_EQ(regs[4].regnum_dwarf, dwarf::d31);
    EXPECT_EQ(regs[5].regnum_dwarf, 999u);
  }
}
