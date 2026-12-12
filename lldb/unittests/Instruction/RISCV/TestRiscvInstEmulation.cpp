//===-- TestRiscvInstEmulation.cpp ----------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "gtest/gtest.h"

#include "Plugins/UnwindAssembly/InstEmulation/UnwindAssemblyInstEmulation.h"

#include "lldb/Core/AddressRange.h"
#include "lldb/Symbol/UnwindPlan.h"
#include "lldb/Utility/ArchSpec.h"

#include "Plugins/Disassembler/LLVMC/DisassemblerLLVMC.h"
#include "Plugins/Instruction/RISCV/EmulateInstructionRISCV.h"
#include "Utility/RISCV_DWARF_Registers.h"
#include "llvm/Support/TargetSelect.h"

using namespace lldb;
using namespace lldb_private;

class TestRiscvInstEmulation : public testing::Test {
public:
  static void SetUpTestCase();
  static void TearDownTestCase();

protected:
};

void TestRiscvInstEmulation::SetUpTestCase() {
  llvm::InitializeAllTargets();
  llvm::InitializeAllAsmPrinters();
  llvm::InitializeAllTargetMCs();
  llvm::InitializeAllDisassemblers();
  DisassemblerLLVMC::Initialize();
  EmulateInstructionRISCV::Initialize();
}

void TestRiscvInstEmulation::TearDownTestCase() {
  DisassemblerLLVMC::Terminate();
  EmulateInstructionRISCV::Terminate();
}

TEST_F(TestRiscvInstEmulation, TestSimpleRiscvFunction) {
  ArchSpec arch("riscv64-unknown-linux-gnu");
  // Enable compressed instruction support (RVC extension).
  arch.SetFlags(ArchSpec::eRISCV_rvc);
  std::unique_ptr<UnwindAssemblyInstEmulation> engine(
      static_cast<UnwindAssemblyInstEmulation *>(
          UnwindAssemblyInstEmulation::CreateInstance(arch)));
  ASSERT_NE(nullptr, engine);

  // RISC-V function with compressed and uncompressed instructions
  //   0x0000: 1141          addi    sp, sp, -0x10
  //   0x0002: e406          sd      ra, 0x8(sp)
  //   0x0004: e022          sd      s0, 0x0(sp)
  //   0x0006: 0800          addi    s0, sp, 0x10
  //   0x0008: 00000537      lui     a0, 0x0
  //   0x000C: 00050513      mv      a0, a0
  //   0x0010: 00000097      auipc   ra, 0x0
  //   0x0014: 000080e7      jalr    ra <main+0x10>
  //   0x0018: 4501          li      a0, 0x0
  //   0x001A: ff040113      addi    sp, s0, -0x10
  //   0x001E: 60a2          ld      ra, 0x8(sp)
  //   0x0020: 6402          ld      s0, 0x0(sp)
  //   0x0022: 0141          addi    sp, sp, 0x10
  //   0x0024: 8082          ret
  uint8_t data[] = {// 0x0000: 1141          addi sp, sp, -0x10
                    0x41, 0x11,
                    // 0x0002: e406          sd ra, 0x8(sp)
                    0x06, 0xE4,
                    // 0x0004: e022          sd s0, 0x0(sp)
                    0x22, 0xE0,
                    // 0x0006: 0800          addi s0, sp, 0x10
                    0x00, 0x08,
                    // 0x0008: 00000537      lui a0, 0x0
                    0x37, 0x05, 0x00, 0x00,
                    // 0x000C: 00050513      mv a0, a0
                    0x13, 0x05, 0x05, 0x00,
                    // 0x0010: 00000097      auipc ra, 0x0
                    0x97, 0x00, 0x00, 0x00,
                    // 0x0014: 000080e7      jalr ra <main+0x10>
                    0xE7, 0x80, 0x00, 0x00,
                    // 0x0018: 4501          li a0, 0x0
                    0x01, 0x45,
                    // 0x001A: ff040113      addi sp, s0, -0x10
                    0x13, 0x01, 0x04, 0xFF,
                    // 0x001E: 60a2          ld ra, 0x8(sp)
                    0xA2, 0x60,
                    // 0x0020: 6402          ld s0, 0x0(sp)
                    0x02, 0x64,
                    // 0x0022: 0141          addi sp, sp, 0x10
                    0x41, 0x01,
                    // 0x0024: 8082          ret
                    0x82, 0x80};

  // Expected UnwindPlan (prologue only - emulation stops after frame setup):
  // row[0]:    0:  CFA=sp+0   => fp= <same>        ra= <same>
  // row[1]:    2:  CFA=sp+16  => fp= <same>        ra= <same>      (after stack
  // allocation) row[2]:    4:  CFA=sp+16  => fp= <same>        ra=[CFA-8]
  // (after saving ra) row[3]:    6:  CFA=sp+16  => fp=[CFA-16]       ra=[CFA-8]
  // (after saving s0/fp) row[4]:    8:  CFA=s0+0   => fp=[CFA-16] ra=[CFA-8]
  // (after setting frame pointer: s0=sp+16)

  const UnwindPlan::Row *row;
  AddressRange sample_range;
  UnwindPlan unwind_plan(eRegisterKindDWARF);
  UnwindPlan::Row::AbstractRegisterLocation regloc;
  sample_range = AddressRange(0x1000, sizeof(data));

  EXPECT_TRUE(engine->GetNonCallSiteUnwindPlanFromAssembly(
      sample_range, data, sizeof(data), unwind_plan));
  EXPECT_EQ(eRegisterKindDWARF, unwind_plan.GetRegisterKind());

  // CFA=sp+0 => fp=<same> ra=<same>.
  row = unwind_plan.GetRowForFunctionOffset(0);
  EXPECT_EQ(0, row->GetOffset());
  EXPECT_EQ(riscv_dwarf::dwarf_gpr_sp, row->GetCFAValue().GetRegisterNumber());
  EXPECT_TRUE(row->GetCFAValue().IsRegisterPlusOffset() == true);
  EXPECT_EQ(0, row->GetCFAValue().GetOffset());

  EXPECT_TRUE(row->GetRegisterInfo(riscv_dwarf::dwarf_gpr_fp, regloc));
  EXPECT_TRUE(regloc.IsSame());

  EXPECT_TRUE(row->GetRegisterInfo(riscv_dwarf::dwarf_gpr_ra, regloc));
  EXPECT_TRUE(regloc.IsSame());

  // CFA=sp+16 => fp=<same> ra=<same>.
  row = unwind_plan.GetRowForFunctionOffset(2);
  EXPECT_EQ(2, row->GetOffset());
  EXPECT_EQ(riscv_dwarf::dwarf_gpr_sp, row->GetCFAValue().GetRegisterNumber());
  EXPECT_TRUE(row->GetCFAValue().IsRegisterPlusOffset() == true);
  EXPECT_EQ(16, row->GetCFAValue().GetOffset());

  EXPECT_TRUE(row->GetRegisterInfo(riscv_dwarf::dwarf_gpr_fp, regloc));
  EXPECT_TRUE(regloc.IsSame());

  EXPECT_TRUE(row->GetRegisterInfo(riscv_dwarf::dwarf_gpr_ra, regloc));
  EXPECT_TRUE(regloc.IsSame());

  // CFA=sp+16 => fp=<same> ra=[CFA-8].
  row = unwind_plan.GetRowForFunctionOffset(4);
  EXPECT_EQ(4, row->GetOffset());
  EXPECT_EQ(riscv_dwarf::dwarf_gpr_sp, row->GetCFAValue().GetRegisterNumber());
  EXPECT_TRUE(row->GetCFAValue().IsRegisterPlusOffset() == true);
  EXPECT_EQ(16, row->GetCFAValue().GetOffset());

  EXPECT_TRUE(row->GetRegisterInfo(riscv_dwarf::dwarf_gpr_fp, regloc));
  EXPECT_TRUE(regloc.IsSame());

  EXPECT_TRUE(row->GetRegisterInfo(riscv_dwarf::dwarf_gpr_ra, regloc));
  EXPECT_TRUE(regloc.IsAtCFAPlusOffset());
  EXPECT_EQ(-8, regloc.GetOffset());

  // CFA=sp+16 => fp=[CFA-16] ra=[CFA-8]
  row = unwind_plan.GetRowForFunctionOffset(6);
  EXPECT_EQ(6, row->GetOffset());
  EXPECT_EQ(riscv_dwarf::dwarf_gpr_sp, row->GetCFAValue().GetRegisterNumber());
  EXPECT_TRUE(row->GetCFAValue().IsRegisterPlusOffset() == true);
  EXPECT_EQ(16, row->GetCFAValue().GetOffset());

  EXPECT_TRUE(row->GetRegisterInfo(riscv_dwarf::dwarf_gpr_fp, regloc));
  EXPECT_TRUE(regloc.IsAtCFAPlusOffset());
  EXPECT_EQ(-16, regloc.GetOffset());

  EXPECT_TRUE(row->GetRegisterInfo(riscv_dwarf::dwarf_gpr_ra, regloc));
  EXPECT_TRUE(regloc.IsAtCFAPlusOffset());
  EXPECT_EQ(-8, regloc.GetOffset());

  // CFA=s0+0 => fp=[CFA-16] ra=[CFA-8]
  // s0 = sp + 16, so switching CFA to s0 does not change the effective
  // locations.
  row = unwind_plan.GetRowForFunctionOffset(8);
  EXPECT_EQ(8, row->GetOffset());
  EXPECT_EQ(riscv_dwarf::dwarf_gpr_fp, row->GetCFAValue().GetRegisterNumber());
  EXPECT_TRUE(row->GetCFAValue().IsRegisterPlusOffset() == true);
  EXPECT_EQ(0, row->GetCFAValue().GetOffset());

  EXPECT_TRUE(row->GetRegisterInfo(riscv_dwarf::dwarf_gpr_fp, regloc));
  EXPECT_TRUE(regloc.IsAtCFAPlusOffset());
  EXPECT_EQ(-16, regloc.GetOffset());

  EXPECT_TRUE(row->GetRegisterInfo(riscv_dwarf::dwarf_gpr_ra, regloc));
  EXPECT_TRUE(regloc.IsAtCFAPlusOffset());
  EXPECT_EQ(-8, regloc.GetOffset());
}

// Store-conditional instructions can appear outside of a recognized
// LR/SC sequence: trap handlers issue a lone SC to drop any dangling
// reservation, and the unwinder visits every instruction of a well-formed
// LR/SC loop linearly. Emulating them must not abort.
TEST_F(TestRiscvInstEmulation, TestStoreConditional) {
  ArchSpec arch("riscv64-unknown-linux-gnu");
  std::unique_ptr<UnwindAssemblyInstEmulation> engine(
      static_cast<UnwindAssemblyInstEmulation *>(
          UnwindAssemblyInstEmulation::CreateInstance(arch)));
  ASSERT_NE(nullptr, engine);

  uint8_t data[] = {// 0x00: addi sp, sp, -16
                    0x13, 0x01, 0x01, 0xff,
                    // 0x04: sd ra, 8(sp)
                    0x23, 0x34, 0x11, 0x00,
                    // 0x08: sd s0, 0(sp)
                    0x23, 0x30, 0x81, 0x00,
                    // 0x0C: sc.w t0, t0, (t0)
                    0xaf, 0xa2, 0x52, 0x18,
                    // 0x10: lr.w a5, (s0)
                    0xaf, 0x27, 0x04, 0x10,
                    // 0x14: bnez a5, 0x20
                    0x63, 0x96, 0x07, 0x00,
                    // 0x18: sc.w a3, a4, (s0)
                    0xaf, 0x26, 0xe4, 0x18,
                    // 0x1C: bnez a3, 0x10
                    0xe3, 0x9a, 0x06, 0xfe,
                    // 0x20: sc.d t0, t0, (t0)
                    0xaf, 0xb2, 0x52, 0x18,
                    // 0x24: ld ra, 8(sp)
                    0x83, 0x30, 0x81, 0x00,
                    // 0x28: ld s0, 0(sp)
                    0x03, 0x34, 0x01, 0x00,
                    // 0x2C: addi sp, sp, 16
                    0x13, 0x01, 0x01, 0x01,
                    // 0x30: ret
                    0x67, 0x80, 0x00, 0x00};

  AddressRange sample_range(0x1000, sizeof(data));
  UnwindPlan unwind_plan(eRegisterKindDWARF);
  UnwindPlan::Row::AbstractRegisterLocation regloc;

  EXPECT_TRUE(engine->GetNonCallSiteUnwindPlanFromAssembly(
      sample_range, data, sizeof(data), unwind_plan));

  // The state established by the prologue is unchanged past the SC
  // instructions.
  const UnwindPlan::Row *row = unwind_plan.GetRowForFunctionOffset(0x24);
  ASSERT_NE(nullptr, row);
  EXPECT_EQ(riscv_dwarf::dwarf_gpr_sp, row->GetCFAValue().GetRegisterNumber());
  EXPECT_TRUE(row->GetCFAValue().IsRegisterPlusOffset());
  EXPECT_EQ(16, row->GetCFAValue().GetOffset());

  EXPECT_TRUE(row->GetRegisterInfo(riscv_dwarf::dwarf_gpr_ra, regloc));
  EXPECT_TRUE(regloc.IsAtCFAPlusOffset());
  EXPECT_EQ(-8, regloc.GetOffset());

  EXPECT_TRUE(row->GetRegisterInfo(riscv_dwarf::dwarf_gpr_fp, regloc));
  EXPECT_TRUE(regloc.IsAtCFAPlusOffset());
  EXPECT_EQ(-16, regloc.GetOffset());

  // The epilogue was reached and emulated.
  row = unwind_plan.GetRowForFunctionOffset(0x30);
  ASSERT_NE(nullptr, row);
  EXPECT_EQ(riscv_dwarf::dwarf_gpr_sp, row->GetCFAValue().GetRegisterNumber());
  EXPECT_TRUE(row->GetCFAValue().IsRegisterPlusOffset());
  EXPECT_EQ(0, row->GetCFAValue().GetOffset());
}
