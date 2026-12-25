//===- llvm/unittest/MC/MCInstPrinter.cpp ---------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/MC/MCInstPrinter.h"
#include "llvm/ADT/bit.h"
#include "llvm/MC/MCAsmInfo.h"
#include "llvm/MC/MCInst.h"
#include "llvm/MC/MCInstrInfo.h"
#include "llvm/MC/MCRegisterInfo.h"
#include "llvm/MC/MCTargetOptions.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/Target/TargetOptions.h"
#include "gtest/gtest.h"

using namespace llvm;

namespace {
class MCInstPrinterTest : public ::testing::Test {
public:
  std::unique_ptr<MCRegisterInfo> MRI;
  std::unique_ptr<MCAsmInfo> MAI;
  std::unique_ptr<const MCInstrInfo> MII;
  std::unique_ptr<MCInstPrinter> Printer;

  MCInstPrinterTest() {
    llvm::InitializeAllTargetInfos();
    llvm::InitializeAllTargetMCs();

    StringRef TripleName = "x86_64-pc-linux";
    Triple TT(TripleName);
    std::string ErrorStr;

    const Target *TheTarget = TargetRegistry::lookupTarget(TT, ErrorStr);

    // If we didn't build x86, do not run the test.
    if (!TheTarget)
      return;

    MRI.reset(TheTarget->createMCRegInfo(TT));
    MCTargetOptions MCOptions;
    MAI.reset(TheTarget->createMCAsmInfo(*MRI, TT, MCOptions));
    MII.reset(TheTarget->createMCInstrInfo());
    Printer.reset(TheTarget->createMCInstPrinter(TT, MAI->getAssemblerDialect(),
                                                 *MAI, *MII, *MRI));
  }

  template <typename T> std::string formatHex(T i) {
    std::string Buffer;
    raw_string_ostream OS(Buffer);
    OS << Printer->formatHex(i);
    return Buffer;
  }
};
} // namespace

TEST_F(MCInstPrinterTest, formatHex) {
  if (!Printer)
    GTEST_SKIP();

  EXPECT_EQ("0x1", formatHex<int64_t>(1));
  EXPECT_EQ("0x7fffffffffffffff",
            formatHex(std::numeric_limits<int64_t>::max()));
  EXPECT_EQ("-0x8000000000000000",
            formatHex(std::numeric_limits<int64_t>::min()));
}

TEST(MCInstPrintCompact, FallbackAndOperands) {
  MCInst Nested;
  Nested.setOpcode(99);

  MCInst Inst;
  Inst.setOpcode(123);
  Inst.addOperand(MCOperand());
  Inst.addOperand(MCOperand::createReg(MCRegister()));
  Inst.addOperand(MCOperand::createReg(7));
  Inst.addOperand(MCOperand::createImm(-5));
  Inst.addOperand(MCOperand::createHFPImm(0x3c00));
  Inst.addOperand(MCOperand::createSFPImm(llvm::bit_cast<uint32_t>(1.5f)));
  Inst.addOperand(MCOperand::createDFPImm(llvm::bit_cast<uint64_t>(2.5)));
  Inst.addOperand(MCOperand::createInst(&Nested));
  Inst.addOperand(MCOperand::createInst(nullptr));

  std::string Buffer;
  raw_string_ostream OS(Buffer);
  Inst.printCompact(OS);
  EXPECT_EQ("INST#123(invalid, reg:noreg, reg:7, imm:-5, hfpimm:15360, "
            "sfpimm:1.500000e+00, dfpimm:2.500000e+00, inst:INST#99(), "
            "inst:null)",
            Buffer);
}
