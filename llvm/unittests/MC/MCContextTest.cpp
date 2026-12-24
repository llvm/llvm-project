//===- MCContextTest.cpp --------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/MC/MCContext.h"
#include "llvm/MC/MCAsmInfo.h"
#include "llvm/MC/MCRegisterInfo.h"
#include "llvm/MC/MCSubtargetInfo.h"
#include "llvm/MC/MCSymbol.h"
#include "llvm/MC/MCTargetOptions.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/TargetParser/Triple.h"
#include "gtest/gtest.h"

using namespace llvm;

namespace {

// The symbol of a directional local label (`1:`) is allocated by the context,
// so reset() must not leave it to be returned for the same label afterwards.
TEST(MCContext, ResetDirectionalLocalSymbols) {
  InitializeAllTargetInfos();
  InitializeAllTargetMCs();

  Triple TT("x86_64-unknown-linux-gnu");
  std::string Error;
  const Target *TheTarget = TargetRegistry::lookupTarget(TT, Error);
  if (!TheTarget)
    GTEST_SKIP();
  std::unique_ptr<MCRegisterInfo> MRI(TheTarget->createMCRegInfo(TT));
  MCTargetOptions MCOptions;
  std::unique_ptr<MCAsmInfo> MAI(
      TheTarget->createMCAsmInfo(*MRI, TT, MCOptions));
  std::unique_ptr<MCSubtargetInfo> STI(
      TheTarget->createMCSubtargetInfo(TT, "", ""));
  ASSERT_TRUE(MRI && MAI && STI);
  MCContext Ctx(TT, *MAI, *MRI, *STI);

  for (int Use = 0; Use < 3; ++Use) {
    SCOPED_TRACE(Use);
    MCSymbol *Sym = Ctx.createDirectionalLocalSymbol(1);
    ASSERT_NE(Sym, nullptr);
    EXPECT_EQ(Ctx.getDirectionalLocalSymbol(1, /*Before=*/true), Sym);
    // A symbol of an earlier use would still have the state it was left in.
    EXPECT_FALSE(Sym->isUsedInReloc());
    Sym->setUsedInReloc();
    Ctx.reset();
  }
}

} // end namespace
