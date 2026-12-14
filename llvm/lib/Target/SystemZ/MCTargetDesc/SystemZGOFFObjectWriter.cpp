//===- SystemZGOFFObjectWriter.cpp - SystemZ GOFF writer ------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "MCTargetDesc/SystemZMCFixups.h"
#include "MCTargetDesc/SystemZMCTargetDesc.h"
#include "SystemZMCAsmInfo.h"
#include "llvm/MC/MCGOFFObjectWriter.h"
#include <memory>

using namespace llvm;

namespace {
class SystemZGOFFObjectWriter : public MCGOFFObjectTargetWriter {
public:
  SystemZGOFFObjectWriter(bool Is64Bit);

  unsigned getRelocType(const MCValue &Target,
                        const MCFixup &Fixup) const override;
};
} // end anonymous namespace

SystemZGOFFObjectWriter::SystemZGOFFObjectWriter(bool Is64Bit)
    : MCGOFFObjectTargetWriter(Is64Bit) {}

unsigned SystemZGOFFObjectWriter::getRelocType(const MCValue &Target,
                                               const MCFixup &Fixup) const {
  switch (Target.getSpecifier()) {
  case SystemZ::S_RCon:
    return Reloc_Type_RCon;
  case SystemZ::S_VCon:
    return Reloc_Type_VCon;
  case SystemZ::S_QCon:
    return Reloc_Type_QCon;
  case SystemZ::S_JCon:
    return Reloc_Type_JCon;
  case SystemZ::S_None:
    if (Fixup.isPCRel())
      return Reloc_Type_RICon;
    if (Fixup.getKind() == SystemZ::FK_390_S20Imm)
      return Reloc_Type_LDCon;
    return Reloc_Type_ACon;
  }
  llvm_unreachable("Modifier not supported");
}

std::unique_ptr<MCObjectTargetWriter>
llvm::createSystemZGOFFObjectWriter(bool Is64Bit) {
  return std::make_unique<SystemZGOFFObjectWriter>(Is64Bit);
}
