//===-- SparcTargetStreamer.cpp - Sparc Target Streamer Methods -----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file provides Sparc specific target streamer methods.
//
//===----------------------------------------------------------------------===//

#include "SparcTargetStreamer.h"
#include "SparcInstPrinter.h"
#include "SparcMCTargetDesc.h"
#include "llvm/BinaryFormat/ELF.h"
#include "llvm/MC/MCContext.h"
#include "llvm/MC/MCELFObjectWriter.h"
#include "llvm/MC/MCExpr.h"
#include "llvm/MC/MCRegister.h"
#include "llvm/MC/MCRegisterInfo.h"
#include "llvm/MC/MCSubtargetInfo.h"
#include "llvm/MC/MCSymbolELF.h"
#include "llvm/Support/FormattedStream.h"

using namespace llvm;

static unsigned getEFlagsForFeatureSet(const MCSubtargetInfo &STI) {
  unsigned EFlags = 0;

  if (STI.hasFeature(Sparc::FeatureV8Plus))
    EFlags |= ELF::EF_SPARC_32PLUS;

  if (STI.hasFeature(Sparc::FeatureVIS))
    EFlags |= ELF::EF_SPARC_SUN_US1;

  if (STI.hasFeature(Sparc::FeatureVIS2))
    EFlags |= ELF::EF_SPARC_SUN_US3;

  // VIS 3 and other ISA extensions doesn't set any flags.

  return EFlags;
}

// pin vtable to this file
SparcTargetStreamer::SparcTargetStreamer(MCStreamer &S) : MCTargetStreamer(S) {}

void SparcTargetStreamer::anchor() {}

SparcTargetStreamer::RegisterDeclKind
SparcTargetStreamer::getRegisterDeclKind(unsigned RegNo, bool Ignore,
                                         StringRef Name) const {
  assert(RegNo < 8 && "not a global register");
  const GlobalRegDecl &Decl = GlobalRegDecls[RegNo];
  if (!Decl.Declared)
    return RegisterDeclKind::New;
  if (Decl.Ignore == Ignore && Decl.Name == Name)
    return RegisterDeclKind::Same;
  return RegisterDeclKind::Conflict;
}

void SparcTargetStreamer::declareRegister(unsigned RegNo, bool Ignore,
                                          StringRef Name) {
  assert(RegNo < 8 && "not a global register");
  GlobalRegDecl &Decl = GlobalRegDecls[RegNo];
  Decl.Declared = true;
  Decl.Ignore = Ignore;
  Decl.Name = Name.str();
}

SparcTargetAsmStreamer::SparcTargetAsmStreamer(MCStreamer &S,
                                               formatted_raw_ostream &OS)
    : SparcTargetStreamer(S), OS(OS) {}

void SparcTargetAsmStreamer::emitSparcRegisterIgnore(unsigned reg) {
  OS << "\t.register "
     << "%" << StringRef(SparcInstPrinter::getRegisterName(reg)).lower()
     << ", #ignore\n";
}

void SparcTargetAsmStreamer::emitSparcRegisterScratch(unsigned reg) {
  OS << "\t.register "
     << "%" << StringRef(SparcInstPrinter::getRegisterName(reg)).lower()
     << ", #scratch\n";
}

void SparcTargetAsmStreamer::emitSparcRegisterName(unsigned reg,
                                                   StringRef Name) {
  OS << "\t.register %"
     << StringRef(SparcInstPrinter::getRegisterName(reg)).lower() << ", "
     << Name << '\n';
}

SparcTargetELFStreamer::SparcTargetELFStreamer(MCStreamer &S,
                                               const MCSubtargetInfo &STI)
    : SparcTargetStreamer(S), Is64Bit(STI.getTargetTriple().isArch64Bit()) {
  ELFObjectWriter &W = getStreamer().getWriter();
  unsigned EFlags = W.getELFHeaderEFlags();

  EFlags |= getEFlagsForFeatureSet(STI);

  W.setELFHeaderEFlags(EFlags);
}

MCELFStreamer &SparcTargetELFStreamer::getStreamer() {
  return static_cast<MCELFStreamer &>(Streamer);
}

// Like GNU as, record a 64-bit application register declared as scratch or
// with a name in an STT_SPARC_REGISTER symbol, so that the linker can check
// that its uses agree. The symbol is undefined and its value is the register
// number. A scratch register's symbol has an empty name. 32-bit objects get no
// such symbols, and neither does a register declared #ignore.
void SparcTargetELFStreamer::emitRegisterSymbol(unsigned reg, StringRef Name) {
  if (!Is64Bit)
    return;

  MCContext &Ctx = getStreamer().getContext();
  unsigned RegNo = Ctx.getRegisterInfo()->getEncodingValue(reg);
  assert(RegNo < 8 && "not a global register");
  // A function using the register declares it again, so emit it once.
  if (HasRegisterSymbol[RegNo])
    return;
  HasRegisterSymbol[RegNo] = true;

  auto *Sym = static_cast<MCSymbolELF *>(
      Name.empty() ? Ctx.createLocalSymbol(Name) : Ctx.getOrCreateSymbol(Name));
  getStreamer().emitAssignment(Sym, MCConstantExpr::create(RegNo, Ctx));
  getStreamer().emitSymbolAttribute(Sym, MCSA_Global);
  Sym->setType(ELF::STT_SPARC_REGISTER);
}

void SparcTargetELFStreamer::emitSparcRegisterScratch(unsigned reg) {
  emitRegisterSymbol(reg, "");
}

void SparcTargetELFStreamer::emitSparcRegisterName(unsigned reg,
                                                   StringRef Name) {
  emitRegisterSymbol(reg, Name);
}
