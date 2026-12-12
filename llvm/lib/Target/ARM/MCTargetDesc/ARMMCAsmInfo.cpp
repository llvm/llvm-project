//===-- ARMMCAsmInfo.cpp - ARM asm properties -----------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file contains the declarations of the ARMMCAsmInfo properties.
//
//===----------------------------------------------------------------------===//

#include "ARMMCAsmInfo.h"
#include "ARMMCTargetDesc.h"
#include "llvm/ADT/Enum.h"
#include "llvm/MC/MCExpr.h"
#include "llvm/MC/MCSubtargetInfo.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/TargetParser/Triple.h"

using namespace llvm;

constexpr EnumStringDef<MCAsmInfo::AtSpecifierKind> AtSpecifierDefs[] = {
    {{"GOT_PREL"}, ARM::S_GOT_PREL},
    {{"none"}, ARM::S_ARM_NONE},
    {{"prel31"}, ARM::S_PREL31},
    {{"sbrel"}, ARM::S_SBREL},
    {{"target1"}, ARM::S_TARGET1},
    {{"target2"}, ARM::S_TARGET2},
    {{"TLSLDO"}, ARM::S_TLSLDO},
    {{"imgrel"}, MCSymbolRefExpr::VK_COFF_IMGREL32},
    {{"FUNCDESC"}, ARM::S_FUNCDESC},
    {{"GOT"}, ARM::S_GOT},
    {{"GOTFUNCDESC"}, ARM::S_GOTFUNCDESC},
    {{"GOTOFF"}, ARM::S_GOTOFF},
    {{"GOTOFFFUNCDESC"}, ARM::S_GOTOFFFUNCDESC},
    {{"GOTTPOFF"}, ARM::S_GOTTPOFF},
    {{"gottpoff_fdpic"}, ARM::S_GOTTPOFF_FDPIC},
    {{"PLT"}, ARM::S_PLT},
    {{"SECREL32"}, ARM::S_COFF_SECREL},
    {{"tlscall"}, ARM::S_TLSCALL},
    {{"tlsdesc"}, ARM::S_TLSDESC},
    {{"TLSGD"}, ARM::S_TLSGD},
    {{"tlsgd_fdpic"}, ARM::S_TLSGD_FDPIC},
    {{"TLSLDM"}, ARM::S_TLSLDM},
    {{"tlsldm_fdpic"}, ARM::S_TLSLDM_FDPIC},
    {{"TPOFF"}, ARM::S_TPOFF},
};
constexpr auto atSpecifiers = BUILD_ENUM_STRINGS(AtSpecifierDefs);

static void printSpecifierExpr(const MCAsmInfo &MAI, raw_ostream &OS,
                               const MCSpecifierExpr &Expr) {
  switch (Expr.getSpecifier()) {
  default:
    llvm_unreachable("Invalid kind!");
  case ARM::S_HI16:
    OS << ":upper16:";
    break;
  case ARM::S_LO16:
    OS << ":lower16:";
    break;
  case ARM::S_HI_8_15:
    OS << ":upper8_15:";
    break;
  case ARM::S_HI_0_7:
    OS << ":upper0_7:";
    break;
  case ARM::S_LO_8_15:
    OS << ":lower8_15:";
    break;
  case ARM::S_LO_0_7:
    OS << ":lower0_7:";
    break;
  case ARM::S_COFF_SECREL:
    OS << ":SECREL32:";
    break;
  }

  const MCExpr *Sub = Expr.getSubExpr();
  if (Sub->getKind() != MCExpr::SymbolRef)
    OS << '(';
  MAI.printExpr(OS, *Sub);
  if (Sub->getKind() != MCExpr::SymbolRef)
    OS << ')';
}

ARMMCAsmInfoDarwin::ARMMCAsmInfoDarwin(const Triple &TheTriple,
                                       const MCTargetOptions &Options)
    : MCAsmInfoDarwin(Options) {
  if ((TheTriple.getArch() == Triple::armeb) ||
      (TheTriple.getArch() == Triple::thumbeb))
    IsLittleEndian = false;

  Data64bitsDirective = nullptr;
  CommentString = "@";
  UseDataRegionDirectives = true;

  SupportsDebugInformation = true;

  // Conditional Thumb 4-byte instructions can have an implicit IT.
  MaxInstLength = 6;

  initializeAtSpecifiers(atSpecifiers);

  SpecifierExprPrintFn = printSpecifierExpr;
  SpecifierExprEvaluateFn = [](const MCSpecifierExpr &E, MCValue &Res,
                               const MCAssembler *Asm) { return false; };
}

ARMELFMCAsmInfo::ARMELFMCAsmInfo(const Triple &TheTriple,
                                 const MCTargetOptions &Options)
    : MCAsmInfoELF(TheTriple, Options) {
  if ((TheTriple.getArch() == Triple::armeb) ||
      (TheTriple.getArch() == Triple::thumbeb))
    IsLittleEndian = false;
  // Thumb encoding uses compressed instruction byte-order
  CompInstByteOrderFeature = ARM::ModeThumb;

  // ".comm align is in bytes but .align is pow-2."
  AlignmentIsInBytes = false;

  Data64bitsDirective = nullptr;
  CommentString = "@";

  SupportsDebugInformation = true;

  // Conditional Thumb 4-byte instructions can have an implicit IT.
  MaxInstLength = 6;

  initializeAtSpecifiers(atSpecifiers);
  // foo(plt) instead of foo@plt
  UseAtForSpecifier = false;
  UseParensForSpecifier = true;

  if (!binutilsIsAtLeast(2, 25)) {
    // gas doesn't handle VFP register names in cfi directives. As we don't know
    // at this point whether the integrated assembler is used, don't use
    // register names if we are not sure that the assembler supports then.
    // See https://sourceware.org/bugzilla/show_bug.cgi?id=16694
    DwarfRegNumForCFI = true;
  }

  // .bss is supported without .section.
  SectionDirectives.insert(".bss");

  SpecifierExprPrintFn = printSpecifierExpr;
  SpecifierExprEvaluateFn = [](const MCSpecifierExpr &E, MCValue &Res,
                               const MCAssembler *Asm) { return false; };
}

ARMCOFFMCAsmInfoMicrosoft::ARMCOFFMCAsmInfoMicrosoft(
    const MCTargetOptions &Options)
    : MCAsmInfoMicrosoft(Options) {
  AlignmentIsInBytes = false;
  SupportsDebugInformation = true;
  WinEHEncodingType = WinEH::EncodingType::Itanium;
  InternalSymbolPrefix = "$M";
  CommentString = "@";

  // Conditional Thumb 4-byte instructions can have an implicit IT.
  MaxInstLength = 6;

  initializeAtSpecifiers(atSpecifiers);

  SpecifierExprPrintFn = printSpecifierExpr;
  SpecifierExprEvaluateFn = [](const MCSpecifierExpr &E, MCValue &Res,
                               const MCAssembler *Asm) { return false; };
}

ARMCOFFMCAsmInfoGNU::ARMCOFFMCAsmInfoGNU(const MCTargetOptions &Options)
    : MCAsmInfoGNUCOFF(Options) {
  AlignmentIsInBytes = false;
  HasSingleParameterDotFile = true;

  CommentString = "@";
  InternalSymbolPrefix = ".L";

  SupportsDebugInformation = true;
  WinEHEncodingType = WinEH::EncodingType::Itanium;
  DwarfRegNumForCFI = false;

  // Conditional Thumb 4-byte instructions can have an implicit IT.
  MaxInstLength = 6;

  initializeAtSpecifiers(atSpecifiers);
  UseAtForSpecifier = false;
  UseParensForSpecifier = true;

  SpecifierExprPrintFn = printSpecifierExpr;
  SpecifierExprEvaluateFn = [](const MCSpecifierExpr &E, MCValue &Res,
                               const MCAssembler *Asm) { return false; };
}

const MCSpecifierExpr *ARM::createUpper16(const MCExpr *Expr, MCContext &Ctx) {
  return MCSpecifierExpr::create(Expr, ARM::S_HI16, Ctx);
}

const MCSpecifierExpr *ARM::createLower16(const MCExpr *Expr, MCContext &Ctx) {
  return MCSpecifierExpr::create(Expr, ARM::S_LO16, Ctx);
}

const MCSpecifierExpr *ARM::createUpper8_15(const MCExpr *Expr,
                                            MCContext &Ctx) {
  return MCSpecifierExpr::create(Expr, ARM::S_HI_8_15, Ctx);
}

const MCSpecifierExpr *ARM::createUpper0_7(const MCExpr *Expr, MCContext &Ctx) {
  return MCSpecifierExpr::create(Expr, ARM::S_HI_0_7, Ctx);
}

const MCSpecifierExpr *ARM::createLower8_15(const MCExpr *Expr,
                                            MCContext &Ctx) {
  return MCSpecifierExpr::create(Expr, ARM::S_LO_8_15, Ctx);
}

const MCSpecifierExpr *ARM::createLower0_7(const MCExpr *Expr, MCContext &Ctx) {
  return MCSpecifierExpr::create(Expr, ARM::S_LO_0_7, Ctx);
}
