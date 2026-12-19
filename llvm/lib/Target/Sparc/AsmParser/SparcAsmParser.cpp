//===-- SparcAsmParser.cpp - Parse Sparc assembly to MCInst instructions --===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "MCTargetDesc/SparcMCAsmInfo.h"
#include "MCTargetDesc/SparcMCTargetDesc.h"
#include "MCTargetDesc/SparcTargetStreamer.h"
#include "TargetInfo/SparcTargetInfo.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/BinaryFormat/ELF.h"
#include "llvm/MC/MCAsmMacro.h"
#include "llvm/MC/MCContext.h"
#include "llvm/MC/MCExpr.h"
#include "llvm/MC/MCInst.h"
#include "llvm/MC/MCInstBuilder.h"
#include "llvm/MC/MCInstrInfo.h"
#include "llvm/MC/MCObjectFileInfo.h"
#include "llvm/MC/MCParser/AsmLexer.h"
#include "llvm/MC/MCParser/MCAsmParser.h"
#include "llvm/MC/MCParser/MCParsedAsmOperand.h"
#include "llvm/MC/MCParser/MCTargetAsmParser.h"
#include "llvm/MC/MCRegisterInfo.h"
#include "llvm/MC/MCStreamer.h"
#include "llvm/MC/MCSubtargetInfo.h"
#include "llvm/MC/MCSymbol.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/Compiler.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/SMLoc.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/TargetParser/Triple.h"
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <memory>
#include <string>

using namespace llvm;

// The generated AsmMatcher SparcGenAsmMatcher uses "Sparc" as the target
// namespace. But SPARC backend uses "SP" as its namespace.
namespace llvm {
namespace Sparc {

    using namespace SP;

} // end namespace Sparc
} // end namespace llvm

namespace {

class SparcOperand;

class SparcAsmParser : public MCTargetAsmParser {
  MCAsmParser &Parser;
  const MCRegisterInfo &MRI;

  // For [imm+reg] addresses and imm+reg trap numbers. While parsing the
  // immediate, the trailing "+%reg" is read as "+0" by parsePrimaryExpr and
  // the register is kept here.
  bool ParsingImmPlusReg = false;
  MCRegister ImmPlusRegBase;
  const MCExpr *ImmPlusRegBaseExpr = nullptr;
  SMLoc ImmPlusRegBaseStart, ImmPlusRegBaseEnd;

  enum class TailRelocKind { Load_GOT, Add_TLS, Load_TLS, Call_TLS };

  /// @name Auto-generated Match Functions
  /// {

#define GET_ASSEMBLER_HEADER
#include "SparcGenAsmMatcher.inc"

  /// }

  // public interface of the MCTargetAsmParser.
  bool matchAndEmitInstruction(SMLoc IDLoc, unsigned &Opcode,
                               OperandVector &Operands, MCStreamer &Out,
                               uint64_t &ErrorInfo,
                               bool MatchingInlineAsm) override;
  bool parseRegister(MCRegister &Reg, SMLoc &StartLoc, SMLoc &EndLoc) override;
  ParseStatus tryParseRegister(MCRegister &Reg, SMLoc &StartLoc,
                               SMLoc &EndLoc) override;
  bool parseInstruction(ParseInstructionInfo &Info, StringRef Name,
                        SMLoc NameLoc, OperandVector &Operands) override;
  ParseStatus parseDirective(AsmToken DirectiveID) override;
  bool parseDirectiveRegister();
  bool parseExprWithSpecifier(const MCExpr *&Res, SMLoc &E);
  bool parseDataExpr(const MCExpr *&Res) override;
  bool parsePrimaryExpr(const MCExpr *&Res, SMLoc &EndLoc) override;
  bool isImmPlusReg();
  const MCExpr *stripImmPlusRegBase(const MCExpr *E);
  ParseStatus parseTrapImmPlusReg(OperandVector &Operands);

  // Custom parse functions for Sparc specific operands.
  ParseStatus parseMEMOperand(OperandVector &Operands);

  ParseStatus parseMembarTag(OperandVector &Operands);
  ParseStatus parseLeonStbarTag(OperandVector &Operands);
  ParseStatus parseBarrierMask(OperandVector &Operands, bool LeonStbar);

  ParseStatus parseASITag(OperandVector &Operands);

  ParseStatus parsePrefetchTag(OperandVector &Operands);

  template <TailRelocKind Kind>
  ParseStatus parseTailRelocSym(OperandVector &Operands);

  template <unsigned N> ParseStatus parseShiftAmtImm(OperandVector &Operands);

  ParseStatus parseCallTarget(OperandVector &Operands);

  ParseStatus parseOperand(OperandVector &Operands, StringRef Name);

  ParseStatus parseSparcAsmOperand(std::unique_ptr<SparcOperand> &Operand);

  ParseStatus parseBranchModifiers(OperandVector &Operands);

  ParseStatus parseExpression(int64_t &Val);

  // Helper function for dealing with %lo / %hi in PIC mode.
  const MCSpecifierExpr *adjustPICRelocation(uint16_t VK,
                                             const MCExpr *subExpr);

  // Helper function to see if current token can start an expression.
  bool isPossibleExpression(const AsmToken &Token);

  // Check if mnemonic is valid.
  MatchResultTy mnemonicIsValid(StringRef Mnemonic, unsigned VariantID);
  bool mnemonicTakesBranchModifiers(StringRef Mnemonic);

  // returns true if Tok is matched to a register and returns register in RegNo.
  MCRegister matchRegisterName(const AsmToken &Tok, unsigned &RegKind);

  ParseStatus matchSparcAsmModifiers(const MCExpr *&EVal, SMLoc &EndLoc);

  bool is64Bit() const { return getSTI().getTargetTriple().isSPARC64(); }
  bool isV8() const { return getSTI().hasFeature(Sparc::FeatureV8); }
  bool isV9() const { return getSTI().hasFeature(Sparc::FeatureV9); }

  bool expandSET(MCInst &Inst, SMLoc IDLoc,
                 SmallVectorImpl<MCInst> &Instructions);

  bool expandSETSW(MCInst &Inst, SMLoc IDLoc,
                   SmallVectorImpl<MCInst> &Instructions);

  bool expandSETX(MCInst &Inst, SMLoc IDLoc,
                  SmallVectorImpl<MCInst> &Instructions);

  SMLoc getLoc() const { return getParser().getTok().getLoc(); }

public:
  enum SparcMatchResultTy : unsigned {
    Match_Dummy = FIRST_TARGET_MATCH_RESULT_TY,
#define GET_OPERAND_DIAGNOSTIC_TYPES
#include "SparcGenAsmMatcher.inc"
#undef GET_OPERAND_DIAGNOSTIC_TYPES
  };

  SparcAsmParser(const MCSubtargetInfo &sti, MCAsmParser &parser,
                 const MCInstrInfo &MII)
      : MCTargetAsmParser(sti, MII), Parser(parser),
        MRI(*Parser.getContext().getRegisterInfo()) {
    Parser.addAliasForDirective(".half", ".2byte");
    Parser.addAliasForDirective(".uahalf", ".2byte");
    Parser.addAliasForDirective(".word", ".4byte");
    Parser.addAliasForDirective(".uaword", ".4byte");
    Parser.addAliasForDirective(".nword", is64Bit() ? ".8byte" : ".4byte");
    if (is64Bit())
      Parser.addAliasForDirective(".xword", ".8byte");

    // Initialize the set of available features.
    setAvailableFeatures(ComputeAvailableFeatures(getSTI().getFeatureBits()));
  }
};

} // end anonymous namespace

  static const MCPhysReg IntRegs[32] = {
    Sparc::G0, Sparc::G1, Sparc::G2, Sparc::G3,
    Sparc::G4, Sparc::G5, Sparc::G6, Sparc::G7,
    Sparc::O0, Sparc::O1, Sparc::O2, Sparc::O3,
    Sparc::O4, Sparc::O5, Sparc::O6, Sparc::O7,
    Sparc::L0, Sparc::L1, Sparc::L2, Sparc::L3,
    Sparc::L4, Sparc::L5, Sparc::L6, Sparc::L7,
    Sparc::I0, Sparc::I1, Sparc::I2, Sparc::I3,
    Sparc::I4, Sparc::I5, Sparc::I6, Sparc::I7 };

namespace {

/// SparcOperand - Instances of this class represent a parsed Sparc machine
/// instruction.
class SparcOperand : public MCParsedAsmOperand {
public:
  enum RegisterKind {
    rk_None,
    rk_IntReg,
    rk_Special,
  };

private:
  enum KindTy {
    k_Token,
    k_Register,
    k_Immediate,
    k_MemoryReg,
    k_MemoryImm,
    k_ASITag,
    k_PrefetchTag,
    k_TailRelocSym, // Special kind of immediate for TLS relocation purposes.
  } Kind;

  SMLoc StartLoc, EndLoc;

  struct Token {
    const char *Data;
    unsigned Length;
  };

  struct RegOp {
    MCRegister Reg;
    RegisterKind Kind;
  };

  struct ImmOp {
    const MCExpr *Val;
  };

  struct MemOp {
    MCRegister Base;
    MCRegister OffsetReg;
    const MCExpr *Off;
  };

  union {
    struct Token Tok;
    struct RegOp Reg;
    struct ImmOp Imm;
    struct MemOp Mem;
    unsigned ASI;
    unsigned Prefetch;
  };

public:
  SparcOperand(KindTy K) : Kind(K) {}

  bool isToken() const override { return Kind == k_Token; }
  bool isReg() const override { return Kind == k_Register; }
  bool isImm() const override { return Kind == k_Immediate; }
  bool isMem() const override { return isMEMrr() || isMEMri(); }
  bool isMEMrr() const { return Kind == k_MemoryReg; }
  bool isMEMri() const { return Kind == k_MemoryImm; }
  bool isMembarTag() const { return Kind == k_Immediate; }
  bool isLeonStbarTag() const { return Kind == k_Immediate; }
  bool isASITag() const { return Kind == k_ASITag; }
  bool isPrefetchTag() const { return Kind == k_PrefetchTag; }
  bool isTailRelocSym() const { return Kind == k_TailRelocSym; }

  bool isCallTarget() const { return isImm(); }

  // A trap number added to a register. A symbolic one gets an R_SPARC_7
  // relocation.
  bool isTrapNum() const {
    if (!isImm())
      return false;

    if (const MCConstantExpr *CE = dyn_cast<MCConstantExpr>(Imm.Val))
      return isInt<8>(CE->getValue()) || isUInt<8>(CE->getValue());

    return true;
  }

  // A trap number on its own, with rs1 = %g0.
  bool isUTrapNum() const {
    if (!isImm())
      return false;

    if (const MCConstantExpr *CE = dyn_cast<MCConstantExpr>(Imm.Val))
      return isUInt<8>(CE->getValue());

    return true;
  }

  bool isShiftAmtImm5() const {
    if (!isImm())
      return false;

    if (const MCConstantExpr *CE = dyn_cast<MCConstantExpr>(Imm.Val))
      return isUInt<5>(CE->getValue());

    return false;
  }

  bool isShiftAmtImm6() const {
    if (!isImm())
      return false;

    if (const MCConstantExpr *CE = dyn_cast<MCConstantExpr>(Imm.Val))
      return isUInt<6>(CE->getValue());

    return false;
  }

  bool isIntReg() const {
    return (Kind == k_Register && Reg.Kind == rk_IntReg);
  }

  StringRef getToken() const {
    assert(Kind == k_Token && "Invalid access!");
    return StringRef(Tok.Data, Tok.Length);
  }

  MCRegister getReg() const override {
    assert((Kind == k_Register) && "Invalid access!");
    return Reg.Reg;
  }

  const MCExpr *getImm() const {
    assert((Kind == k_Immediate) && "Invalid access!");
    return Imm.Val;
  }

  MCRegister getMemBase() const {
    assert((Kind == k_MemoryReg || Kind == k_MemoryImm) && "Invalid access!");
    return Mem.Base;
  }

  MCRegister getMemOffsetReg() const {
    assert((Kind == k_MemoryReg) && "Invalid access!");
    return Mem.OffsetReg;
  }

  const MCExpr *getMemOff() const {
    assert((Kind == k_MemoryImm) && "Invalid access!");
    return Mem.Off;
  }

  unsigned getASITag() const {
    assert((Kind == k_ASITag) && "Invalid access!");
    return ASI;
  }

  unsigned getPrefetchTag() const {
    assert((Kind == k_PrefetchTag) && "Invalid access!");
    return Prefetch;
  }

  const MCExpr *getTailRelocSym() const {
    assert((Kind == k_TailRelocSym) && "Invalid access!");
    return Imm.Val;
  }

  /// getStartLoc - Get the location of the first token of this operand.
  SMLoc getStartLoc() const override {
    return StartLoc;
  }
  /// getEndLoc - Get the location of the last token of this operand.
  SMLoc getEndLoc() const override {
    return EndLoc;
  }

  void print(raw_ostream &OS, const MCAsmInfo &MAI) const override {
    switch (Kind) {
    case k_Token:     OS << "Token: " << getToken() << "\n"; break;
    case k_Register:
      OS << "Reg: #" << getReg().id() << "\n";
      break;
    case k_Immediate: OS << "Imm: " << getImm() << "\n"; break;
    case k_MemoryReg:
      OS << "Mem: " << getMemBase().id() << "+" << getMemOffsetReg().id()
         << "\n";
      break;
    case k_MemoryImm: assert(getMemOff() != nullptr);
      OS << "Mem: " << getMemBase().id() << "+";
      MAI.printExpr(OS, *getMemOff());
      OS << "\n";
      break;
    case k_ASITag:
      OS << "ASI tag: " << getASITag() << "\n";
      break;
    case k_PrefetchTag:
      OS << "Prefetch tag: " << getPrefetchTag() << "\n";
      break;
    case k_TailRelocSym:
      OS << "TailReloc: " << getTailRelocSym() << "\n";
      break;
    }
  }

  void addRegOperands(MCInst &Inst, unsigned N) const {
    assert(N == 1 && "Invalid number of operands!");
    Inst.addOperand(MCOperand::createReg(getReg()));
  }

  void addImmOperands(MCInst &Inst, unsigned N) const {
    assert(N == 1 && "Invalid number of operands!");
    const MCExpr *Expr = getImm();
    addExpr(Inst, Expr);
  }

  void addShiftAmtImm5Operands(MCInst &Inst, unsigned N) const {
    assert(N == 1 && "Invalid number of operands!");
    addExpr(Inst, getImm());
  }
  void addShiftAmtImm6Operands(MCInst &Inst, unsigned N) const {
    assert(N == 1 && "Invalid number of operands!");
    addExpr(Inst, getImm());
  }

  void addExpr(MCInst &Inst, const MCExpr *Expr) const{
    // Add as immediate when possible.  Null MCExpr = 0.
    if (!Expr)
      Inst.addOperand(MCOperand::createImm(0));
    else if (const MCConstantExpr *CE = dyn_cast<MCConstantExpr>(Expr))
      Inst.addOperand(MCOperand::createImm(CE->getValue()));
    else
      Inst.addOperand(MCOperand::createExpr(Expr));
  }

  void addMEMrrOperands(MCInst &Inst, unsigned N) const {
    assert(N == 2 && "Invalid number of operands!");

    Inst.addOperand(MCOperand::createReg(getMemBase()));

    assert(getMemOffsetReg().isValid() && "Invalid offset");
    Inst.addOperand(MCOperand::createReg(getMemOffsetReg()));
  }

  void addMEMriOperands(MCInst &Inst, unsigned N) const {
    assert(N == 2 && "Invalid number of operands!");

    Inst.addOperand(MCOperand::createReg(getMemBase()));

    const MCExpr *Expr = getMemOff();
    addExpr(Inst, Expr);
  }

  void addASITagOperands(MCInst &Inst, unsigned N) const {
    assert(N == 1 && "Invalid number of operands!");
    Inst.addOperand(MCOperand::createImm(getASITag()));
  }

  void addPrefetchTagOperands(MCInst &Inst, unsigned N) const {
    assert(N == 1 && "Invalid number of operands!");
    Inst.addOperand(MCOperand::createImm(getPrefetchTag()));
  }

  void addMembarTagOperands(MCInst &Inst, unsigned N) const {
    assert(N == 1 && "Invalid number of operands!");
    const MCExpr *Expr = getImm();
    addExpr(Inst, Expr);
  }

  void addLeonStbarTagOperands(MCInst &Inst, unsigned N) const {
    addMembarTagOperands(Inst, N);
  }

  void addCallTargetOperands(MCInst &Inst, unsigned N) const {
    assert(N == 1 && "Invalid number of operands!");
    // Keep a constant as an expression too. It is an absolute address, which
    // the call reaches through a relocation, while an immediate operand is a
    // displacement, as the disassembler gives it.
    Inst.addOperand(MCOperand::createExpr(getImm()));
  }

  void addTailRelocSymOperands(MCInst &Inst, unsigned N) const {
    assert(N == 1 && "Invalid number of operands!");
    addExpr(Inst, getTailRelocSym());
  }

  static std::unique_ptr<SparcOperand> CreateToken(StringRef Str, SMLoc S) {
    auto Op = std::make_unique<SparcOperand>(k_Token);
    Op->Tok.Data = Str.data();
    Op->Tok.Length = Str.size();
    Op->StartLoc = S;
    Op->EndLoc = S;
    return Op;
  }

  static std::unique_ptr<SparcOperand> CreateReg(MCRegister Reg, unsigned Kind,
                                                 SMLoc S, SMLoc E) {
    auto Op = std::make_unique<SparcOperand>(k_Register);
    Op->Reg.Reg = Reg;
    Op->Reg.Kind   = (SparcOperand::RegisterKind)Kind;
    Op->StartLoc = S;
    Op->EndLoc = E;
    return Op;
  }

  static std::unique_ptr<SparcOperand> CreateImm(const MCExpr *Val, SMLoc S,
                                                 SMLoc E) {
    auto Op = std::make_unique<SparcOperand>(k_Immediate);
    Op->Imm.Val = Val;
    Op->StartLoc = S;
    Op->EndLoc = E;
    return Op;
  }

  static std::unique_ptr<SparcOperand> CreateASITag(unsigned Val, SMLoc S,
                                                    SMLoc E) {
    auto Op = std::make_unique<SparcOperand>(k_ASITag);
    Op->ASI = Val;
    Op->StartLoc = S;
    Op->EndLoc = E;
    return Op;
  }

  static std::unique_ptr<SparcOperand> CreatePrefetchTag(unsigned Val, SMLoc S,
                                                         SMLoc E) {
    auto Op = std::make_unique<SparcOperand>(k_PrefetchTag);
    Op->Prefetch = Val;
    Op->StartLoc = S;
    Op->EndLoc = E;
    return Op;
  }

  static std::unique_ptr<SparcOperand> CreateTailRelocSym(const MCExpr *Val,
                                                          SMLoc S, SMLoc E) {
    auto Op = std::make_unique<SparcOperand>(k_TailRelocSym);
    Op->Imm.Val = Val;
    Op->StartLoc = S;
    Op->EndLoc = E;
    return Op;
  }

  static std::unique_ptr<SparcOperand>
  MorphToMEMrr(MCRegister Base, std::unique_ptr<SparcOperand> Op) {
    MCRegister offsetReg = Op->getReg();
    Op->Kind = k_MemoryReg;
    Op->Mem.Base = Base;
    Op->Mem.OffsetReg = offsetReg;
    Op->Mem.Off = nullptr;
    return Op;
  }

  static std::unique_ptr<SparcOperand> CreateMEMr(MCRegister Base, SMLoc S,
                                                  SMLoc E) {
    auto Op = std::make_unique<SparcOperand>(k_MemoryReg);
    Op->Mem.Base = Base;
    Op->Mem.OffsetReg = Sparc::G0;  // always 0
    Op->Mem.Off = nullptr;
    Op->StartLoc = S;
    Op->EndLoc = E;
    return Op;
  }

  static std::unique_ptr<SparcOperand>
  MorphToMEMri(MCRegister Base, std::unique_ptr<SparcOperand> Op) {
    const MCExpr *Imm  = Op->getImm();
    Op->Kind = k_MemoryImm;
    Op->Mem.Base = Base;
    Op->Mem.OffsetReg = MCRegister();
    Op->Mem.Off = Imm;
    return Op;
  }
};

} // end anonymous namespace

#define GET_MATCHER_IMPLEMENTATION
#define GET_REGISTER_MATCHER
#define GET_MNEMONIC_SPELL_CHECKER
#include "SparcGenAsmMatcher.inc"

// Use a custom function instead of the one from SparcGenAsmMatcher
// so we can differentiate between unavailable and unknown instructions.
SparcAsmParser::MatchResultTy
SparcAsmParser::mnemonicIsValid(StringRef Mnemonic, unsigned VariantID) {
  // Process all MnemonicAliases to remap the mnemonic.
  applyMnemonicAliases(Mnemonic, getAvailableFeatures(), VariantID);

  // Find the appropriate table for this asm variant.
  const MatchEntry *Start, *End;
  switch (VariantID) {
  default:
    llvm_unreachable("invalid variant!");
  case 0:
    Start = std::begin(MatchTable0);
    End = std::end(MatchTable0);
    break;
  }

  // Search the table.
  auto MnemonicRange = std::equal_range(Start, End, Mnemonic, LessOpcode());

  if (MnemonicRange.first == MnemonicRange.second)
    return Match_MnemonicFail;

  for (const MatchEntry *it = MnemonicRange.first, *ie = MnemonicRange.second;
       it != ie; ++it) {
    const FeatureBitset &RequiredFeatures =
        FeatureBitsets[it->RequiredFeaturesIdx];
    if ((getAvailableFeatures() & RequiredFeatures) == RequiredFeatures)
      return Match_Success;
  }
  return Match_MissingFeature;
}

/// Return true if some form of the instruction takes branch modifiers
/// (",a", ",pn" or ",pt") right after the mnemonic.
bool SparcAsmParser::mnemonicTakesBranchModifiers(StringRef Mnemonic) {
  auto MnemonicRange = std::equal_range(
      std::begin(MatchTable0), std::end(MatchTable0), Mnemonic, LessOpcode());
  return llvm::any_of(make_range(MnemonicRange), [](const MatchEntry &E) {
    return E.Classes[0] == MCK_a || E.Classes[0] == MCK_pn ||
           E.Classes[0] == MCK_pt;
  });
}

bool SparcAsmParser::expandSET(MCInst &Inst, SMLoc IDLoc,
                               SmallVectorImpl<MCInst> &Instructions) {
  MCOperand MCRegOp = Inst.getOperand(0);
  MCOperand MCValOp = Inst.getOperand(1);
  assert(MCRegOp.isReg());
  assert(MCValOp.isImm() || MCValOp.isExpr());

  // the imm operand can be either an expression or an immediate.
  bool IsImm = Inst.getOperand(1).isImm();
  int64_t RawImmValue = IsImm ? MCValOp.getImm() : 0;

  // Allow either a signed or unsigned 32-bit immediate.
  if (RawImmValue < -2147483648LL || RawImmValue > 4294967295LL) {
    return Error(IDLoc,
                 "set: argument must be between -2147483648 and 4294967295");
  }

  // If the value was expressed as a large unsigned number, that's ok.
  // We want to see if it "looks like" a small signed number.
  int32_t ImmValue = RawImmValue;
  // For 'set' you can't use 'or' with a negative operand on V9 because
  // that would splat the sign bit across the upper half of the destination
  // register, whereas 'set' is defined to zero the high 32 bits.
  bool IsEffectivelyImm13 =
      IsImm && ((is64Bit() ? 0 : -4096) <= ImmValue && ImmValue < 4096);
  const MCExpr *ValExpr;
  if (IsImm)
    ValExpr = MCConstantExpr::create(ImmValue, getContext());
  else
    ValExpr = MCValOp.getExpr();

  MCOperand PrevReg = MCOperand::createReg(Sparc::G0);

  // If not just a signed imm13 value, then either we use a 'sethi' with a
  // following 'or', or a 'sethi' by itself if there are no more 1 bits.
  // In either case, start with the 'sethi'.
  if (!IsEffectivelyImm13) {
    MCInst TmpInst;
    const MCExpr *Expr = adjustPICRelocation(ELF::R_SPARC_HI22, ValExpr);
    TmpInst.setLoc(IDLoc);
    TmpInst.setOpcode(SP::SETHIi);
    TmpInst.addOperand(MCRegOp);
    TmpInst.addOperand(MCOperand::createExpr(Expr));
    Instructions.push_back(TmpInst);
    PrevReg = MCRegOp;
  }

  // The low bits require touching in 3 cases:
  // * A non-immediate value will always require both instructions.
  // * An effectively imm13 value needs only an 'or' instruction.
  // * Otherwise, an immediate that is not effectively imm13 requires the
  //   'or' only if bits remain after clearing the 22 bits that 'sethi' set.
  // If the low bits are known zeros, there's nothing to do.
  // In the second case, and only in that case, must we NOT clear
  // bits of the immediate value via the %lo() assembler function.
  // Note also, the 'or' instruction doesn't mind a large value in the case
  // where the operand to 'set' was 0xFFFFFzzz - it does exactly what you mean.
  if (!IsImm || IsEffectivelyImm13 || (ImmValue & 0x3ff)) {
    MCInst TmpInst;
    const MCExpr *Expr;
    if (IsEffectivelyImm13)
      Expr = ValExpr;
    else
      Expr = adjustPICRelocation(ELF::R_SPARC_LO10, ValExpr);
    TmpInst.setLoc(IDLoc);
    TmpInst.setOpcode(SP::ORri);
    TmpInst.addOperand(MCRegOp);
    TmpInst.addOperand(PrevReg);
    TmpInst.addOperand(MCOperand::createExpr(Expr));
    Instructions.push_back(TmpInst);
  }
  return false;
}

bool SparcAsmParser::expandSETSW(MCInst &Inst, SMLoc IDLoc,
                                 SmallVectorImpl<MCInst> &Instructions) {
  MCOperand MCRegOp = Inst.getOperand(0);
  MCOperand MCValOp = Inst.getOperand(1);
  assert(MCRegOp.isReg());
  assert(MCValOp.isImm() || MCValOp.isExpr());

  // The imm operand can be either an expression or an immediate.
  bool IsImm = Inst.getOperand(1).isImm();
  int64_t ImmValue = IsImm ? MCValOp.getImm() : 0;
  const MCExpr *ValExpr = IsImm ? MCConstantExpr::create(ImmValue, getContext())
                                : MCValOp.getExpr();

  bool IsSmallImm = IsImm && isInt<13>(ImmValue);
  bool NoLowBitsImm = IsImm && ((ImmValue & 0x3FF) == 0);

  MCOperand PrevReg = MCOperand::createReg(Sparc::G0);

  if (!isInt<32>(ImmValue)) {
    return Error(IDLoc,
                 "set: argument must be between -2147483648 and 2147483647");
  }

  // Very small immediates can be expressed without emitting a sethi.
  if (!IsSmallImm) {
    // sethi %hi(val), rd
    Instructions.push_back(
        MCInstBuilder(SP::SETHIi)
            .addReg(MCRegOp.getReg())
            .addExpr(adjustPICRelocation(ELF::R_SPARC_HI22, ValExpr)));

    PrevReg = MCRegOp;
  }

  // If the immediate has the lower bits set or is small, we need to emit an or.
  if (!NoLowBitsImm || IsSmallImm) {
    const MCExpr *Expr =
        IsSmallImm ? ValExpr : adjustPICRelocation(ELF::R_SPARC_LO10, ValExpr);

    // or rd, %lo(val), rd
    Instructions.push_back(MCInstBuilder(SP::ORri)
                               .addReg(MCRegOp.getReg())
                               .addReg(PrevReg.getReg())
                               .addExpr(Expr));

    // If it's a small immediate there's nothing more to do.
    if (IsSmallImm)
      return false;
  }

  // Large negative or non-immediate expressions would need an sra.
  if (!IsImm || ImmValue < 0) {
    // sra rd, %g0, rd
    Instructions.push_back(MCInstBuilder(SP::SRArr)
                               .addReg(MCRegOp.getReg())
                               .addReg(MCRegOp.getReg())
                               .addReg(Sparc::G0));
  }

  return false;
}

bool SparcAsmParser::expandSETX(MCInst &Inst, SMLoc IDLoc,
                                SmallVectorImpl<MCInst> &Instructions) {
  MCOperand MCRegOp = Inst.getOperand(0);
  MCOperand MCValOp = Inst.getOperand(1);
  MCOperand MCTmpOp = Inst.getOperand(2);
  assert(MCRegOp.isReg() && MCTmpOp.isReg());
  assert(MCValOp.isImm() || MCValOp.isExpr());

  // the imm operand can be either an expression or an immediate.
  bool IsImm = MCValOp.isImm();
  int64_t ImmValue = IsImm ? MCValOp.getImm() : 0;

  const MCExpr *ValExpr = IsImm ? MCConstantExpr::create(ImmValue, getContext())
                                : MCValOp.getExpr();

  // Very small immediates can be expressed directly as a single `or`.
  if (IsImm && isInt<13>(ImmValue)) {
    // or rd, val, rd
    Instructions.push_back(MCInstBuilder(SP::ORri)
                               .addReg(MCRegOp.getReg())
                               .addReg(Sparc::G0)
                               .addExpr(ValExpr));
    return false;
  }

  // Otherwise, first we set the lower half of the register.

  // sethi %hi(val), rd
  Instructions.push_back(
      MCInstBuilder(SP::SETHIi)
          .addReg(MCRegOp.getReg())
          .addExpr(adjustPICRelocation(ELF::R_SPARC_HI22, ValExpr)));
  // or    rd, %lo(val), rd
  Instructions.push_back(
      MCInstBuilder(SP::ORri)
          .addReg(MCRegOp.getReg())
          .addReg(MCRegOp.getReg())
          .addExpr(adjustPICRelocation(ELF::R_SPARC_LO10, ValExpr)));

  // Small positive immediates can be expressed as a single `sethi`+`or`
  // combination, so we can just return here.
  if (IsImm && isUInt<32>(ImmValue))
    return false;

  // For bigger immediates, we need to generate the upper half, then shift and
  // merge it with the lower half that has just been generated above.

  // sethi %hh(val), tmp
  Instructions.push_back(MCInstBuilder(SP::SETHIi)
                             .addReg(MCTmpOp.getReg())
                             .addExpr(MCSpecifierExpr::create(
                                 ValExpr, ELF::R_SPARC_HH22, getContext())));
  // or    tmp, %hm(val), tmp
  Instructions.push_back(MCInstBuilder(SP::ORri)
                             .addReg(MCTmpOp.getReg())
                             .addReg(MCTmpOp.getReg())
                             .addExpr(MCSpecifierExpr::create(
                                 ValExpr, ELF::R_SPARC_HM10, getContext())));
  // sllx  tmp, 32, tmp
  Instructions.push_back(MCInstBuilder(SP::SLLXri)
                             .addReg(MCTmpOp.getReg())
                             .addReg(MCTmpOp.getReg())
                             .addImm(32));
  // or    tmp, rd, rd
  Instructions.push_back(MCInstBuilder(SP::ORrr)
                             .addReg(MCRegOp.getReg())
                             .addReg(MCTmpOp.getReg())
                             .addReg(MCRegOp.getReg()));

  return false;
}

bool SparcAsmParser::matchAndEmitInstruction(SMLoc IDLoc, unsigned &Opcode,
                                             OperandVector &Operands,
                                             MCStreamer &Out,
                                             uint64_t &ErrorInfo,
                                             bool MatchingInlineAsm) {
  MCInst Inst;
  SmallVector<MCInst, 8> Instructions;
  unsigned MatchResult = MatchInstructionImpl(Operands, Inst, ErrorInfo,
                                              MatchingInlineAsm);
  switch (MatchResult) {
  case Match_Success: {
    // The floating-point compares that name an %fcc register, even %fcc0,
    // are V9 only. V8 has just the form without it.
    switch (Inst.getOpcode()) {
    case SP::V9FCMPS:
    case SP::V9FCMPD:
    case SP::V9FCMPQ:
    case SP::V9FCMPES:
    case SP::V9FCMPED:
    case SP::V9FCMPEQ:
      if (!isV9() && Operands.size() == 4)
        return Error(((SparcOperand &)*Operands[1]).getStartLoc(),
                     "instruction requires a CPU feature not currently "
                     "enabled");
      break;
    }

    switch (Inst.getOpcode()) {
    default:
      Inst.setLoc(IDLoc);
      Instructions.push_back(Inst);
      break;
    case SP::SET:
      if (expandSET(Inst, IDLoc, Instructions))
        return true;
      break;
    case SP::SETSW:
      if (expandSETSW(Inst, IDLoc, Instructions))
        return true;
      break;
    case SP::SETX:
      if (expandSETX(Inst, IDLoc, Instructions))
        return true;
      break;
    }

    for (const MCInst &I : Instructions) {
      Out.emitInstruction(I, getSTI());
    }
    return false;
  }

  case Match_MissingFeature:
    return Error(IDLoc,
                 "instruction requires a CPU feature not currently enabled");

  case Match_InvalidOperand: {
    SMLoc ErrorLoc = IDLoc;
    if (ErrorInfo != ~0ULL) {
      if (ErrorInfo >= Operands.size())
        return Error(IDLoc, "too few operands for instruction");

      ErrorLoc = ((SparcOperand &)*Operands[ErrorInfo]).getStartLoc();
      if (ErrorLoc == SMLoc())
        ErrorLoc = IDLoc;
    }

    return Error(ErrorLoc, "invalid operand for instruction");
  }
  case Match_MnemonicFail:
    return Error(IDLoc, "invalid instruction mnemonic");
  }

  // Operand diagnostics generated by TableGen from DiagnosticString.
  if (const char *Diag =
          getMatchKindDiag(static_cast<SparcMatchResultTy>(MatchResult))) {
    SMLoc ErrorLoc = IDLoc;
    if (ErrorInfo != ~0ULL && ErrorInfo < Operands.size())
      ErrorLoc = Operands[ErrorInfo]->getStartLoc();
    return Error(ErrorLoc, Diag);
  }
  llvm_unreachable("Implement any new match types added!");
}

bool SparcAsmParser::parseRegister(MCRegister &Reg, SMLoc &StartLoc,
                                   SMLoc &EndLoc) {
  if (!tryParseRegister(Reg, StartLoc, EndLoc).isSuccess())
    return Error(StartLoc, "invalid register name");
  return false;
}

ParseStatus SparcAsmParser::tryParseRegister(MCRegister &Reg, SMLoc &StartLoc,
                                             SMLoc &EndLoc) {
  const AsmToken &Tok = Parser.getTok();
  StartLoc = Tok.getLoc();
  EndLoc = Tok.getEndLoc();
  Reg = Sparc::NoRegister;
  if (getLexer().getKind() != AsmToken::Percent)
    return ParseStatus::NoMatch;
  Parser.Lex();
  unsigned RegKind = SparcOperand::rk_None;
  Reg = matchRegisterName(Tok, RegKind);
  if (Reg) {
    Parser.Lex();
    return ParseStatus::Success;
  }

  getLexer().UnLex(Tok);
  return ParseStatus::NoMatch;
}

// Check if Name is a trap instruction, such as ta or tne.
static bool isTrapMnemonic(StringRef Name) {
  if (!Name.consume_front("t"))
    return false;
  return StringSwitch<bool>(Name)
      .Cases({"",   "a",  "n",   "ne", "e",  "g",   "le",  "ge",
              "l",  "gu", "leu", "cc", "cs", "pos", "neg", "vc",
              "vs", "gt", "lt",  "nz", "eq", "z",   "geu", "lu"},
             true)
      .Default(false);
}

bool SparcAsmParser::parseInstruction(ParseInstructionInfo &Info,
                                      StringRef Name, SMLoc NameLoc,
                                      OperandVector &Operands) {
  // Validate and reject unavailable mnemonics early before
  // running any operand parsing.
  // This is needed because some operands (mainly memory ones)
  // differ between V8 and V9 ISA and so any operand parsing errors
  // will cause IAS to bail out before it reaches matchAndEmitInstruction
  // (where the instruction as a whole, including the mnemonic, is validated
  // once again just before emission).
  // As a nice side effect this also allows us to reject unknown
  // instructions and suggest replacements.
  MatchResultTy MS = mnemonicIsValid(Name, 0);
  switch (MS) {
  case Match_Success:
    break;
  case Match_MissingFeature:
    return Error(NameLoc,
                 "instruction requires a CPU feature not currently enabled");
  case Match_MnemonicFail:
    return Error(NameLoc,
                 "invalid instruction mnemonic" +
                     SparcMnemonicSpellCheck(Name, getAvailableFeatures(), 0));
  default:
    llvm_unreachable("invalid return status!");
  }

  // First operand in MCInst is instruction mnemonic.
  Operands.push_back(SparcOperand::CreateToken(Name, NameLoc));

  // apply mnemonic aliases, if any, so that we can parse operands correctly.
  applyMnemonicAliases(Name, getAvailableFeatures(), 0);

  // An operand parser that fails has already reported an error. If nothing
  // matched, report a generic one.
  auto OperandFailed = [&](ParseStatus Res) {
    if (Res.isFailure())
      return true;
    return Error(getLexer().getLoc(), "unexpected token");
  };

  if (getLexer().isNot(AsmToken::EndOfStatement)) {
    // Read the first operand.
    if (getLexer().is(AsmToken::Comma) && mnemonicTakesBranchModifiers(Name)) {
      ParseStatus Res = parseBranchModifiers(Operands);
      if (!Res.isSuccess())
        return OperandFailed(Res);
    }
    ParseStatus Res = isTrapMnemonic(Name) && isImmPlusReg()
                          ? parseTrapImmPlusReg(Operands)
                          : parseOperand(Operands, Name);
    if (!Res.isSuccess())
      return OperandFailed(Res);

    // A trap number may also be subtracted from a register, as in
    // "ta %g1 - 1". Treat that as adding the negated number.
    auto IsTrapMinus = [&]() {
      return getLexer().is(AsmToken::Minus) && Name.starts_with("t") &&
             static_cast<SparcOperand &>(*Operands.back()).isIntReg();
    };
    while (getLexer().is(AsmToken::Comma) || getLexer().is(AsmToken::Plus) ||
           IsTrapMinus()) {
      bool Minus = getLexer().is(AsmToken::Minus);
      if (getLexer().is(AsmToken::Plus) || Minus) {
        // Plus tokens are significant in software_traps (p83, sparcv8.pdf). We
        // must capture them.
        Operands.push_back(SparcOperand::CreateToken("+", Parser.getTok().getLoc()));
      }
      // Eat the comma or plus. The minus stays as the sign of the number.
      if (!Minus)
        Parser.Lex();
      // Parse and remember the operand.
      Res = parseOperand(Operands, Name);
      if (!Res.isSuccess())
        return OperandFailed(Res);
    }
  }
  if (getLexer().isNot(AsmToken::EndOfStatement)) {
    SMLoc Loc = getLexer().getLoc();
    return Error(Loc, "unexpected token");
  }
  Parser.Lex(); // Consume the EndOfStatement.
  return false;
}

/// parseDirectiveRegister
///  ::= .register %g[2367], {#scratch|#ignore|symbolname}
bool SparcAsmParser::parseDirectiveRegister() {
  const char *Syntax =
      "register syntax is .register %g[2367],{#scratch|symbolname|#ignore}";

  SMLoc RegLoc = getLoc();
  MCRegister Reg;
  SMLoc S, E;
  if (!tryParseRegister(Reg, S, E).isSuccess() ||
      (Reg != SP::G2 && Reg != SP::G3 && Reg != SP::G6 && Reg != SP::G7))
    return Error(RegLoc, Syntax);
  if (parseToken(AsmToken::Comma, Syntax))
    return true;

  SMLoc NameLoc = getLoc();
  bool Ignore = false;
  StringRef Name;
  if (parseOptionalToken(AsmToken::Hash)) {
    StringRef Kind;
    if (Parser.parseIdentifier(Kind) || (Kind != "scratch" && Kind != "ignore"))
      return Error(NameLoc, Syntax);
    Ignore = Kind == "ignore";
  } else if (Parser.parseIdentifier(Name)) {
    return Error(NameLoc, Syntax);
  }
  if (parseEOL())
    return true;

  auto &TS = static_cast<SparcTargetStreamer &>(
      *getParser().getStreamer().getTargetStreamer());

  // Like GNU as, a register may be declared again only in the same way, and
  // its symbol may not be defined elsewhere. Only 64-bit code records the
  // declaration.
  if (is64Bit()) {
    unsigned RegNo = MRI.getEncodingValue(Reg);
    switch (TS.getRegisterDeclKind(RegNo, Ignore, Name)) {
    case SparcTargetStreamer::RegisterDeclKind::Conflict:
      return Error(RegLoc, "redefinition of global register");
    case SparcTargetStreamer::RegisterDeclKind::New:
      if (!Name.empty() && getContext().lookupSymbol(Name))
        return Error(NameLoc, "register symbol '" + Name + "' already defined");
      TS.declareRegister(RegNo, Ignore, Name);
      break;
    case SparcTargetStreamer::RegisterDeclKind::Same:
      break;
    }
  }

  if (Ignore)
    TS.emitSparcRegisterIgnore(Reg);
  else if (Name.empty())
    TS.emitSparcRegisterScratch(Reg);
  else
    TS.emitSparcRegisterName(Reg, Name);
  return false;
}

ParseStatus SparcAsmParser::parseDirective(AsmToken DirectiveID) {
  StringRef IDVal = DirectiveID.getString();

  if (IDVal == ".register")
    return parseDirectiveRegister();
  if (IDVal == ".proc") {
    // For compatibility, ignore this directive.
    // (It's supposed to be an "optimization" in the Sun assembler)
    Parser.eatToEndOfStatement();
    return ParseStatus::Success;
  }
  if (IDVal == ".seg") {
    std::string Name;
    if (Parser.parseEscapedString(Name) || Parser.parseEOL())
      return ParseStatus::Failure;

    MCSection *Section;
    uint32_t Subsection = 0;
    const MCObjectFileInfo *MCOFI = getContext().getObjectFileInfo();
    if (Name == "text") {
      Section = MCOFI->getTextSection();
    } else if (Name == "data" || Name == "data1") {
      Section = MCOFI->getDataSection();
      Subsection = Name == "data1" ? 1 : 0;
    } else if (Name == "bss") {
      Section = MCOFI->getBSSSection();
    } else {
      return Error(DirectiveID.getLoc(), "unknown segment type");
    }
    getStreamer().switchSection(Section, Subsection);
    return ParseStatus::Success;
  }

  // Let the MC layer to handle other directives.
  return ParseStatus::NoMatch;
}

// Check if the operand starting at the current token is imm+reg, with the
// register at the end, as in an [imm+reg] address, an address without
// brackets such as "jmpl 8+%i7, %g0", or a trap number. The immediate is
// everything before the last '+', and the register must be given by its
// number, as in %i6 or %r30, not as %fp or %sp.
bool SparcAsmParser::isImmPlusReg() {
  SmallVector<AsmToken, 32> Toks(32);
  Toks.resize(getLexer().peekTokens(Toks));
  Toks.insert(Toks.begin(), getLexer().getTok());

  // A register at the start is the [reg+...] form.
  unsigned RegKind;
  if (Toks[0].is(AsmToken::Percent) && Toks.size() > 1 &&
      matchRegisterName(Toks[1], RegKind))
    return false;

  int Depth = 0;
  for (size_t I = 0, N = Toks.size(); I < N; ++I) {
    switch (Toks[I].getKind()) {
    case AsmToken::LParen:
      ++Depth;
      break;
    case AsmToken::RParen:
      --Depth;
      break;
    case AsmToken::Plus: {
      if (Depth != 0 || I == 0 || I + 3 >= N ||
          !Toks[I + 1].is(AsmToken::Percent) ||
          !(Toks[I + 3].is(AsmToken::RBrac) ||
            Toks[I + 3].is(AsmToken::Comma) ||
            Toks[I + 3].is(AsmToken::EndOfStatement)))
        break;
      StringRef Name = Toks[I + 2].getString();
      return Name != "fp" && Name != "sp" &&
             matchRegisterName(Toks[I + 2], RegKind) &&
             RegKind == SparcOperand::rk_IntReg;
    }
    case AsmToken::Comma:
      if (Depth == 0)
        return false;
      break;
    case AsmToken::RBrac:
    case AsmToken::EndOfStatement:
      return false;
    default:
      break;
    }
  }
  return false;
}

// Drop the "+0" that parsePrimaryExpr left for the register of an imm+reg
// operand. It is the last thing in the expression, so it is found
// down the right side.
const MCExpr *SparcAsmParser::stripImmPlusRegBase(const MCExpr *E) {
  if (const auto *BE = dyn_cast<MCBinaryExpr>(E)) {
    if (BE->getOpcode() == MCBinaryExpr::Add &&
        BE->getRHS() == ImmPlusRegBaseExpr)
      return BE->getLHS();
    return MCBinaryExpr::create(BE->getOpcode(), BE->getLHS(),
                                stripImmPlusRegBase(BE->getRHS()), getContext(),
                                BE->getLoc());
  }
  if (const auto *SE = dyn_cast<MCSpecifierExpr>(E))
    return MCSpecifierExpr::create(stripImmPlusRegBase(SE->getSubExpr()),
                                   SE->getSpecifier(), getContext(),
                                   SE->getLoc());
  return E;
}

bool SparcAsmParser::parsePrimaryExpr(const MCExpr *&Res, SMLoc &EndLoc) {
  // The register of an imm+reg operand.
  if (ParsingImmPlusReg && getLexer().is(AsmToken::Percent)) {
    ImmPlusRegBaseStart = getLexer().getLoc();
    Parser.Lex(); // Eat the '%'.
    unsigned RegKind;
    ImmPlusRegBase = matchRegisterName(Parser.getTok(), RegKind);
    EndLoc = Parser.getTok().getEndLoc();
    ImmPlusRegBaseEnd = EndLoc;
    Parser.Lex(); // Eat the register name.
    ParsingImmPlusReg = false;
    ImmPlusRegBaseExpr = MCConstantExpr::create(0, getContext());
    Res = ImmPlusRegBaseExpr;
    return false;
  }
  return getParser().parsePrimaryExpr(Res, EndLoc, nullptr);
}

// Parse a trap number written as imm+reg, which is accepted when there is no
// condition code register, into the reg + imm operands of the instruction.
ParseStatus SparcAsmParser::parseTrapImmPlusReg(OperandVector &Operands) {
  std::unique_ptr<SparcOperand> Imm;
  ParsingImmPlusReg = true;
  ImmPlusRegBase = MCRegister();
  ParseStatus Res = parseSparcAsmOperand(Imm);
  ParsingImmPlusReg = false;
  if (!Res.isSuccess())
    return Res;
  if (!Imm->isImm() || !ImmPlusRegBase)
    return Error(Imm->getStartLoc(), "expected immediate");

  Operands.push_back(
      SparcOperand::CreateReg(ImmPlusRegBase, SparcOperand::rk_IntReg,
                              ImmPlusRegBaseStart, ImmPlusRegBaseEnd));
  Operands.push_back(SparcOperand::CreateToken("+", ImmPlusRegBaseStart));
  Operands.push_back(SparcOperand::CreateImm(stripImmPlusRegBase(Imm->getImm()),
                                             Imm->getStartLoc(),
                                             Imm->getEndLoc()));
  return ParseStatus::Success;
}

ParseStatus SparcAsmParser::parseMEMOperand(OperandVector &Operands) {
  SMLoc S, E;

  std::unique_ptr<SparcOperand> LHS;
  ParsingImmPlusReg = isImmPlusReg();
  ImmPlusRegBase = MCRegister();
  ParseStatus Res = parseSparcAsmOperand(LHS);
  ParsingImmPlusReg = false;
  if (!Res.isSuccess())
    return Res;

  if (LHS->isImm()) {
    const MCExpr *Off = LHS->getImm();
    MCRegister Base = Sparc::G0;

    // [imm+reg]. The register was read as a 0 added to the immediate. With
    // operators that bind less tightly than '+' before it, or a relocation
    // specifier such as %lo(sym)+reg, the "+0" ends up further down the right
    // side of the expression. Drop it, which leaves the immediate. If the
    // expression was folded, adding 0 did not change its value.
    if (ImmPlusRegBase) {
      Off = stripImmPlusRegBase(Off);
      Base = ImmPlusRegBase;
    }

    Operands.push_back(SparcOperand::MorphToMEMri(
        Base,
        SparcOperand::CreateImm(Off, LHS->getStartLoc(), LHS->getEndLoc())));
    return ParseStatus::Success;
  }

  if (!LHS->isIntReg())
    return Error(LHS->getStartLoc(), "invalid register kind for this operand");

  AsmToken Tok = getLexer().getTok();
  // The plus token may be followed by a register or an immediate value, the
  // minus one is always interpreted as sign for the immediate value
  if (Tok.is(AsmToken::Plus) || Tok.is(AsmToken::Minus)) {
    (void)Parser.parseOptionalToken(AsmToken::Plus);

    std::unique_ptr<SparcOperand> RHS;
    Res = parseSparcAsmOperand(RHS);
    if (Res.isNoMatch())
      return Error(getLoc(), "expected register or immediate");
    if (Res.isFailure())
      return Res;

    if (RHS->isReg() && !RHS->isIntReg())
      return Error(RHS->getStartLoc(),
                   "invalid register kind for this operand");

    Operands.push_back(
        RHS->isImm()
            ? SparcOperand::MorphToMEMri(LHS->getReg(), std::move(RHS))
            : SparcOperand::MorphToMEMrr(LHS->getReg(), std::move(RHS)));

    return ParseStatus::Success;
  }

  Operands.push_back(SparcOperand::CreateMEMr(LHS->getReg(), S, E));
  return ParseStatus::Success;
}

template <unsigned N>
ParseStatus SparcAsmParser::parseShiftAmtImm(OperandVector &Operands) {
  SMLoc S = Parser.getTok().getLoc();
  SMLoc E = SMLoc::getFromPointer(S.getPointer() - 1);

  // This is a register, not an immediate
  if (getLexer().getKind() == AsmToken::Percent)
    return ParseStatus::NoMatch;

  const MCExpr *Expr;
  if (getParser().parseExpression(Expr))
    return ParseStatus::Failure;

  const MCConstantExpr *CE = dyn_cast<MCConstantExpr>(Expr);
  if (!CE)
    return Error(S, "constant expression expected");

  if (!isUInt<N>(CE->getValue()))
    return Error(S, "immediate shift value out of range");

  Operands.push_back(SparcOperand::CreateImm(Expr, S, E));
  return ParseStatus::Success;
}

template <SparcAsmParser::TailRelocKind Kind>
ParseStatus SparcAsmParser::parseTailRelocSym(OperandVector &Operands) {
  SMLoc S = getLoc();
  SMLoc E = SMLoc::getFromPointer(S.getPointer() - 1);

  auto MatchesKind = [](uint16_t RelType) -> bool {
    switch (Kind) {
    case TailRelocKind::Load_GOT:
      // Non-TLS relocations on ld (or ldx).
      // ld [%rr + %rr], %rr, %rel(sym)
      return RelType == ELF::R_SPARC_GOTDATA_OP;
    case TailRelocKind::Add_TLS:
      // TLS relocations on add.
      // add %rr, %rr, %rr, %rel(sym)
      switch (RelType) {
      case ELF::R_SPARC_TLS_GD_ADD:
      case ELF::R_SPARC_TLS_IE_ADD:
      case ELF::R_SPARC_TLS_LDM_ADD:
      case ELF::R_SPARC_TLS_LDO_ADD:
        return true;
      default:
        return false;
      }
    case TailRelocKind::Load_TLS:
      // TLS relocations on ld (or ldx).
      // ld[x] %addr, %rr, %rel(sym)
      switch (RelType) {
      case ELF::R_SPARC_TLS_IE_LD:
      case ELF::R_SPARC_TLS_IE_LDX:
        return true;
      default:
        return false;
      }
    case TailRelocKind::Call_TLS:
      // TLS relocations on call.
      // call sym, %rel(sym)
      switch (RelType) {
      case ELF::R_SPARC_TLS_GD_CALL:
      case ELF::R_SPARC_TLS_LDM_CALL:
        return true;
      default:
        return false;
      }
    }
    llvm_unreachable("Unhandled SparcAsmParser::TailRelocKind enum");
  };

  if (getLexer().getKind() != AsmToken::Percent)
    return ParseStatus::NoMatch;

  const AsmToken Tok = Parser.getTok();
  getParser().Lex(); // Eat '%'

  if (getLexer().getKind() != AsmToken::Identifier)
    return Error(getLoc(), "expected valid identifier for operand modifier");

  StringRef Name = getParser().getTok().getIdentifier();
  uint16_t RelType = Sparc::parseSpecifier(Name);
  if (RelType == 0)
    return Error(getLoc(), "invalid relocation specifier");

  if (!MatchesKind(RelType)) {
    // Did not match the specified set of relocation types, put '%' back.
    getLexer().UnLex(Tok);
    return ParseStatus::NoMatch;
  }

  Parser.Lex(); // Eat the identifier.
  if (getLexer().getKind() != AsmToken::LParen)
    return Error(getLoc(), "expected '('");

  getParser().Lex(); // Eat '('
  const MCExpr *SubExpr;
  if (getParser().parseParenExpression(SubExpr, E))
    return ParseStatus::Failure;

  const MCExpr *Val = adjustPICRelocation(RelType, SubExpr);
  Operands.push_back(SparcOperand::CreateTailRelocSym(Val, S, E));
  return ParseStatus::Success;
}

ParseStatus SparcAsmParser::parseMembarTag(OperandVector &Operands) {
  return parseBarrierMask(Operands, /*LeonStbar=*/false);
}

ParseStatus SparcAsmParser::parseLeonStbarTag(OperandVector &Operands) {
  return parseBarrierMask(Operands, /*LeonStbar=*/true);
}

ParseStatus SparcAsmParser::parseBarrierMask(OperandVector &Operands,
                                             bool LeonStbar) {
  SMLoc S = Parser.getTok().getLoc();
  const MCExpr *EVal;
  int64_t ImmVal = 0;
  const int64_t ValidMask =
      LeonStbar ? SparcBarrier::LeonStbarMask : SparcBarrier::MembarMask;

  std::unique_ptr<SparcOperand> Mask;
  ParseStatus Res = parseSparcAsmOperand(Mask);
  if (Res.isFailure())
    return Res;
  if (Res.isSuccess()) {
    if (!Mask->isImm() || !Mask->getImm()->evaluateAsAbsolute(ImmVal) ||
        (ImmVal & ~ValidMask))
      return Error(S, LeonStbar ? "invalid stbar mask number"
                                : "invalid membar mask number");
  }

  while (getLexer().getKind() == AsmToken::Hash) {
    SMLoc TagStart = getLexer().getLoc();
    Parser.Lex(); // Eat the '#'.
    unsigned MaskVal = StringSwitch<unsigned>(Parser.getTok().getString())
                           .Case("LoadLoad", 0x1)
                           .Case("StoreLoad", 0x2)
                           .Case("LoadStore", 0x4)
                           .Case("StoreStore", 0x8)
                           .Case("Lookaside", 0x10)
                           .Case("MemIssue", 0x20)
                           .Case("Sync", 0x40)
                           .Case("WriteCombine", LeonStbar ? 0x100 : 0)
                           .Default(0);

    Parser.Lex(); // Eat the identifier token.

    if (!MaskVal)
      return Error(TagStart,
                   LeonStbar ? "unknown stbar tag" : "unknown membar tag");

    ImmVal |= MaskVal;

    if (getLexer().getKind() == AsmToken::Pipe)
      Parser.Lex(); // Eat the '|'.
  }

  EVal = MCConstantExpr::create(ImmVal, getContext());
  SMLoc E = SMLoc::getFromPointer(Parser.getTok().getLoc().getPointer() - 1);
  Operands.push_back(SparcOperand::CreateImm(EVal, S, E));
  return ParseStatus::Success;
}

ParseStatus SparcAsmParser::parseASITag(OperandVector &Operands) {
  SMLoc S = Parser.getTok().getLoc();
  SMLoc E = Parser.getTok().getEndLoc();
  int64_t ASIVal = 0;

  if (getLexer().getKind() != AsmToken::Hash) {
    // If the ASI tag provided is not a named tag, then it
    // must be a constant expression.
    ParseStatus ParseExprStatus = parseExpression(ASIVal);
    if (!ParseExprStatus.isSuccess())
      return ParseExprStatus;

    if (!isUInt<8>(ASIVal))
      return Error(S, "invalid ASI number, must be between 0 and 255");

    Operands.push_back(SparcOperand::CreateASITag(ASIVal, S, E));
    return ParseStatus::Success;
  }

  // For now we only support named tags for 64-bit/V9 systems.
  // TODO: add support for 32-bit/V8 systems.
  SMLoc TagStart = getLexer().peekTok(false).getLoc();
  Parser.Lex(); // Eat the '#'.
  const StringRef ASIName = Parser.getTok().getString();
  const SparcASITag::ASITag *ASITag = SparcASITag::lookupASITagByName(ASIName);
  if (!ASITag)
    ASITag = SparcASITag::lookupASITagByAltName(ASIName);
  Parser.Lex(); // Eat the identifier token.

  if (!ASITag)
    return Error(TagStart, "unknown ASI tag");

  ASIVal = ASITag->Encoding;

  Operands.push_back(SparcOperand::CreateASITag(ASIVal, S, E));
  return ParseStatus::Success;
}

ParseStatus SparcAsmParser::parsePrefetchTag(OperandVector &Operands) {
  SMLoc S = Parser.getTok().getLoc();
  SMLoc E = Parser.getTok().getEndLoc();
  int64_t PrefetchVal = 0;

  if (getLexer().getKind() != AsmToken::Hash) {
    // If the prefetch tag provided is not a named tag, then it
    // must be a constant expression.
    ParseStatus ParseExprStatus = parseExpression(PrefetchVal);
    if (!ParseExprStatus.isSuccess())
      return ParseExprStatus;

    if (!isUInt<8>(PrefetchVal))
      return Error(S, "invalid prefetch number, must be between 0 and 31");

    Operands.push_back(SparcOperand::CreatePrefetchTag(PrefetchVal, S, E));
    return ParseStatus::Success;
  }

  SMLoc TagStart = getLexer().peekTok(false).getLoc();
  Parser.Lex(); // Eat the '#'.
  const StringRef PrefetchName = Parser.getTok().getString();
  const SparcPrefetchTag::PrefetchTag *PrefetchTag =
      SparcPrefetchTag::lookupPrefetchTagByName(PrefetchName);
  Parser.Lex(); // Eat the identifier token.

  if (!PrefetchTag)
    return Error(TagStart, "unknown prefetch tag");

  PrefetchVal = PrefetchTag->Encoding;

  Operands.push_back(SparcOperand::CreatePrefetchTag(PrefetchVal, S, E));
  return ParseStatus::Success;
}

ParseStatus SparcAsmParser::parseCallTarget(OperandVector &Operands) {
  SMLoc S = Parser.getTok().getLoc();
  SMLoc E = SMLoc::getFromPointer(S.getPointer() - 1);

  switch (getLexer().getKind()) {
  default:
    return ParseStatus::NoMatch;
  case AsmToken::LParen:
  case AsmToken::Integer:
  case AsmToken::Identifier:
  case AsmToken::Dot:
  case AsmToken::Minus:
  case AsmToken::Plus:
  case AsmToken::Tilde:
    break;
  }

  // An imm+reg address, as in "call 8+%o7", is parsed as a memory operand.
  if (isImmPlusReg())
    return ParseStatus::NoMatch;

  const MCExpr *DestValue;
  if (getParser().parseExpression(DestValue))
    return ParseStatus::Failure;

  // A call to a small absolute address is "jmpl addr, %o7", and the address
  // must then fit in the immediate field. The immediate is taken as a 13-bit
  // field, and values up to 14 bits are accepted. Any other absolute address
  // is called with a relocation.
  int64_t Value;
  if (DestValue->evaluateAsAbsolute(Value) && isInt<15>(Value)) {
    if (!isInt<14>(Value))
      return Error(S, "call target out of range");
    Operands.push_back(SparcOperand::MorphToMEMri(
        Sparc::G0, SparcOperand::CreateImm(DestValue, S, E)));
    return ParseStatus::Success;
  }

  Operands.push_back(SparcOperand::CreateImm(DestValue, S, E));
  return ParseStatus::Success;
}

ParseStatus SparcAsmParser::parseOperand(OperandVector &Operands,
                                         StringRef Mnemonic) {

  ParseStatus Res = MatchOperandParserImpl(Operands, Mnemonic);

  // If there wasn't a custom match, try the generic matcher below. Otherwise,
  // there was a match, but an error occurred, in which case, just return that
  // the operand parsing failed.
  if (Res.isSuccess() || Res.isFailure())
    return Res;

  if (Mnemonic == "stbar" && getLexer().is(AsmToken::Hash))
    return parseLeonStbarTag(Operands);

  if (getLexer().is(AsmToken::LBrac)) {
    // Memory operand
    Operands.push_back(SparcOperand::CreateToken("[",
                                                 Parser.getTok().getLoc()));
    Parser.Lex(); // Eat the [

    if (Mnemonic == "cas" || Mnemonic == "casl" || Mnemonic == "casa" ||
        Mnemonic == "casx" || Mnemonic == "casxl" || Mnemonic == "casxa") {
      SMLoc S = Parser.getTok().getLoc();
      if (getLexer().getKind() != AsmToken::Percent)
        return Error(getLoc(), "expected register name");
      Parser.Lex(); // eat %

      unsigned RegKind;
      MCRegister Reg = matchRegisterName(Parser.getTok(), RegKind);
      if (!Reg)
        return Error(getLoc(), "expected register name");

      Parser.Lex(); // Eat the identifier token.
      SMLoc E = SMLoc::getFromPointer(Parser.getTok().getLoc().getPointer()-1);
      Operands.push_back(SparcOperand::CreateReg(Reg, RegKind, S, E));
      Res = ParseStatus::Success;
    } else {
      Res = parseMEMOperand(Operands);
      if (Res.isNoMatch())
        return Error(getLoc(), "expected register or immediate");
    }

    if (!Res.isSuccess())
      return Res;

    if (!getLexer().is(AsmToken::RBrac))
      return Error(getLoc(), "expected ']'");

    Operands.push_back(SparcOperand::CreateToken("]",
                                                 Parser.getTok().getLoc()));
    Parser.Lex(); // Eat the ]

    // Parse an optional address-space identifier after the address.
    // This will be either an immediate constant expression, or, on 64-bit
    // processors, the %asi register.
    StringRef MalformedASITag =
        is64Bit() ? "malformed ASI tag, must be %asi, a constant integer "
                    "expression, or a named tag"
                  : "malformed ASI tag, must be a constant integer expression";
    if (getLexer().is(AsmToken::Percent)) {
      SMLoc S = Parser.getTok().getLoc();
      if (!is64Bit())
        return Error(S, MalformedASITag);

      Parser.Lex(); // Eat the %.
      const AsmToken Tok = Parser.getTok();
      if (Tok.is(AsmToken::Identifier) && Tok.getString() == "asi") {
        // Here we patch the MEM operand from [base + %g0] into [base + 0]
        // as memory operations with ASI tag stored in %asi register needs
        // to use immediate offset. We need to do this because Reg addressing
        // will be parsed as Reg+G0 initially.
        // This allows forms such as `ldxa [%o0] %asi, %o0` to parse correctly.
        SparcOperand &OldMemOp = (SparcOperand &)*Operands[Operands.size() - 2];
        if (OldMemOp.isMEMrr()) {
          if (OldMemOp.getMemOffsetReg() != Sparc::G0) {
            return Error(S, "invalid operand for instruction");
          }
          Operands[Operands.size() - 2] = SparcOperand::MorphToMEMri(
              OldMemOp.getMemBase(),
              SparcOperand::CreateImm(MCConstantExpr::create(0, getContext()),
                                      OldMemOp.getStartLoc(),
                                      OldMemOp.getEndLoc()));
        }
        Parser.Lex(); // Eat the identifier.
        // In this context, we convert the register operand into
        // a plain "%asi" token since the register access is already
        // implicit in the instruction definition and encoding.
        // See LoadASI/StoreASI in SparcInstrInfo.td.
        Operands.push_back(SparcOperand::CreateToken("%asi", S));
        return ParseStatus::Success;
      }

      return Error(S, MalformedASITag);
    }

    // If we're not at the end of statement and the next token is not a comma,
    // then it is an immediate ASI value.
    if (getLexer().isNot(AsmToken::EndOfStatement) &&
        getLexer().isNot(AsmToken::Comma)) {
      Res = parseASITag(Operands);
      if (Res.isNoMatch())
        return Error(getLoc(), MalformedASITag);
      return Res;
    }
    return ParseStatus::Success;
  }

  std::unique_ptr<SparcOperand> Op;

  Res = parseSparcAsmOperand(Op);
  if (!Res.isSuccess())
    return Res;

  // Push the parsed operand into the list of operands
  Operands.push_back(std::move(Op));

  return ParseStatus::Success;
}

ParseStatus
SparcAsmParser::parseSparcAsmOperand(std::unique_ptr<SparcOperand> &Op) {
  SMLoc S = Parser.getTok().getLoc();
  SMLoc E = SMLoc::getFromPointer(Parser.getTok().getLoc().getPointer() - 1);
  const MCExpr *EVal;

  Op = nullptr;
  switch (getLexer().getKind()) {
  default:
    return ParseStatus::NoMatch;

  case AsmToken::Percent: {
    Parser.Lex(); // Eat the '%'.
    unsigned RegKind;
    if (MCRegister Reg = matchRegisterName(Parser.getTok(), RegKind)) {
      StringRef Name = Parser.getTok().getString();
      Parser.Lex(); // Eat the identifier token.

      if (Name == "ncc")
        Name = is64Bit() ? "xcc" : "icc";

      E = SMLoc::getFromPointer(Parser.getTok().getLoc().getPointer() - 1);
      if (Reg == Sparc::ICC && Name == "xcc")
        Op = SparcOperand::CreateToken("%xcc", S);
      else
        Op = SparcOperand::CreateReg(Reg, RegKind, S, E);
      return ParseStatus::Success;
    }
    ParseStatus Res = matchSparcAsmModifiers(EVal, E);
    // Neither a register name nor a relocation specifier.
    if (Res.isNoMatch())
      return Error(getLoc(), "invalid register name");
    if (Res.isFailure())
      return Res;
    E = SMLoc::getFromPointer(Parser.getTok().getLoc().getPointer() - 1);
    Op = SparcOperand::CreateImm(EVal, S, E);
    return ParseStatus::Success;
  }

  case AsmToken::Plus:
  case AsmToken::Minus:
  case AsmToken::Tilde:
  case AsmToken::Integer:
  case AsmToken::LParen:
  case AsmToken::Dot:
  case AsmToken::Identifier:
    if (getParser().parseExpression(EVal, E))
      return ParseStatus::Failure;

    Op = SparcOperand::CreateImm(EVal, S, E);
    return ParseStatus::Success;
  }
}

ParseStatus SparcAsmParser::parseBranchModifiers(OperandVector &Operands) {
  // parse (,a|,pn|,pt)+

  while (getLexer().is(AsmToken::Comma)) {
    Parser.Lex(); // Eat the comma

    if (!getLexer().is(AsmToken::Identifier))
      return Error(getLoc(), "expected branch modifier");
    StringRef modName = Parser.getTok().getString();
    if (modName == "a" || modName == "pn" || modName == "pt") {
      Operands.push_back(SparcOperand::CreateToken(modName,
                                                   Parser.getTok().getLoc()));
      Parser.Lex(); // eat the identifier.
    }
  }
  return ParseStatus::Success;
}

ParseStatus SparcAsmParser::parseExpression(int64_t &Val) {
  AsmToken Tok = getLexer().getTok();

  if (!isPossibleExpression(Tok))
    return ParseStatus::NoMatch;

  return getParser().parseAbsoluteExpression(Val);
}

MCRegister SparcAsmParser::matchRegisterName(const AsmToken &Tok,
                                             unsigned &RegKind) {
  RegKind = SparcOperand::rk_None;
  if (!Tok.is(AsmToken::Identifier))
    return SP::NoRegister;

  StringRef Name = Tok.getString();
  // Register names are case-sensitive, as in GNU as.
  MCRegister Reg = MatchRegisterName(Name);
  if (!Reg) {
    Reg = MatchRegisterAltName(Name);
    // The alternate names of %asr2-%asr6 (%ccr, %asi, %pc and %fprs) are V9
    // only.
    if (Reg && !isV9())
      return SP::NoRegister;
  }

  // %tick is V9 only. It also matches the privileged register TICK.
  if (Reg == SP::TICK && !isV9())
    return SP::NoRegister;

  // %asr1-%asr31 are new in V8. V7 only has %y, which is %asr0.
  if (Reg != SP::Y && !isV8() &&
      MRI.getRegClass(SP::ASRRegsRegClassID).contains(Reg))
    return SP::NoRegister;

  if (Reg) {
    // Some registers share a spelling (e.g. "f0" for F0/D0/Q0, "sp" for
    // O6/O6_O7). PositionOrder in SparcRegisterInfo.td makes the generated
    // matcher return the canonical one.

    // See the note in SparcRegisterInfo.td near ASRRegs register class.
    if (Reg == SP::ASR4 && Name == "tick") {
      RegKind = SparcOperand::rk_Special;
      return SP::TICK;
    }

    if (MRI.getRegClass(SP::IntRegsRegClassID).contains(Reg)) {
      RegKind = SparcOperand::rk_IntReg;
      return Reg;
    }

    // The generated matcher never returns QFP registers because of
    // PositionOrder.
    assert(!MRI.getRegClass(SP::QFPRegsRegClassID).contains(Reg));

    // Other registers do not need special handling.
    RegKind = SparcOperand::rk_Special;
    return Reg;
  }

  // If we still have no match, try custom parsing.
  // Not all registers and their spellings are modeled in td files.

  // O6 and I6 have primary AsmNames "sp" and "fp", so handle "%o6"/"%i6" here.
  if (Name == "o6") {
    RegKind = SparcOperand::rk_IntReg;
    return SP::O6;
  }
  if (Name == "i6") {
    RegKind = SparcOperand::rk_IntReg;
    return SP::I6;
  }

  // %r0 - %r31
  unsigned RegNo;
  if (Name.starts_with("r") && !Name.drop_front().getAsInteger(10, RegNo) &&
      RegNo <= 31) {
    RegKind = SparcOperand::rk_IntReg;
    return IntRegs[RegNo];
  }

  if (Name == "xcc" || Name == "ncc") {
    // FIXME:: check 64bit.
    RegKind = SparcOperand::rk_Special;
    return SP::ICC;
  }

  // The remaining names are V9 only.
  if (!isV9())
    return SP::NoRegister;

  // JPS1 extension - aliases for ASRs
  // Section 5.2.11 - Ancillary State Registers (ASRs)
  if (Name == "pcr") {
    RegKind = SparcOperand::rk_Special;
    return SP::ASR16;
  }
  if (Name == "pic") {
    RegKind = SparcOperand::rk_Special;
    return SP::ASR17;
  }
  if (Name == "dcr") {
    RegKind = SparcOperand::rk_Special;
    return SP::ASR18;
  }
  if (Name == "gsr") {
    RegKind = SparcOperand::rk_Special;
    return SP::ASR19;
  }
  if (Name == "set_softint") {
    RegKind = SparcOperand::rk_Special;
    return SP::ASR20;
  }
  if (Name == "clear_softint") {
    RegKind = SparcOperand::rk_Special;
    return SP::ASR21;
  }
  if (Name == "softint") {
    RegKind = SparcOperand::rk_Special;
    return SP::ASR22;
  }
  if (Name == "tick_cmpr") {
    RegKind = SparcOperand::rk_Special;
    return SP::ASR23;
  }
  if (Name == "stick" || Name == "sys_tick") {
    RegKind = SparcOperand::rk_Special;
    return SP::ASR24;
  }
  if (Name == "stick_cmpr" || Name == "sys_tick_cmpr") {
    RegKind = SparcOperand::rk_Special;
    return SP::ASR25;
  }

  return SP::NoRegister;
}

// Determine if an expression contains a reference to the symbol
// "_GLOBAL_OFFSET_TABLE_".
static bool hasGOTReference(const MCExpr *Expr) {
  switch (Expr->getKind()) {
  case MCExpr::Target:
    if (const MCSpecifierExpr *SE = dyn_cast<MCSpecifierExpr>(Expr))
      return hasGOTReference(SE->getSubExpr());
    break;

  case MCExpr::Constant:
    break;

  case MCExpr::Binary: {
    const MCBinaryExpr *BE = cast<MCBinaryExpr>(Expr);
    return hasGOTReference(BE->getLHS()) || hasGOTReference(BE->getRHS());
  }

  case MCExpr::SymbolRef: {
    const MCSymbolRefExpr &SymRef = *cast<MCSymbolRefExpr>(Expr);
    return (SymRef.getSymbol().getName() == "_GLOBAL_OFFSET_TABLE_");
  }

  case MCExpr::Unary:
    return hasGOTReference(cast<MCUnaryExpr>(Expr)->getSubExpr());

  case MCExpr::Specifier:
    llvm_unreachable("unused by this backend");
  }
  return false;
}

const MCSpecifierExpr *
SparcAsmParser::adjustPICRelocation(uint16_t RelType, const MCExpr *subExpr) {
  // When in PIC mode, "%lo(...)" and "%hi(...)" behave differently.
  // If the expression refers contains _GLOBAL_OFFSET_TABLE, it is
  // actually a %pc10 or %pc22 relocation. Otherwise, they are interpreted
  // as %got10 or %got22 relocation.

  if (getContext().getObjectFileInfo()->isPositionIndependent()) {
    switch (RelType) {
    default: break;
    case ELF::R_SPARC_LO10:
      RelType =
          hasGOTReference(subExpr) ? ELF::R_SPARC_PC10 : ELF::R_SPARC_GOT10;
      break;
    case ELF::R_SPARC_HI22:
      RelType =
          hasGOTReference(subExpr) ? ELF::R_SPARC_PC22 : ELF::R_SPARC_GOT22;
      break;
    }
  }

  return MCSpecifierExpr::create(subExpr, RelType, getContext());
}

// The value of a relocation specifier applied to a constant.
static int64_t foldSpecifier(uint16_t Spec, uint64_t Val) {
  switch (Spec) {
  default:
    return Val;
  case ELF::R_SPARC_HH22:
    return (Val >> 42) & 0x3fffff;
  case ELF::R_SPARC_HI22:
  case ELF::R_SPARC_LM22:
    return (Val >> 10) & 0x3fffff;
  case ELF::R_SPARC_HM10:
    return (Val >> 32) & 0x3ff;
  case ELF::R_SPARC_LO10:
    return Val & 0x3ff;
  case ELF::R_SPARC_H34:
    return (Val >> 12) & 0x3fffff;
  case ELF::R_SPARC_H44:
    return (Val >> 22) & 0x3fffff;
  case ELF::R_SPARC_M44:
    return (Val >> 12) & 0x3ff;
  case ELF::R_SPARC_L44:
    return Val & 0xfff;
  case ELF::R_SPARC_HIX22:
    return (~Val >> 10) & 0x3fffff;
  case ELF::R_SPARC_LOX10:
    return (Val & 0x3ff) | 0x1c00;
  }
}

ParseStatus SparcAsmParser::matchSparcAsmModifiers(const MCExpr *&EVal,
                                                   SMLoc &EndLoc) {
  // A relocation specifier is an identifier followed by '('.
  AsmToken Tok = Parser.getTok();
  if (!Tok.is(AsmToken::Identifier) ||
      !getLexer().peekTok().is(AsmToken::LParen))
    return ParseStatus::NoMatch;

  StringRef name = Tok.getString();

  auto VK = Sparc::parseSpecifier(name);
  switch (VK) {
  case 0:
    return Error(getLoc(), "invalid relocation specifier");

  case ELF::R_SPARC_GOTDATA_OP:
  case ELF::R_SPARC_TLS_GD_ADD:
  case ELF::R_SPARC_TLS_GD_CALL:
  case ELF::R_SPARC_TLS_IE_ADD:
  case ELF::R_SPARC_TLS_IE_LD:
  case ELF::R_SPARC_TLS_IE_LDX:
  case ELF::R_SPARC_TLS_LDM_ADD:
  case ELF::R_SPARC_TLS_LDM_CALL:
  case ELF::R_SPARC_TLS_LDO_ADD:
    // These are special-cased at tablegen level and are only valid as the
    // trailing relocation operand, see parseTailRelocSym.
    return Error(getLoc(), "unexpected relocation specifier");

  default:
    break;
  }

  // The location of the '%'.
  SMLoc Loc = SMLoc::getFromPointer(Tok.getLoc().getPointer() - 1);
  Parser.Lex(); // Eat the identifier.
  // Parse only the parenthesized operand. What follows the ')', as in
  // %lo(sym)+8, is not part of it.
  const MCExpr *subExpr;
  if (getParser().parsePrimaryExpr(subExpr, EndLoc, nullptr))
    return ParseStatus::Failure;

  EVal = adjustPICRelocation(VK, subExpr);
  if (getLexer().isNot(AsmToken::Plus) && getLexer().isNot(AsmToken::Minus))
    return ParseStatus::Success;

  // An expression can be added to or subtracted from the result. A leading
  // '-' stays with the expression, so that %lo(sym)-8+4 subtracts 4.
  bool HadImmPlusReg = ParsingImmPlusReg;
  if (getLexer().is(AsmToken::Plus)) {
    Parser.Lex();
    // In [%lo(sym)+%reg], only the register follows.
    unsigned RegKind;
    if (ParsingImmPlusReg && getLexer().is(AsmToken::Percent) &&
        matchRegisterName(getLexer().peekTok(), RegKind)) {
      const MCExpr *Reg;
      if (getParser().parseExpression(Reg, EndLoc))
        return ParseStatus::Failure;
      EVal = MCBinaryExpr::createAdd(EVal, ImmPlusRegBaseExpr, getContext());
      return ParseStatus::Success;
    }
  }
  SMLoc RestLoc = getLoc();
  const MCExpr *Rest;
  if (getParser().parseExpression(Rest, EndLoc))
    return ParseStatus::Failure;

  // The register of [%lo(sym)+8+%reg] was read as a 0 added last. Keep it
  // last, so that it is stripped from the final expression.
  const MCExpr *Base = nullptr;
  if (HadImmPlusReg && !ParsingImmPlusReg) {
    Base = ImmPlusRegBaseExpr;
    Rest = stripImmPlusRegBase(Rest);
  }

  int64_t Val;
  if (subExpr->evaluateAsAbsolute(Val)) {
    // The operand is a constant: apply the specifier to it and add the rest,
    // which leaves an ordinary immediate.
    EVal = MCBinaryExpr::createAdd(
        Rest, MCConstantExpr::create(foldSpecifier(VK, Val), getContext()),
        getContext());
  } else {
    // The operand is relocatable. Only a constant can be added, and only to
    // %lo() in 64-bit code that is not PIC, as R_SPARC_OLO10 with the
    // constant as its secondary addend. The code emitter checks that the
    // field is a 13-bit immediate.
    int64_t Addend;
    if (!Rest->evaluateAsAbsolute(Addend))
      return Error(RestLoc,
                   "cannot add a non-constant expression to %" + name + "()");
    if (VK != ELF::R_SPARC_LO10 || !is64Bit() ||
        getContext().getObjectFileInfo()->isPositionIndependent())
      return Error(Loc, "cannot do arithmetic involving %" + name +
                            "() of a relocatable symbol");
    if (!isInt<24>(Addend))
      return Error(RestLoc, "secondary addend of %lo() out of range");
    EVal = MCSpecifierExpr::create(
        MCBinaryExpr::createAdd(subExpr,
                                MCConstantExpr::create(Addend, getContext()),
                                getContext()),
        ELF::R_SPARC_OLO10, getContext(), Loc);
  }
  if (Base)
    EVal = MCBinaryExpr::createAdd(EVal, Base, getContext());
  return ParseStatus::Success;
}

bool SparcAsmParser::parseExprWithSpecifier(const MCExpr *&Res, SMLoc &E) {
  SMLoc Loc = getLoc();
  if (getLexer().getKind() != AsmToken::Identifier)
    return TokError("expected '%' relocation specifier");
  auto Spec = Sparc::parseDataSpecifier(Parser.getTok().getIdentifier());
  if (!Spec)
    return TokError("invalid relocation specifier");

  Parser.Lex();
  if (parseToken(AsmToken::LParen, "expected '('"))
    return true;

  const MCExpr *SubExpr;
  if (Parser.parseParenExpression(SubExpr, E))
    return true;
  Res = MCSpecifierExpr::create(SubExpr, Spec, getContext(), Loc);
  return false;
}

bool SparcAsmParser::parseDataExpr(const MCExpr *&Res) {
  SMLoc EndLoc;
  if (parseOptionalToken(AsmToken::Percent))
    return parseExprWithSpecifier(Res, EndLoc);
  return Parser.parseExpression(Res);
}

bool SparcAsmParser::isPossibleExpression(const AsmToken &Token) {
  switch (Token.getKind()) {
  case AsmToken::LParen:
  case AsmToken::Integer:
  case AsmToken::Identifier:
  case AsmToken::Plus:
  case AsmToken::Minus:
  case AsmToken::Tilde:
    return true;
  default:
    return false;
  }
}

extern "C" LLVM_ABI LLVM_EXTERNAL_VISIBILITY void
LLVMInitializeSparcAsmParser() {
  RegisterMCAsmParser<SparcAsmParser> A(getTheSparcTarget());
  RegisterMCAsmParser<SparcAsmParser> B(getTheSparcV9Target());
  RegisterMCAsmParser<SparcAsmParser> C(getTheSparcelTarget());
}
