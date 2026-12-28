//===-- X86MCCodeEmitter.cpp - Convert X86 code to machine code -----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements the X86MCCodeEmitter class.
//
//===----------------------------------------------------------------------===//

#include "MCTargetDesc/X86BaseInfo.h"
#include "MCTargetDesc/X86FixupKinds.h"
#include "MCTargetDesc/X86MCAsmInfo.h"
#include "MCTargetDesc/X86MCTargetDesc.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/BinaryFormat/ELF.h"
#include "llvm/MC/MCCodeEmitter.h"
#include "llvm/MC/MCContext.h"
#include "llvm/MC/MCExpr.h"
#include "llvm/MC/MCFixup.h"
#include "llvm/MC/MCInst.h"
#include "llvm/MC/MCInstrDesc.h"
#include "llvm/MC/MCInstrInfo.h"
#include "llvm/MC/MCRegisterInfo.h"
#include "llvm/MC/MCSubtargetInfo.h"
#include "llvm/MC/MCSymbol.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/Endian.h"
#include "llvm/Support/ErrorHandling.h"
#include <array>
#include <cassert>
#include <cstdint>

using namespace llvm;

#define DEBUG_TYPE "mccodeemitter"

namespace {

enum PrefixKind { None, REX, REX2 };

constexpr uint8_t NoOperand = 0xff;

// Larger than the 15-byte limit, which is checked after encoding, plus the up
// to 7 bytes emitConstant writes past the end.
constexpr unsigned EncodeBufferSize = 48;

// Where the operands of an opcode are encoded, derived from its MCInstrDesc.
struct EncodingInfo {
  uint64_t TSFlags;
  unsigned Opcode;

  // The MCInst operand index of each encoded field, or NoOperand.
  uint8_t Reg;    // ModRM.reg
  uint8_t RM;     // ModRM.r/m or the low opcode bits (AddRegFrm)
  uint8_t Mem;    // First of the X86::AddrNumOperands memory operands
  uint8_t VVVV;   // VEX.vvvv
  uint8_t Mask;   // EVEX.aaa
  uint8_t I8Reg;  // Register in imm8[7:4]
  uint8_t CC;     // Condition code added to the opcode
  uint8_t Next;   // First operand encoded as an immediate
  uint8_t NumOps; // End of the operands encoded as immediates

  uint8_t RegOpcodeField; // Opcode extension in ModRM.reg
  // May need an address-size, REP, LOCK or NOTRACK prefix, or a segment
  // override for a string or moffs operand.
  bool HasRarePrefix;

  EncodingInfo() = default;
  EncodingInfo(const MCInstrDesc &Desc);
};

// Encodes one instruction into a buffer of EncodeBufferSize bytes.
class InstEncoder {
  // REX (1 byte)
  // +-----+ +------+
  // | 40H | | WRXB |
  // +-----+ +------+

  // REX2 (2 bytes)
  // +-----+ +-------------------+
  // | D5H | | M | R'X'B' | WRXB |
  // +-----+ +-------------------+

  // XOP (3-byte)
  // +-----+ +--------------+ +-------------------+
  // | 8Fh | | RXB | m-mmmm | | W | vvvv | L | pp |
  // +-----+ +--------------+ +-------------------+

  // VEX2 (2 bytes)
  // +-----+ +-------------------+
  // | C5h | | R | vvvv | L | pp |
  // +-----+ +-------------------+

  // VEX3 (3 bytes)
  // +-----+ +--------------+ +-------------------+
  // | C4h | | RXB | m-mmmm | | W | vvvv | L | pp |
  // +-----+ +--------------+ +-------------------+

  // VEX_R: opcode externsion equivalent to REX.R in
  // 1's complement (inverted) form
  //
  //  1: Same as REX_R=0 (must be 1 in 32-bit mode)
  //  0: Same as REX_R=1 (64 bit mode only)

  // VEX_X: equivalent to REX.X, only used when a
  // register is used for index in SIB Byte.
  //
  //  1: Same as REX.X=0 (must be 1 in 32-bit mode)
  //  0: Same as REX.X=1 (64-bit mode only)

  // VEX_B:
  //  1: Same as REX_B=0 (ignored in 32-bit mode)
  //  0: Same as REX_B=1 (64 bit mode only)

  // VEX_W: opcode specific (use like REX.W, or used for
  // opcode extension, or ignored, depending on the opcode byte)

  // VEX_5M (VEX m-mmmmm field):
  //
  //  0b00000: Reserved for future use
  //  0b00001: implied 0F leading opcode
  //  0b00010: implied 0F 38 leading opcode bytes
  //  0b00011: implied 0F 3A leading opcode bytes
  //  0b00100: Reserved for future use
  //  0b00101: VEX MAP5
  //  0b00110: VEX MAP6
  //  0b00111: VEX MAP7
  //  0b00111-0b11111: Reserved for future use
  //  0b01000: XOP map select - 08h instructions with imm byte
  //  0b01001: XOP map select - 09h instructions with no imm byte
  //  0b01010: XOP map select - 0Ah instructions with imm dword

  // VEX_4V (VEX vvvv field): a register specifier
  // (in 1's complement form) or 1111 if unused.

  // VEX_PP: opcode extension providing equivalent
  // functionality of a SIMD prefix
  //  0b00: None
  //  0b01: 66
  //  0b10: F3
  //  0b11: F2

  // EVEX (4 bytes)
  // +-----+ +---------------+ +-------------------+ +------------------------+
  // | 62h | | RXBR' | B'mmm | | W | vvvv | U | pp | | z | L'L | b | v' | aaa |
  // +-----+ +---------------+ +-------------------+ +------------------------+

  // EVEX_L2/VEX_L (Vector Length):
  // L2 L
  //  0 0: scalar or 128-bit vector
  //  0 1: 256-bit vector
  //  1 0: 512-bit vector

  // 32-Register Support in 64-bit Mode Using EVEX with Embedded REX/REX2 Bits:
  //
  // +----------+---------+--------+-----------+---------+--------------+
  // |          |    4    |    3   |   [2:0]   | Type    | Common Usage |
  // +----------+---------+--------+-----------+---------+--------------+
  // | REG      | EVEX_R' | EVEX_R | modrm.reg | GPR, VR | Dest or Src  |
  // | VVVV     | EVEX_v' |       EVEX.vvvv    | GPR, VR | Dest or Src  |
  // | RM (VR)  | EVEX_X  | EVEX_B | modrm.r/m | VR      | Dest or Src  |
  // | RM (GPR) | EVEX_B' | EVEX_B | modrm.r/m | GPR     | Dest or Src  |
  // | BASE     | EVEX_B' | EVEX_B | modrm.r/m | GPR     | MA           |
  // | INDEX    | EVEX_U  | EVEX_X | sib.index | GPR     | MA           |
  // | VIDX     | EVEX_v' | EVEX_X | sib.index | VR      | VSIB MA      |
  // +----------+---------+--------+-----------+---------+--------------+
  //
  // * GPR  - General-purpose register
  // * VR   - Vector register
  // * VIDX - Vector index
  // * VSIB - Vector SIB
  // * MA   - Memory addressing

  MCContext &Ctx;
  const MCRegisterInfo &MRI;
  const MCInst &MI;
  const EncodingInfo &Info;
  const uint64_t TSFlags;
  const MCSubtargetInfo &STI;
  const bool Is64Bit;
  const bool HasRarePrefix;
  PrefixKind Kind = None;
  uint8_t *const Start;
  // ModRM.reg, ModRM.r/m or the memory base, and SIB.index, if present.
  MCRegister Reg, RM, IndexReg;
  uint8_t RegEnc = 0, RMEnc = 0, IndexEnc = 0;

public:
  InstEncoder(MCContext &Ctx, const MCInst &MI, const EncodingInfo &Info,
              const MCSubtargetInfo &STI, uint8_t *Start)
      : Ctx(Ctx), MRI(*Ctx.getRegisterInfo()), MI(MI), Info(Info),
        TSFlags(Info.TSFlags), STI(STI), Is64Bit(STI.hasFeature(X86::Is64Bit)),
        HasRarePrefix(Info.HasRarePrefix || MI.getFlags()), Start(Start) {
    if (Info.Reg != NoOperand) {
      Reg = getReg(Info.Reg);
      RegEnc = getEncoding(Reg);
    }
    if (Info.RM != NoOperand) {
      RM = getReg(Info.RM);
      RMEnc = getEncoding(RM);
    } else if (Info.Mem != NoOperand) {
      RM = getReg(Info.Mem + X86::AddrBaseReg);
      RMEnc = getEncoding(RM);
      IndexReg = getReg(Info.Mem + X86::AddrIndexReg);
      IndexEnc = getEncoding(IndexReg);
    }
  }

  // The emit* functions write at P and return the end of the written bytes.
  uint8_t *emitPrefix(uint8_t *P);
  uint8_t *emitBody(uint8_t *P, SmallVectorImpl<MCFixup> &Fixups);

private:
  MCRegister getReg(unsigned OpNum) const {
    return MI.getOperand(OpNum).getReg();
  }
  unsigned getEncoding(MCRegister Reg) const {
    return MRI.getEncodingValue(Reg);
  }

  static uint8_t *emitByte(uint8_t *P, uint8_t C) {
    *P = C;
    return P + 1;
  }
  // Output the constant in little endian byte order. This overwrites 8 bytes
  // regardless of Size.
  static uint8_t *emitConstant(uint8_t *P, uint64_t Val, unsigned Size) {
    support::endian::write64le(P, Val);
    return P + Size;
  }
  /// Emit segment override opcode prefix as needed.
  uint8_t *emitSegmentOverridePrefix(uint8_t *P, unsigned SegOperand) const {
    // Check for explicit segment override on memory operand.
    if (MCRegister Reg = getReg(SegOperand))
      return emitByte(P, X86::getSegmentOverridePrefixForReg(Reg));
    return P;
  }

  uint8_t *emitRarePrefix(uint8_t *P) const;
  uint8_t *emitOpcodePrefix(uint8_t *P);
  uint8_t *emitVEXOpcodePrefix(uint8_t *P) const;
  uint8_t *emitImmediate(uint8_t *P, const MCOperand &DispOp,
                         unsigned FixupKind, bool PCRel,
                         SmallVectorImpl<MCFixup> &Fixups,
                         int ImmOffset = 0) const;
  uint8_t *emitTrailingImmediate(uint8_t *P, unsigned OpNum,
                                 SmallVectorImpl<MCFixup> &Fixups) const;
  unsigned getRIPRelFixupKind(const MCOperand &Disp) const;
  uint8_t *emitMem16ModRMByte(uint8_t *P, unsigned RegOpcodeField,
                              SmallVectorImpl<MCFixup> &Fixups) const;
  uint8_t *emitMemModRMByte(uint8_t *P, unsigned RegOpcodeField,
                            SmallVectorImpl<MCFixup> &Fixups) const;
};

} // end anonymous namespace

static uint8_t modRMByte(unsigned Mod, unsigned RegOpcode, unsigned RM) {
  assert(Mod < 4 && RegOpcode < 8 && RM < 8 && "ModRM Fields out of range!");
  return RM | (RegOpcode << 3) | (Mod << 6);
}

/// \returns the appropriate fixup kind to use for an immediate in an
/// instruction with the specified TSFlags.
static MCFixupKind getImmFixupKind(uint64_t TSFlags) {
  unsigned Size = X86II::getSizeOfImm(TSFlags);
  if (X86II::isImmSigned(TSFlags)) {
    switch (Size) {
    default:
      llvm_unreachable("Unsupported signed fixup size!");
    case 4:
      return X86::reloc_signed_4byte;
    }
  }
  switch (Size) {
  default:
    llvm_unreachable("Invalid generic fixup size!");
  case 1:
    return FK_Data_1;
  case 2:
    return FK_Data_2;
  case 4:
    return FK_Data_4;
  case 8:
    return FK_Data_8;
  }
}

enum GlobalOffsetTableExprKind { GOT_None, GOT_Normal, GOT_SymDiff };

/// Check if this expression starts with  _GLOBAL_OFFSET_TABLE_ and if it is
/// of the form _GLOBAL_OFFSET_TABLE_-symbol. This is needed to support PIC on
/// ELF i386 as _GLOBAL_OFFSET_TABLE_ is magical. We check only simple case that
/// are know to be used: _GLOBAL_OFFSET_TABLE_ by itself or at the start of a
/// binary expression.
///
/// TODO: Move this to X86AsmBackend.cpp at relocation decision phase so that we
/// don't have to mess with MCExpr.
static GlobalOffsetTableExprKind
startsWithGlobalOffsetTable(const MCExpr *Expr) {
  const MCExpr *RHS = nullptr;
  if (Expr->getKind() == MCExpr::Binary) {
    const MCBinaryExpr *BE = static_cast<const MCBinaryExpr *>(Expr);
    Expr = BE->getLHS();
    RHS = BE->getRHS();
  }

  if (Expr->getKind() != MCExpr::SymbolRef)
    return GOT_None;

  const MCSymbolRefExpr *Ref = static_cast<const MCSymbolRefExpr *>(Expr);
  const MCSymbol &S = Ref->getSymbol();
  if (S.getName() != "_GLOBAL_OFFSET_TABLE_")
    return GOT_None;
  if (RHS && RHS->getKind() == MCExpr::SymbolRef)
    return GOT_SymDiff;
  return GOT_Normal;
}

static bool hasSecRelSymbolRef(const MCExpr *Expr) {
  if (Expr->getKind() == MCExpr::SymbolRef) {
    auto *Ref = static_cast<const MCSymbolRefExpr *>(Expr);
    return Ref->getSpecifier() == X86::S_COFF_SECREL;
  }
  return false;
}

namespace {

class X86MCCodeEmitter : public MCCodeEmitter {
  const MCInstrInfo &MCII;
  MCContext &Ctx;
  // Direct-mapped by opcode. A zero entry describes opcode 0, a pseudo.
  // encodeInstruction updates this, so threads must not share an emitter.
  mutable std::array<EncodingInfo, 512> InfoCache = {};

  const EncodingInfo &getInfo(unsigned Opcode) const {
    EncodingInfo &Info = InfoCache[Opcode % InfoCache.size()];
    if (Info.Opcode != Opcode)
      Info = EncodingInfo(MCII.get(Opcode));
    return Info;
  }

public:
  X86MCCodeEmitter(const MCInstrInfo &mcii, MCContext &ctx)
      : MCII(mcii), Ctx(ctx) {}
  X86MCCodeEmitter(const X86MCCodeEmitter &) = delete;
  X86MCCodeEmitter &operator=(const X86MCCodeEmitter &) = delete;
  ~X86MCCodeEmitter() override = default;

  void emitPrefix(const MCInst &MI, SmallVectorImpl<char> &CB,
                  const MCSubtargetInfo &STI) const;

  void encodeInstruction(const MCInst &MI, SmallVectorImpl<char> &CB,
                         SmallVectorImpl<MCFixup> &Fixups,
                         const MCSubtargetInfo &STI) const override;
};

} // end anonymous namespace

EncodingInfo::EncodingInfo(const MCInstrDesc &Desc)
    : TSFlags(Desc.TSFlags), Opcode(Desc.getOpcode()),
      NumOps(Desc.getNumOperands()), RegOpcodeField(0) {
  Reg = RM = Mem = VVVV = Mask = I8Reg = CC = NoOperand;
  unsigned Op = X86II::getOperandBias(Desc);
  const bool HasVEX_I8Reg = (TSFlags & X86II::ImmMask) == X86II::Imm8Reg;
  bool HasVEX_4V = TSFlags & X86II::VEX_4V;
  if (X86II::hasNewDataDest(TSFlags)) {
    VVVV = Op++;
    HasVEX_4V = false; // NDD implies VEX_4V, consumed here.
  }
  auto SetMem = [&]() {
    Mem = Op;
    Op += X86::AddrNumOperands;
  };
  auto SetMask = [&]() {
    if (TSFlags & X86II::EVEX_K)
      Mask = Op++;
  };
  auto SetVVVV = [&]() {
    if (HasVEX_4V)
      VVVV = Op++;
  };
  auto SetI8Reg = [&]() {
    if (HasVEX_I8Reg)
      I8Reg = Op++;
  };

  const uint64_t Form = TSFlags & X86II::FormMask;
  // Each row lists the fields in MCInst operand order, e.g. for MRMSrcReg:
  //   dst(ModRM.reg), mask(EVEX.aaa), src1(VEX.vvvv), src2(ModRM.r/m),
  //   src3(imm8[7:4])
  // where the Set* fields are present only if TSFlags says so. An NDD
  // destination (VEX.vvvv) comes before all of them. In the FMA4 *Op4 forms,
  // imm8[7:4] comes before ModRM.r/m.
  // clang-format off
  switch (Form) {
  default:
    // Pseudo, RawFrm, RawFrmImm*, PrefixByte and MRM_[C-F][0-9A-F]
    break;
  case X86II::RawFrmMemOffs:     --NumOps; break; // The segment is a prefix
  case X86II::RawFrmSrc:         Op += 2; break;
  case X86II::RawFrmDst:         ++Op; break;
  case X86II::RawFrmDstSrc:      Op += 3; break;
  case X86II::AddCCFrm:          CC = --NumOps; break;
  case X86II::AddRegFrm:         RM = Op++; break;
  case X86II::MRMDestReg:        RM = Op++; SetMask(); SetVVVV(); Reg = Op++; break;
  case X86II::MRMDestRegCC:      RM = Op++; Reg = Op++; CC = Op++; break;
  case X86II::MRMSrcReg:         Reg = Op++; SetMask(); SetVVVV(); RM = Op++; SetI8Reg(); break;
  case X86II::MRMSrcReg4VOp3:    Reg = Op++; RM = Op++; VVVV = Op++; break;
  case X86II::MRMSrcRegOp4:      Reg = Op++; VVVV = Op++; I8Reg = Op++; RM = Op++; break;
  case X86II::MRMSrcRegCC:       Reg = Op++; RM = Op++; CC = Op++; break;
  case X86II::MRMDestMem:
  case X86II::MRMDestMemFSIB:    SetMem(); SetMask(); SetVVVV(); Reg = Op++; break;
  case X86II::MRMDestMemCC:      SetMem(); Reg = Op++; CC = Op++; break;
  case X86II::MRMDestMem4VOp3CC: Reg = Op++; SetMem(); VVVV = Op++; CC = Op++; break;
  case X86II::MRMSrcMem:
  case X86II::MRMSrcMemFSIB:     Reg = Op++; SetMask(); SetVVVV(); SetMem(); SetI8Reg(); break;
  case X86II::MRMSrcMem4VOp3:    Reg = Op++; SetMem(); VVVV = Op++; break;
  case X86II::MRMSrcMemOp4:      Reg = Op++; VVVV = Op++; I8Reg = Op++; SetMem(); break;
  case X86II::MRMSrcMemCC:       Reg = Op++; SetMem(); CC = Op++; break;
  case X86II::MRMXrCC:           RM = Op++; CC = Op++; break;
  case X86II::MRMr0:             Reg = Op++; break;
  case X86II::MRMXmCC:           SetMem(); CC = Op++; break;
  case X86II::MRM0r: case X86II::MRM1r: case X86II::MRM2r: case X86II::MRM3r:
  case X86II::MRM4r: case X86II::MRM5r: case X86II::MRM6r: case X86II::MRM7r:
    RegOpcodeField = Form - X86II::MRM0r;
    [[fallthrough]];
  case X86II::MRMXr:             SetVVVV(); SetMask(); RM = Op++; break;
  case X86II::MRM0m: case X86II::MRM1m: case X86II::MRM2m: case X86II::MRM3m:
  case X86II::MRM4m: case X86II::MRM5m: case X86II::MRM6m: case X86II::MRM7m:
    RegOpcodeField = Form - X86II::MRM0m;
    [[fallthrough]];
  case X86II::MRMXm:             SetVVVV(); SetMask(); SetMem(); break;
  case X86II::MRM0X: case X86II::MRM1X: case X86II::MRM2X: case X86II::MRM3X:
  case X86II::MRM4X: case X86II::MRM5X: case X86II::MRM6X: case X86II::MRM7X:
    RegOpcodeField = Form - X86II::MRM0X;
    break;
  }
  // clang-format on
  Next = Op;
  assert((Mem == NoOperand ? -1 : Mem) == X86II::getMemoryOperandIdx(Desc));
  // The rounding control and the two conditional operands are in the EVEX
  // prefix.
  if (TSFlags & X86II::EVEX_RC)
    --NumOps;
  if (TSFlags & X86II::TwoConditionalOps)
    NumOps -= 2;
  assert(Next <= NumOps && "Form consumes more operands than the opcode has");
  assert((!X86II::hasImm(TSFlags) || HasVEX_I8Reg || Next < NumOps) &&
         "TSFlags indicates immediate but no operand provides it");

  HasRarePrefix = TSFlags & (X86II::AdSizeMask | X86II::REP | X86II::LOCK |
                             X86II::NOTRACK) ||
                  (Form >= X86II::RawFrmMemOffs && Form <= X86II::RawFrmDstSrc);
}

uint8_t *InstEncoder::emitImmediate(uint8_t *P, const MCOperand &DispOp,
                                    unsigned FixupKind, bool PCRel,
                                    SmallVectorImpl<MCFixup> &Fixups,
                                    int ImmOffset) const {
  unsigned Size = 4;
  switch (FixupKind) {
  case FK_Data_1:
    Size = 1;
    break;
  case FK_Data_2:
    Size = 2;
    break;
  case FK_Data_8:
    Size = 8;
    break;
  }
  const MCExpr *Expr = nullptr;
  if (DispOp.isImm()) {
    // If this is a simple integer displacement that doesn't require a
    // relocation, emit it now.
    if (!(is_contained({FK_Data_1, FK_Data_2, FK_Data_4}, FixupKind) && PCRel))
      return emitConstant(P, DispOp.getImm() + ImmOffset, Size);
    Expr = MCConstantExpr::create(DispOp.getImm(), Ctx);
  } else {
    Expr = DispOp.getExpr();
  }

  // If we have an immoffset, add it to the expression.
  if ((FixupKind == FK_Data_4 || FixupKind == FK_Data_8 ||
       FixupKind == X86::reloc_signed_4byte)) {
    GlobalOffsetTableExprKind Kind = startsWithGlobalOffsetTable(Expr);
    if (Kind != GOT_None) {
      assert(ImmOffset == 0);

      if (Size == 8) {
        FixupKind = FirstLiteralRelocationKind + ELF::R_X86_64_GOTPC64;
      } else {
        assert(Size == 4);
        FixupKind = X86::reloc_global_offset_table;
      }

      if (Kind == GOT_Normal)
        ImmOffset = P - Start;
    } else if (Expr->getKind() == MCExpr::SymbolRef) {
      if (hasSecRelSymbolRef(Expr)) {
        FixupKind = FK_SecRel_4;
      }
    } else if (Expr->getKind() == MCExpr::Binary) {
      const MCBinaryExpr *Bin = static_cast<const MCBinaryExpr *>(Expr);
      if (hasSecRelSymbolRef(Bin->getLHS()) ||
          hasSecRelSymbolRef(Bin->getRHS())) {
        FixupKind = FK_SecRel_4;
      }
    }
  }

  if (ImmOffset)
    Expr = MCBinaryExpr::createAdd(Expr, MCConstantExpr::create(ImmOffset, Ctx),
                                   Ctx, Expr->getLoc());

  // Emit a symbolic constant as a fixup and a few zero bytes.
  Fixups.push_back(MCFixup::create(P - Start, Expr, FixupKind, PCRel));
  return emitConstant(P, 0, Size);
}

unsigned InstEncoder::getRIPRelFixupKind(const MCOperand &Disp) const {
  // Enable relaxed relocation only for a MCSymbolRefExpr.  We cannot use a
  // relaxed relocation if an offset is present (e.g. x@GOTPCREL+4).
  if (!(Disp.isExpr() && isa<MCSymbolRefExpr>(Disp.getExpr())))
    return X86::reloc_riprel_4byte;

  // Certain loads for GOT references can be relocated against the symbol
  // directly if the symbol ends up in the same linkage unit.
  switch (MI.getOpcode()) {
  default:
    return X86::reloc_riprel_4byte;
  case X86::MOV64rm:
    // movq loads is a subset of reloc_riprel_4byte_relax_rex/rex2. It is a
    // special case because COFF and Mach-O don't support ELF's more
    // flexible R_X86_64_REX_GOTPCRELX/R_X86_64_CODE_4_GOTPCRELX relaxation.
    return Kind == REX2 ? X86::reloc_riprel_4byte_movq_load_rex2
                        : X86::reloc_riprel_4byte_movq_load;
  case X86::ADC32rm:
  case X86::ADD32rm:
  case X86::AND32rm:
  case X86::CMP32rm:
  case X86::MOV32rm:
  case X86::OR32rm:
  case X86::SBB32rm:
  case X86::SUB32rm:
  case X86::TEST32mr:
  case X86::XOR32rm:
  case X86::CALL64m:
  case X86::JMP64m:
  case X86::TAILJMPm64:
  case X86::TEST64mr:
  case X86::ADC64rm:
  case X86::ADD64rm:
  case X86::AND64rm:
  case X86::CMP64rm:
  case X86::OR64rm:
  case X86::SBB64rm:
  case X86::SUB64rm:
  case X86::XOR64rm:
  case X86::LEA64r:
    return Kind == REX2  ? X86::reloc_riprel_4byte_relax_rex2
           : Kind == REX ? X86::reloc_riprel_4byte_relax_rex
                         : X86::reloc_riprel_4byte_relax;
  case X86::ADD64rm_NF:
  case X86::ADD64rm_ND:
  case X86::ADD64mr_ND:
  case X86::ADD64mr_NF_ND:
  case X86::ADD64rm_NF_ND:
    return X86::reloc_riprel_4byte_relax_evex;
  }
}

// Emit ModRM and the displacement in the 16-bit addressing form.
uint8_t *
InstEncoder::emitMem16ModRMByte(uint8_t *P, unsigned RegOpcodeField,
                                SmallVectorImpl<MCFixup> &Fixups) const {
  const MCOperand &Disp = MI.getOperand(Info.Mem + X86::AddrDisp);
  if (RM) {
    // For 32-bit addressing, the row and column values in Table 2-2 are
    // basically the same. It's AX/CX/DX/BX/SP/BP/SI/DI in that order, with
    // some special cases. And the register encoding reflects that numbering.
    // For 16-bit addressing it's more fun, as shown in the SDM Vol 2A,
    // Table 2-1 "16-Bit Addressing Forms with the ModR/M byte". We can only
    // use SI/DI/BP/BX, which have "row" values 4-7 in no particular order,
    // while values 0-3 indicate the allowed combinations (base+index) of
    // those: 0 for BX+SI, 1 for BX+DI, 2 for BP+SI, 3 for BP+DI.
    //
    // R16Table[] is a lookup from the normal RegNo, to the row values from
    // Table 2-1 for 16-bit addressing modes. Where zero means disallowed.
    static const unsigned R16Table[] = {0, 0, 0, 7, 0, 6, 4, 5};
    unsigned RMfield = R16Table[RMEnc & 7];

    assert(RMfield && "invalid 16-bit base register");

    if (IndexReg) {
      unsigned IndexReg16 = R16Table[IndexEnc & 7];

      assert(IndexReg16 && "invalid 16-bit index register");
      // We must have one of SI/DI (4,5), and one of BP/BX (6,7).
      assert(((IndexReg16 ^ RMfield) & 2) &&
             "invalid 16-bit base/index register combination");
      assert(MI.getOperand(Info.Mem + X86::AddrScaleAmt).getImm() == 1 &&
             "invalid scale for 16-bit memory reference");

      // Allow base/index to appear in either order (although GAS doesn't).
      if (IndexReg16 & 2)
        RMfield = (RMfield & 1) | ((7 - IndexReg16) << 1);
      else
        RMfield = (IndexReg16 & 1) | ((7 - RMfield) << 1);
    }

    if (Disp.isImm() && isInt<8>(Disp.getImm())) {
      if (Disp.getImm() == 0 && RMfield != 6) {
        // There is no displacement; just the register.
        return emitByte(P, modRMByte(0, RegOpcodeField, RMfield));
      }
      // Use the [REG]+disp8 form, including for [BP] which cannot be encoded.
      P = emitByte(P, modRMByte(1, RegOpcodeField, RMfield));
      return emitImmediate(P, Disp, FK_Data_1, false, Fixups);
    }
    // This is the [REG]+disp16 case.
    P = emitByte(P, modRMByte(2, RegOpcodeField, RMfield));
  } else {
    assert(!IndexReg && "Unexpected index register!");
    // There is no BaseReg; this is the plain [disp16] case.
    P = emitByte(P, modRMByte(0, RegOpcodeField, 6));
  }

  // Emit 16-bit displacement for plain disp16 or [REG]+disp16 cases.
  return emitImmediate(P, Disp, FK_Data_2, false, Fixups);
}

// Emit ModRM, SIB and the displacement for the memory operand.
uint8_t *InstEncoder::emitMemModRMByte(uint8_t *P, unsigned RegOpcodeField,
                                       SmallVectorImpl<MCFixup> &Fixups) const {
  const MCOperand &Disp = MI.getOperand(Info.Mem + X86::AddrDisp);
  const MCOperand &Scale = MI.getOperand(Info.Mem + X86::AddrScaleAmt);
  MCRegister BaseReg = RM;
  const uint64_t Form = TSFlags & X86II::FormMask;
  const bool ForceSIB =
      Form == X86II::MRMSrcMemFSIB || Form == X86II::MRMDestMemFSIB;

  // Handle %rip relative addressing.
  if (BaseReg == X86::RIP ||
      BaseReg == X86::EIP) { // [disp32+rIP] in X86-64 mode
    assert(Is64Bit && "Rip-relative addressing requires 64-bit mode");
    assert(!IndexReg && !ForceSIB && "Invalid rip-relative address");
    P = emitByte(P, modRMByte(0, RegOpcodeField, 5));

    // rip-relative addressing is actually relative to the *next* instruction.
    // Since an immediate can follow the mod/rm byte for an instruction, this
    // means that we need to bias the displacement field of the instruction with
    // the size of the immediate field. If we have this case, add it into the
    // expression to emit.
    // Note: rip-relative addressing using immediate displacement values should
    // not be adjusted, assuming it was the user's intent.
    int ImmSize = !Disp.isImm() && X86II::hasImm(TSFlags)
                      ? X86II::getSizeOfImm(TSFlags)
                      : 0;
    return emitImmediate(P, Disp, getRIPRelFixupKind(Disp), true, Fixups,
                         -ImmSize);
  }

  bool IsAdSize16 = STI.hasFeature(X86::Is32Bit) &&
                    (TSFlags & X86II::AdSizeMask) == X86II::AdSize16;

  // 16-bit addressing forms of the ModR/M byte have a different encoding for
  // the R/M field and are far more limited in which registers can be used.
  // 64-bit mode has no 16-bit addressing.
  if (IsAdSize16 || (!Is64Bit && X86_MC::is16BitMemOperand(MI, Info.Mem, STI)))
    return emitMem16ModRMByte(P, RegOpcodeField, Fixups);

  unsigned BaseRegNo = RMEnc & 7;

  // Check for presence of {disp8} or {disp32} pseudo prefixes.
  bool UseDisp8 = MI.getFlags() & X86::IP_USE_DISP8;
  bool UseDisp32 = MI.getFlags() & X86::IP_USE_DISP32;

  // We only allow no displacement if no pseudo prefix is present.
  bool AllowNoDisp = !UseDisp8 && !UseDisp32;
  // Disp8 is allowed unless the {disp32} prefix is present.
  bool AllowDisp8 = !UseDisp32;

  // Determine whether a SIB byte is needed.
  bool HasSIB = ForceSIB || X86II::needSIB(BaseReg, IndexReg, Is64Bit);
  if (!HasSIB) {
    if (!BaseReg) { // [disp32]     in X86-32 mode
      P = emitByte(P, modRMByte(0, RegOpcodeField, 5));
      return emitImmediate(P, Disp, FK_Data_4, false, Fixups);
    }
    // If the displacement is @tlscall, treat it as a zero.
    if (Disp.isExpr() && BaseRegNo != N86::EBP) {
      auto *Sym = dyn_cast<MCSymbolRefExpr>(Disp.getExpr());
      if (Sym && Sym->getSpecifier() == X86::S_TLSCALL) {
        // This is exclusively used by call *a@tlscall(base). The relocation
        // (R_386_TLSCALL or R_X86_64_TLSCALL) applies to the beginning.
        Fixups.push_back(MCFixup::create(0, Sym, FK_NONE));
        return emitByte(P, modRMByte(0, RegOpcodeField, BaseRegNo));
      }
    }
  }

  // The most general encoding is [REG+disp32]. Displacement may be 0 for [EBP],
  // [R13], [R21], [R29] case if {disp32} pseudo prefix prevents using disp8.
  unsigned Mod = 2;
  int ImmOffset = 0;
  if (!BaseReg) {
    // If there is no base register, we emit the special case SIB byte with
    // MOD=0, BASE=5, to JUST get the index, scale, and displacement.
    Mod = 0;
  } else if (Disp.isImm() && Disp.getImm() == 0 && AllowNoDisp &&
             // Base reg can't be EBP/RBP/R13/R21/R29 as that would end up with
             // '5' as the base field, but that is the magic [*] nomenclature
             // that indicates no base when mod=0. For these cases we'll emit a
             // 0 displacement instead.
             BaseRegNo != N86::EBP) {
    // Emit no displacement ModR/M byte
    Mod = 0;
  } else if (Disp.isImm() && AllowDisp8 &&
             X86II::isDispOrCDisp8(TSFlags, Disp.getImm(), &ImmOffset)) {
    // Displacement fits in a byte or matches an EVEX compressed disp8, use
    // disp8 encoding. This also handles EBP/R13/R21/R29 base with 0
    // displacement unless {disp32} pseudo prefix was used.
    Mod = 1;
  }

  if (HasSIB) {
    // We need a SIB byte, so start by outputting the ModR/M byte first
    assert(IndexReg != X86::ESP && IndexReg != X86::RSP &&
           "Cannot use ESP as index reg!");
    // Calculate what the SS field value should be...
    static const unsigned SSTable[] = {~0U, 0, 1, ~0U, 2, ~0U, ~0U, ~0U, 3};
    unsigned SS = SSTable[Scale.getImm()];
    P = emitByte(P, modRMByte(Mod, RegOpcodeField, 4));
    // SIB byte is in the same format as the modRMByte.
    P = emitByte(
        P, modRMByte(SS, IndexReg ? IndexEnc & 7 : 4, BaseReg ? BaseRegNo : 5));
  } else {
    P = emitByte(P, modRMByte(Mod, RegOpcodeField, BaseRegNo));
  }

  // Do we need to output a displacement?
  if (Mod == 1) {
    P = emitConstant(P, Disp.getImm() + ImmOffset, 1);
  } else if (Mod == 2 || !BaseReg) {
    P = emitImmediate(P, Disp,
                      !HasSIB && MI.getOpcode() == X86::MOV32rm
                          ? X86::reloc_signed_4byte_relax
                          : X86::reloc_signed_4byte,
                      false, Fixups);
  }
  return P;
}

static bool isHighByteReg(MCRegister Reg) {
  return Reg == X86::AH || Reg == X86::BH || Reg == X86::CH || Reg == X86::DH;
}

// AVX instructions are encoded using an encoding scheme that combines
// prefix bytes, opcode extension field, operand encoding fields, and vector
// length encoding capability into a new prefix, referred to as VEX.

// The majority of the AVX-512 family of instructions (operating on
// 512/256/128-bit vector register operands) are encoded using a new prefix
// (called EVEX).

// XOP is a revised subset of what was originally intended as SSE5. It was
// changed to be similar but not overlapping with AVX.

/// Emit XOP, VEX2, VEX3 or EVEX prefix.
uint8_t *InstEncoder::emitVEXOpcodePrefix(uint8_t *P) const {
  assert(!(TSFlags & X86II::LOCK) && "Can't have LOCK VEX.");
#ifndef NDEBUG
  for (const MCOperand &MO : MI) {
    if (MO.isReg() && isHighByteReg(MO.getReg()))
      report_fatal_error(
          "Cannot encode high byte register in VEX/EVEX-prefixed instruction");
  }
#endif

  static_assert(X86II::PD >> X86II::OpPrefixShift == 1 &&
                X86II::XS >> X86II::OpPrefixShift == 2 &&
                X86II::XD >> X86II::OpPrefixShift == 3);
  // 0: none, 1: 66, 2: F3, 3: F2
  const unsigned VEX_PP =
      (TSFlags & X86II::OpPrefixMask) >> X86II::OpPrefixShift;
  // Indexed by the OpMap field: OB, TB, T8, TA, XOP8-XOPA, ThreeDNow, T_MAP4-7.
  // TB, T8 and TA imply the leading opcode bytes 0F, 0F 38 and 0F 3A.
  static const uint8_t MapTable[16] = {0, 1, 2, 3, 8, 9, 10, 0, 4, 5, 6, 7};
  const unsigned VEX_5M =
      MapTable[(TSFlags & X86II::OpMapMask) >> X86II::OpMapShift];
  assert(VEX_5M && "Invalid prefix!");

  const bool W = TSFlags & X86II::REX_W;
  bool VEX_L = TSFlags & X86II::VEX_L, EVEX_L2 = TSFlags & X86II::EVEX_L2;
  unsigned B = RMEnc >> 3 & 1, X, B2 = X86II::isApxExtendedReg(RM);
  unsigned VEX_4V = 0, EVEX_V2 = 0;
  unsigned X2 = (TSFlags & X86II::EVEX_U) != 0;
  unsigned EVEX_aaa = TSFlags & X86II::EVEX_NF ? 4 : 0;
  if (Info.Mem == NoOperand) {
    // Bit 4 of the register is in B' for GPR and X for vector registers.
    X = B2 ? 0 : RMEnc >> 4 & 1;
  } else {
    X = IndexEnc >> 3 & 1;
    // Index can be a vector register while X2 is used to extend GPR only.
    if (X86II::isApxExtendedReg(IndexReg))
      X2 = 1;
    else // Only needed with VSIB which don't use VVVV.
      EVEX_V2 = IndexEnc >> 4 & 1;
  }
  if (Info.VVVV != NoOperand) {
    VEX_4V = getEncoding(getReg(Info.VVVV));
    EVEX_V2 = VEX_4V >> 4 & 1;
  }
  if (Info.Mask != NoOperand)
    EVEX_aaa = getEncoding(getReg(Info.Mask));
  if (TSFlags & X86II::TwoConditionalOps) {
    // OF, SF, ZF and CF reuse VEX_4V bits but are not reversed
    VEX_4V = ~MI.getOperand(Info.NumOps).getImm();
    const unsigned SC = MI.getOperand(Info.NumOps + 1).getImm();
    EVEX_V2 = ~(SC >> 3) & 1;
    EVEX_aaa = SC & 7;
  }
  if ((TSFlags & X86II::EVEX_B) && Info.RM != NoOperand &&
      Info.Reg != NoOperand) {
    // L'L is the rounding control, or 0 if there is none.
    const unsigned EVEX_rc =
        TSFlags & X86II::EVEX_RC ? MI.getOperand(Info.NumOps).getImm() : 0;
    assert(EVEX_rc <= 3 && "Invalid rounding control!");
    VEX_L = EVEX_rc & 1;
    EVEX_L2 = EVEX_rc & 2;
  }

  assert(((TSFlags & X86II::EncodingMask) == X86II::EVEX ||
          !((RegEnc | RMEnc | IndexEnc | VEX_4V) & 16)) &&
         "Register requires EVEX");
  const unsigned NotR = (~RegEnc >> 3 & 1) << 7;
  const unsigned FirstPayload = NotR | (X ^ 1) << 6 | (B ^ 1) << 5;
  const unsigned Not4V = (~VEX_4V & 0xf) << 3;
  const unsigned LastPayload = Not4V | VEX_L << 2 | VEX_PP;
  switch (TSFlags & X86II::EncodingMask) {
  case X86II::VEX:
    // VEX2 has no W, X, B or map field and implies map 0F.
    if (!(W | X | B) && VEX_5M == 1 && !(MI.getFlags() & X86::IP_USE_VEX3)) {
      P = emitByte(P, 0xC5);
      return emitByte(P, NotR | LastPayload);
    }
    [[fallthrough]];
  case X86II::XOP:
    P = emitByte(P,
                 (TSFlags & X86II::EncodingMask) == X86II::XOP ? 0x8F : 0xC4);
    P = emitByte(P, FirstPayload | VEX_5M);
    return emitByte(P, W << 7 | LastPayload);
  case X86II::EVEX:
    assert(!(VEX_5M & 8) && "invalid mmm fields for EVEX!");
    P = emitByte(P, 0x62);
    P = emitByte(P, FirstPayload | (~RegEnc >> 4 & 1) << 4 | B2 << 3 | VEX_5M);
    P = emitByte(P, W << 7 | Not4V | (X2 ^ 1) << 2 | VEX_PP);
    return emitByte(P, ((TSFlags & X86II::EVEX_Z) != 0) << 7 | EVEX_L2 << 6 |
                           VEX_L << 5 | ((TSFlags & X86II::EVEX_B) != 0) << 4 |
                           (EVEX_V2 ^ 1) << 3 | EVEX_aaa);
  }
  llvm_unreachable("Not a VEX, XOP or EVEX encoding");
}

/// Emit all instruction prefixes prior to the opcode.
uint8_t *InstEncoder::emitOpcodePrefix(uint8_t *P) {
  // OpSize32 needs a prefix only in 16-bit mode.
  if (HasRarePrefix || TSFlags & (X86II::OpSize16 | X86II::OpPrefixMask) ||
      STI.hasFeature(X86::Is16Bit)) {
    // Emit the operand size opcode prefix as needed.
    if ((TSFlags & X86II::OpSizeMask) ==
        (STI.hasFeature(X86::Is16Bit) ? X86II::OpSize32 : X86II::OpSize16))
      P = emitByte(P, 0x66);
    // Emit the LOCK opcode prefix.
    if (TSFlags & X86II::LOCK || MI.getFlags() & X86::IP_HAS_LOCK)
      P = emitByte(P, 0xF0);
    // Emit the NOTRACK opcode prefix.
    if (TSFlags & X86II::NOTRACK || MI.getFlags() & X86::IP_HAS_NOTRACK)
      P = emitByte(P, 0x3E);
    switch (TSFlags & X86II::OpPrefixMask) {
    case X86II::PD: // 66
      P = emitByte(P, 0x66);
      break;
    case X86II::XS: // F3
      P = emitByte(P, 0xF3);
      break;
    case X86II::XD: // F2
      P = emitByte(P, 0xF2);
      break;
    }
  }

  // Emit REX prefix which specifies
  //   1) 64-bit instructions,
  //   2) non-default operand size, and
  //   3) use of X86-64 extended registers.
  if (Is64Bit) {
    // If it accesses SPL, BPL, SIL, or DIL, then it requires a REX prefix.
    bool ForceREX = X86II::isX86_64NonExtLowByteReg(Reg) ||
                    X86II::isX86_64NonExtLowByteReg(RM) ||
                    MI.getFlags() & X86::IP_USE_REX;
    if (STI.getTargetTriple().isX32()) {
      // GOTTPOFF and TLSDESC relocations require a REX prefix to allow
      // linker optimizations: even if the instructions we see may not require
      // any prefix, they may be replaced by instructions that do. This is
      // handled as a special case here so that it also works for hand-written
      // assembly without the user needing to write REX, as with GNU as.
      for (const MCOperand &MO : MI) {
        const auto *Ref =
            MO.isExpr() ? dyn_cast<MCSymbolRefExpr>(MO.getExpr()) : nullptr;
        if (Ref && (Ref->getSpecifier() == X86::S_GOTTPOFF ||
                    Ref->getSpecifier() == X86::S_TLSDESC))
          ForceREX = true;
      }
    }

    const unsigned WRXB = ((TSFlags & X86II::REX_W) != 0) << 3 |
                          (RegEnc >> 3 & 1) << 2 | (IndexEnc >> 3 & 1) << 1 |
                          (RMEnc >> 3 & 1);
    // Not M bit here by intention b/c
    // 1. No guarantee that REX2 is supported by arch w/o explict EGPR
    // 2. REX2 is longer than 0FH
    if (((RegEnc | IndexEnc | RMEnc) & 16) ||
        (TSFlags & X86II::ExplicitOpPrefixMask) == X86II::ExplicitREX2Prefix ||
        MI.getFlags() & X86::IP_USE_REX2) {
      Kind = REX2;
      P = emitByte(P, 0xD5);
      P = emitByte(P, ((TSFlags & X86II::OpMapMask) == X86II::TB) << 7 |
                          (RegEnc >> 4 & 1) << 6 | (IndexEnc >> 4 & 1) << 5 |
                          (RMEnc >> 4 & 1) << 4 | WRXB);
    } else if (WRXB || ForceREX) {
      Kind = REX;
      P = emitByte(P, 0x40 | WRXB);
    }
    if (Kind != None && (isHighByteReg(Reg) || isHighByteReg(RM)))
      report_fatal_error(
          "Cannot encode high byte register in REX-prefixed instruction");
  } else {
    assert(!(TSFlags & X86II::REX_W) && "REX.W requires 64bit mode.");
  }

  // 0x0F escape code must be emitted just before the opcode.
  switch (TSFlags & X86II::OpMapMask) {
  case X86II::TB: // Two-byte opcode map
    // Encoded by M bit in REX2
    if (Kind == REX2)
      break;
    [[fallthrough]];
  case X86II::ThreeDNow: // 0F 0F, second 0F emitted by emitBody.
    P = emitByte(P, 0x0F);
    break;
  case X86II::T8: // 0F 38
    P = emitByte(P, 0x0F);
    P = emitByte(P, 0x38);
    break;
  case X86II::TA: // 0F 3A
    P = emitByte(P, 0x0F);
    P = emitByte(P, 0x3A);
    break;
  }
  return P;
}

// Emit the repeat and address-size prefixes, and the segment override for a
// string or moffs operand.
uint8_t *InstEncoder::emitRarePrefix(uint8_t *P) const {
  int MemoryOperand = Info.Mem != NoOperand ? Info.Mem : -1;
  // Emit the repeat opcode prefix as needed.
  unsigned Flags = MI.getFlags();
  if (TSFlags & X86II::REP || Flags & X86::IP_HAS_REPEAT)
    P = emitByte(P, 0xF3);
  if (Flags & X86::IP_HAS_REPEAT_NE)
    P = emitByte(P, 0xF2);

  // Emit the address size opcode prefix as needed.
  if (X86_MC::needsAddressSizeOverride(MI, STI, MemoryOperand, TSFlags) ||
      Flags & X86::IP_HAS_AD_SIZE)
    P = emitByte(P, 0x67);

  switch (TSFlags & X86II::FormMask) {
  default:
    break;
  case X86II::RawFrmDstSrc:
    // Emit segment override opcode prefix as needed (not for %ds).
    if (getReg(2) != X86::DS)
      P = emitSegmentOverridePrefix(P, 2);
    break;
  case X86II::RawFrmSrc:
    // Emit segment override opcode prefix as needed (not for %ds).
    if (getReg(1) != X86::DS)
      P = emitSegmentOverridePrefix(P, 1);
    break;
  case X86II::RawFrmMemOffs:
    // Emit segment override opcode prefix as needed.
    P = emitSegmentOverridePrefix(P, 1);
    break;
  }
  return P;
}

/// Emit all instruction prefixes.
uint8_t *InstEncoder::emitPrefix(uint8_t *P) {
  // Emit the memory operand's segment override opcode prefix as needed.
  if (Info.Mem != NoOperand)
    P = emitSegmentOverridePrefix(P, Info.Mem + X86::AddrSegmentReg);
  // In 64-bit mode, a 64-bit base register alone needs no address size prefix.
  if (HasRarePrefix || (Info.Mem != NoOperand &&
                        (!Is64Bit || IndexReg ||
                         !MRI.getRegClass(X86::GR64RegClassID).contains(RM))))
    P = emitRarePrefix(P);

  // REX prefix is optional, but if used must be immediately before the opcode
  // Encoding type for this instruction.
  if (TSFlags & X86II::EncodingMask)
    return emitVEXOpcodePrefix(P);
  return emitOpcodePrefix(P);
}

uint8_t *
InstEncoder::emitTrailingImmediate(uint8_t *P, unsigned OpNum,
                                   SmallVectorImpl<MCFixup> &Fixups) const {
  return emitImmediate(P, MI.getOperand(OpNum), getImmFixupKind(TSFlags),
                       X86II::isImmPCRel(TSFlags), Fixups);
}

static bool isPCRel32Branch(const MCInst &MI) {
  unsigned Opcode = MI.getOpcode();
  if (Opcode != X86::CALL64pcrel32 && Opcode != X86::JMP_4 &&
      Opcode != X86::JCC_4)
    return false;
  const MCOperand &Op = MI.getOperand(0);
  if (!Op.isExpr())
    return false;
  auto *Ref = dyn_cast<MCSymbolRefExpr>(Op.getExpr());
  return Ref && Ref->getSpecifier() == X86::S_None;
}

// Emit the opcode, ModRM, SIB, displacement and immediates.
uint8_t *InstEncoder::emitBody(uint8_t *P, SmallVectorImpl<MCFixup> &Fixups) {
  const uint64_t Form = TSFlags & X86II::FormMask;
  const bool Is3DNow = (TSFlags & X86II::OpMapMask) == X86II::ThreeDNow;
  uint8_t BaseOpcode = X86II::getBaseOpcodeFor(TSFlags);
  if (Is3DNow)
    BaseOpcode = 0x0F; // Weird 3DNow! encoding.

  unsigned OpcodeOffset = 0;
  unsigned NumOps = Info.NumOps;
  unsigned CurOp = Info.Next;
  if (Info.CC != NoOperand) {
    OpcodeOffset = MI.getOperand(Info.CC).getImm();
    assert((Form != X86II::AddCCFrm || OpcodeOffset < 16) &&
           "Unexpected opcode offset!");
  } else if (Form == X86II::AddRegFrm) {
    OpcodeOffset = RMEnc & 7;
  }
  P = emitByte(P, BaseOpcode + OpcodeOffset);

  const unsigned RegOpcodeField =
      Info.Reg != NoOperand ? RegEnc & 7 : Info.RegOpcodeField;
  if (Info.Mem != NoOperand) {
    P = emitMemModRMByte(P, RegOpcodeField, Fixups);
  } else if (Form >= X86II::MRM_C0) {
    P = emitByte(P, 0xC0 + Form - X86II::MRM_C0);
  } else if (Form > X86II::PrefixByte) {
    assert((Info.RM != NoOperand || Info.Reg != NoOperand ||
            (Form >= X86II::MRM0X && Form <= X86II::MRM7X)) &&
           "Unknown form");
    P = emitByte(P, modRMByte(3, RegOpcodeField, RMEnc & 7));
  } else if (Form == X86II::RawFrmImm8 || Form == X86II::RawFrmImm16) {
    P = emitTrailingImmediate(P, CurOp, Fixups);
    P = emitImmediate(P, MI.getOperand(CurOp + 1),
                      Form == X86II::RawFrmImm8 ? FK_Data_1 : FK_Data_2, false,
                      Fixups);
    CurOp += 2;
  } else if (Is64Bit && isPCRel32Branch(MI)) {
    P = emitImmediate(P, MI.getOperand(CurOp++), X86::reloc_branch_4byte_pcrel,
                      true, Fixups);
  }

  if (Info.I8Reg != NoOperand) {
    // The last source register of a 4 operand instruction in AVX is encoded
    // in bits[7:4] of a immediate byte.
    unsigned I8RegNum = getEncoding(getReg(Info.I8Reg));
    assert(I8RegNum < 16 && "Register encoding out of range");
    I8RegNum <<= 4;
    if (CurOp != NumOps) {
      unsigned Val = MI.getOperand(CurOp++).getImm();
      assert(Val < 16 && "Immediate operand value out of range");
      I8RegNum |= Val;
    }
    P = emitByte(P, I8RegNum);
  } else {
    // If there is a remaining operand, it must be a trailing immediate. Emit it
    // according to the right size for the instruction. Some instructions
    // (SSE4a extrq and insertq) have two trailing immediates.
    while (CurOp != NumOps)
      P = emitTrailingImmediate(P, CurOp++, Fixups);
  }
  assert(CurOp == NumOps && "Cannot encode all operands");

  if (Is3DNow)
    P = emitByte(P, X86II::getBaseOpcodeFor(TSFlags));
  return P;
}

void X86MCCodeEmitter::emitPrefix(const MCInst &MI, SmallVectorImpl<char> &CB,
                                  const MCSubtargetInfo &STI) const {
  const EncodingInfo &Info = getInfo(MI.getOpcode());

  // Pseudo instructions don't get encoded.
  if (X86II::isPseudo(Info.TSFlags))
    return;

  uint8_t Buf[EncodeBufferSize];
  uint8_t *End = InstEncoder(Ctx, MI, Info, STI, Buf).emitPrefix(Buf);
  CB.append(Buf, End);
}

void X86_MC::emitPrefix(MCCodeEmitter &MCE, const MCInst &MI,
                        SmallVectorImpl<char> &CB, const MCSubtargetInfo &STI) {
  static_cast<X86MCCodeEmitter &>(MCE).emitPrefix(MI, CB, STI);
}

void X86MCCodeEmitter::encodeInstruction(const MCInst &MI,
                                         SmallVectorImpl<char> &CB,
                                         SmallVectorImpl<MCFixup> &Fixups,
                                         const MCSubtargetInfo &STI) const {
  const EncodingInfo &Info = getInfo(MI.getOpcode());

  // Pseudo instructions don't get encoded.
  if (X86II::isPseudo(Info.TSFlags))
    return;

  uint8_t Buf[EncodeBufferSize];
  InstEncoder Encoder(Ctx, MI, Info, STI, Buf);
  uint8_t *End = Encoder.emitBody(Encoder.emitPrefix(Buf), Fixups);
  if (End - Buf > 15)
    Ctx.reportError(MI.getLoc(), "instruction length exceeds the limit of 15");
  CB.append(Buf, End);
}

MCCodeEmitter *llvm::createX86MCCodeEmitter(const MCInstrInfo &MCII,
                                            MCContext &Ctx) {
  return new X86MCCodeEmitter(MCII, Ctx);
}
