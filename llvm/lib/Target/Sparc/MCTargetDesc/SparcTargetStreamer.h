//===-- SparcTargetStreamer.h - Sparc Target Streamer ----------*- C++ -*--===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_SPARC_MCTARGETDESC_SPARCTARGETSTREAMER_H
#define LLVM_LIB_TARGET_SPARC_MCTARGETDESC_SPARCTARGETSTREAMER_H

#include "llvm/MC/MCELFStreamer.h"
#include "llvm/MC/MCStreamer.h"

namespace llvm {

class formatted_raw_ostream;

class SparcTargetStreamer : public MCTargetStreamer {
  virtual void anchor();

  // How each of %g0-%g7 was declared by .register in 64-bit code. This lives
  // in the target streamer so that it is shared by all inline asm statements
  // and the code generator.
  struct GlobalRegDecl {
    bool Declared = false;
    bool Ignore = false;
    std::string Name; // Empty for #scratch.
  };
  GlobalRegDecl GlobalRegDecls[8];

public:
  SparcTargetStreamer(MCStreamer &S);

  enum class RegisterDeclKind { New, Same, Conflict };
  /// Compare a .register declaration of global register number \p RegNo in
  /// 64-bit code with an earlier one. Like GNU as, a register may be declared
  /// again only in the same way.
  RegisterDeclKind getRegisterDeclKind(unsigned RegNo, bool Ignore,
                                       StringRef Name) const;
  /// Record the first .register declaration of global register number
  /// \p RegNo in 64-bit code.
  void declareRegister(unsigned RegNo, bool Ignore, StringRef Name);
  /// Emit ".register <reg>, #ignore".
  virtual void emitSparcRegisterIgnore(unsigned reg){};
  /// Emit ".register <reg>, #scratch".
  virtual void emitSparcRegisterScratch(unsigned reg){};
  /// Emit ".register <reg>, <name>".
  virtual void emitSparcRegisterName(unsigned reg, StringRef Name) {}
};

// This part is for ascii assembly output
class SparcTargetAsmStreamer : public SparcTargetStreamer {
  formatted_raw_ostream &OS;

public:
  SparcTargetAsmStreamer(MCStreamer &S, formatted_raw_ostream &OS);
  void emitSparcRegisterIgnore(unsigned reg) override;
  void emitSparcRegisterScratch(unsigned reg) override;
  void emitSparcRegisterName(unsigned reg, StringRef Name) override;
};

// This part is for ELF object output
class SparcTargetELFStreamer : public SparcTargetStreamer {
  bool Is64Bit;
  // Whether a register symbol was emitted for each of %g0-%g7.
  bool HasRegisterSymbol[8] = {};

  void emitRegisterSymbol(unsigned reg, StringRef Name);

public:
  SparcTargetELFStreamer(MCStreamer &S, const MCSubtargetInfo &STI);
  MCELFStreamer &getStreamer();
  void emitSparcRegisterIgnore(unsigned reg) override {}
  void emitSparcRegisterScratch(unsigned reg) override;
  void emitSparcRegisterName(unsigned reg, StringRef Name) override;
};
} // end namespace llvm

#endif
