//===-- llvm/MC/MCSymbolGOFF.h - GOFF Machine Code Symbols ------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file contains the MCSymbolGOFF class
///
//===----------------------------------------------------------------------===//
#ifndef LLVM_MC_MCSYMBOLGOFF_H
#define LLVM_MC_MCSYMBOLGOFF_H

#include "llvm/BinaryFormat/GOFF.h"
#include "llvm/MC/MCDirectives.h"
#include "llvm/MC/MCGOFFAttributes.h"
#include "llvm/MC/MCSectionGOFF.h"
#include "llvm/MC/MCSymbol.h"
#include "llvm/MC/MCSymbolTableEntry.h"
#include "llvm/Support/Alignment.h"

namespace llvm {

class MCContext;

class MCSymbolGOFF : public MCSymbol {

  StringRef ExternalName; // Alternate external name.

  // Associated data area of the section. Needs to be emitted first.
  MCSectionGOFF *ADA = nullptr;

  // Sort key (priority) of the PR emitted for this symbol if it is undefined.
  uint32_t SortKey = 0;

  GOFF::ESDExecutable CodeData = GOFF::ESDExecutable::ESD_EXE_Unspecified;
  GOFF::ESDLinkageType Linkage = GOFF::ESDLinkageType::ESD_LT_XPLink;

  enum SymbolFlags : uint16_t {
    SF_Hidden = 0x01,    // Symbol is hidden, aka not exported.
    SF_Weak = 0x02,      // Symbol is weak.
    SF_Indirect = 0x4,   // Symbol referenced indirectly.
    SF_Renameable = 0x8, // Symbol can be renamed.
  };

public:
  MCSymbolGOFF(const MCSymbolTableEntry *Name, bool IsTemporary)
      : MCSymbol(Name, IsTemporary) {
    setFlags(SF_Renameable);
  }

  void setADA(MCSectionGOFF *AssociatedDataArea) {
    assert(AssociatedDataArea && "ADA must be non-null");
    ADA = AssociatedDataArea;
    AssociatedDataArea->RequiresNonZeroLength = true;
  }
  MCSectionGOFF *getADA() const { return ADA; }

  void setSortKey(uint32_t Key) { SortKey = Key; }
  uint32_t getSortKey() const { return SortKey; }

  bool isExternal() const { return IsExternal; }
  void setExternal(bool Value) const { IsExternal = Value; }

  bool hasExternalName() const { return !ExternalName.empty(); }
  void setExternalName(StringRef Name) { ExternalName = Name; }
  StringRef getExternalName() const {
    return hasExternalName() ? ExternalName : getName();
  }

  void setHidden(bool Value = true) {
    modifyFlags(Value ? SF_Hidden : 0, SF_Hidden);
  }
  bool isHidden() const { return getFlags() & SF_Hidden; }
  bool isExported() const { return !isHidden(); }

  void setIndirect(bool Value = true) {
    modifyFlags(Value ? SF_Indirect : 0, SF_Indirect);
  }
  bool isIndirect() const { return getFlags() & SF_Indirect; }

  void setWeak(bool Value = true) { modifyFlags(Value ? SF_Weak : 0, SF_Weak); }
  bool isWeak() const { return getFlags() & SF_Weak; }

  void setRenameable(bool Value = true) {
    modifyFlags(Value ? SF_Renameable : 0, SF_Renameable);
  }
  bool isRenameable() const { return getFlags() & SF_Renameable; }

  void setCodeData(GOFF::ESDExecutable Value) { CodeData = Value; }
  GOFF::ESDExecutable getCodeData() const { return CodeData; }

  void setLinkage(GOFF::ESDLinkageType Value) { Linkage = Value; }
  GOFF::ESDLinkageType getLinkage() const { return Linkage; }

  GOFF::ESDBindingScope getBindingScope() const {
    return (isExternal() || !isDefined()) ? isExported()
                                                ? GOFF::ESD_BSC_ImportExport
                                                : GOFF::ESD_BSC_Library
                                          : GOFF::ESD_BSC_Section;
  }

  GOFF::ESDBindingStrength getBindingStrength() const {
    return isWeak() ? GOFF::ESDBindingStrength::ESD_BST_Weak
                    : GOFF::ESDBindingStrength::ESD_BST_Strong;
  }

  LLVM_ABI bool setSymbolAttribute(MCSymbolAttr Attribute);

  /// Return the PR section to use when emitting this symbol as a common symbol.
  LLVM_ABI MCSectionGOFF *getSectionForCommonSymbol(MCContext &Ctx,
                                                    Align ByteAlignment);

  bool isInEDSection() const {
    return isInSection() && static_cast<MCSectionGOFF &>(getSection()).isED();
  }
};
} // end namespace llvm

#endif
