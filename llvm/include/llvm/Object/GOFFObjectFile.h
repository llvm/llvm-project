//===- GOFFObjectFile.h - GOFF object file implementation -------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares the GOFFObjectFile class.
// Record classes and derivatives are also declared and implemented.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_OBJECT_GOFFOBJECTFILE_H
#define LLVM_OBJECT_GOFFOBJECTFILE_H

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/IndexedMap.h"
#include "llvm/BinaryFormat/GOFF.h"
#include "llvm/Object/ObjectFile.h"
#include "llvm/Support/Compiler.h"
#include "llvm/Support/ConvertEBCDIC.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/TargetParser/SubtargetFeature.h"
#include "llvm/TargetParser/Triple.h"

namespace llvm {

namespace object {

// RLD entry with all populated fields.
struct GOFFRelEntry {
  uint32_t REsdId;
  uint32_t PEsdId;
  uint64_t POffset;
  uint64_t RelType;
};

// GOFFRelEntry::RelType is computed based on RLD fields at offset 1, 2, 4,
// and 5.
inline uint64_t getRldType(const uint8_t *Rld) {
  // Widen byte 5 before shifting to avoid sign extension when bit 31 is set.
  return Rld[1] + (Rld[2] << 8) + (Rld[4] << 16) +
         (static_cast<uint64_t>(Rld[5]) << 24);
}

// Getters for RLD fields based on GOFFRelEntry::RelType.
inline GOFF::RLDReferenceType getRLDReferenceType(uint64_t RelType) {
  return static_cast<GOFF::RLDReferenceType>((RelType >> 4) & 0x0000000F);
}
inline GOFF::RLDReferentType getRLDReferentType(uint64_t RelType) {
  return static_cast<GOFF::RLDReferentType>((RelType) & 0x0000000F);
}
inline GOFF::RLDAction getRLDAction(uint64_t RelType) {
  return static_cast<GOFF::RLDAction>((RelType >> (8 + 1)) & 0x0000007F);
}
inline GOFF::RLDFetchStore getRLDFetchStore(uint64_t RelType) {
  return static_cast<GOFF::RLDFetchStore>((RelType >> 8) & 0x00000001);
}
inline uint8_t getRLDTargetLength(uint64_t RelType) {
  return static_cast<uint8_t>((RelType >> 16) & 0x000000FF);
}
inline uint8_t getRLDBitLength(uint64_t RelType) {
  return static_cast<uint8_t>((RelType >> (24 + 5)) & 0x00000007);
}
inline uint8_t getRLDBitOffset(uint64_t RelType) {
  return static_cast<uint8_t>((RelType >> 24) & 0x00000007);
}

class LLVM_ABI GOFFObjectFile : public ObjectFile {
  friend class GOFFSymbolRef;

  IndexedMap<const uint8_t *> EsdPtrs; // Indexed by EsdId.
  SmallVector<const uint8_t *, 256> TextPtrs;
  SmallVector<GOFFRelEntry, 256> RelEntries;

  mutable DenseMap<uint32_t, std::pair<size_t, std::unique_ptr<char[]>>>
      EsdNamesCache;

  typedef DataRefImpl SectionEntryImpl;
  // (EDID, 0)               code, r/o data section
  // (EDID,PRID)             r/w data section
  SmallVector<SectionEntryImpl, 256> SectionList;
  mutable DenseMap<uint32_t, SmallVector<uint8_t>> SectionDataCache;

  // The flag to skip GOFF ED symbols or not during symbol traversal.
  bool SkipEDSymbols = true;

  // Flattened data for all logical records (record type + continuous data
  // without headers).
  SmallVector<std::pair<GOFF::RecordType, SmallVector<uint8_t>>> FlattenedData;

  // Populate FlattenedData with all logical records.
  Error createFlattenedData();

  // Helper to get continuous data from a logical record (includes prefix +
  // continuations) Returns the number of physical records consumed (including
  // the initial record)
  Expected<unsigned> getContinuousData(SmallVectorImpl<uint8_t> &CompleteData,
                                       int DataIndex, uint16_t DataLength,
                                       const uint8_t *Record) const;

  void setRelocationData(const uint8_t *RldRecord);

public:
  // Get the flattened data structure
  const SmallVector<std::pair<GOFF::RecordType, SmallVector<uint8_t>>> &
  getFlattenedData() const {
    return FlattenedData;
  }

  Expected<StringRef> getSymbolName(SymbolRef Symbol) const;

  // Returns the z/OS archive symbol attribute bits for a symbol:
  //   bit 2 (0x4): symbol is 64-bit
  //   bit 1 (0x2): symbol uses the XPLink calling convention
  //   bit 0 (0x1): symbol resides in a writable static area (WSA)
  uint32_t getZOSSymbolArchiveAttributes(DataRefImpl Symb) const;

  GOFFObjectFile(MemoryBufferRef Object, Error &Err);
  static inline bool classof(const Binary *V) { return V->isGOFF(); }
  section_iterator section_begin() const override;
  section_iterator section_end() const override;

  uint8_t getBytesInAddress() const override { return 8; }

  StringRef getFileFormatName() const override { return "GOFF-SystemZ"; }

  Triple::ArchType getArch() const override { return Triple::systemz; }

  Expected<SubtargetFeatures> getFeatures() const override { return SubtargetFeatures(); }

  bool isRelocatableObject() const override { return true; }

  void moveSymbolNext(DataRefImpl &Symb) const override;
  basic_symbol_iterator symbol_begin() const override;
  basic_symbol_iterator symbol_end() const override;

  bool is64Bit() const override {
    return true;
  }

  bool isSectionNoLoad(DataRefImpl Sec) const;
  bool isSectionReadOnlyData(DataRefImpl Sec) const;
  bool isSectionZeroInit(DataRefImpl Sec) const;
  Error getSectionUniqueName(DataRefImpl Sec,
                             SmallVectorImpl<char> &Result) const;
  void setSkipEDSymbols(bool Skip) { SkipEDSymbols = Skip; }

private:
  // SymbolRef.
  Expected<StringRef> getSymbolName(DataRefImpl Symb) const override;
  Expected<uint64_t> getSymbolAddress(DataRefImpl Symb) const override;
  uint64_t getSymbolValueImpl(DataRefImpl Symb) const override;
  uint64_t getCommonSymbolSizeImpl(DataRefImpl Symb) const override;
  Expected<uint32_t> getSymbolFlags(DataRefImpl Symb) const override;
  Expected<SymbolRef::Type> getSymbolType(DataRefImpl Symb) const override;
  Expected<section_iterator> getSymbolSection(DataRefImpl Symb) const override;
  uint64_t getSymbolSize(DataRefImpl Symb) const;

  const uint8_t *getSymbolEsdRecord(DataRefImpl Symb) const;
  bool isSymbolUnresolved(DataRefImpl Symb) const;
  bool isSymbolIndirect(DataRefImpl Symb) const;
  bool isEDSymbol(DataRefImpl Symb) const;
  Expected<StringRef> getSymbolName(uint32_t SymIndex) const;

  // SectionRef.
  void moveSectionNext(DataRefImpl &Sec) const override;
  Expected<StringRef> getSectionName(DataRefImpl Sec) const override;
  uint64_t getSectionAddress(DataRefImpl Sec) const override;
  uint64_t getSectionSize(DataRefImpl Sec) const override;
  Expected<ArrayRef<uint8_t>>
  getSectionContents(DataRefImpl Sec) const override;
  uint64_t getSectionIndex(DataRefImpl Sec) const override { return Sec.d.a; }
  uint64_t getSectionAlignment(DataRefImpl Sec) const override;
  bool isSectionCompressed(DataRefImpl Sec) const override { return false; }
  bool isSectionText(DataRefImpl Sec) const override;
  bool isSectionData(DataRefImpl Sec) const override;
  bool isSectionBSS(DataRefImpl Sec) const override { return false; }
  bool isSectionVirtual(DataRefImpl Sec) const override { return false; }
  relocation_iterator section_rel_begin(DataRefImpl Sec) const override;
  relocation_iterator section_rel_end(DataRefImpl Sec) const override;

  const uint8_t *getSectionEdEsdRecord(DataRefImpl &Sec) const;
  const uint8_t *getSectionPrEsdRecord(DataRefImpl &Sec) const;
  const uint8_t *getSectionEdEsdRecord(uint32_t SectionIndex) const;
  const uint8_t *getSectionPrEsdRecord(uint32_t SectionIndex) const;
  uint32_t getSectionDefEsdId(DataRefImpl &Sec) const;

  // RelocationRef.
  void moveRelocationNext(DataRefImpl &Rel) const override;
  uint64_t getRelocationOffset(DataRefImpl Rel) const override;
  symbol_iterator getRelocationSymbol(DataRefImpl Rel) const override;
  uint64_t getRelocationType(DataRefImpl Rel) const override;
  void getRelocationTypeName(DataRefImpl Rel,
                             SmallVectorImpl<char> &Result) const override;
};

class GOFFSymbolRef : public SymbolRef {
public:
  GOFFSymbolRef(const SymbolRef &B) : SymbolRef(B) {
    assert(isa<GOFFObjectFile>(SymbolRef::getObject()));
  }

  const GOFFObjectFile *getObject() const {
    return cast<GOFFObjectFile>(BasicSymbolRef::getObject());
  }

  Expected<uint32_t> getSymbolGOFFFlags() const {
    return getObject()->getSymbolFlags(getRawDataRefImpl());
  }

  Expected<SymbolRef::Type> getSymbolGOFFType() const {
    return getObject()->getSymbolType(getRawDataRefImpl());
  }

  uint64_t getSize() const {
    return getObject()->getSymbolSize(getRawDataRefImpl());
  }
};

} // namespace object

} // namespace llvm

#endif
