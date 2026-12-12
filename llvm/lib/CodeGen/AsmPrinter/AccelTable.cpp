//===- llvm/CodeGen/AsmPrinter/AccelTable.cpp - Accelerator Tables --------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file contains support for writing accelerator tables.
//
//===----------------------------------------------------------------------===//

#include "llvm/CodeGen/AccelTable.h"
#include "DwarfCompileUnit.h"
#include "DwarfUnit.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Twine.h"
#include "llvm/BinaryFormat/Dwarf.h"
#include "llvm/CodeGen/AsmPrinter.h"
#include "llvm/CodeGen/DIE.h"
#include "llvm/MC/MCStreamer.h"
#include "llvm/MC/MCSymbol.h"
#include "llvm/Support/EndianStream.h"
#include "llvm/Support/LEB128.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Target/TargetLoweringObjectFile.h"
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

using namespace llvm;

void AccelTableBase::computeBucketCount() {
  SmallVector<uint32_t, 0> Uniques;
  Uniques.reserve(Entries.size());
  for (const auto &E : Entries)
    Uniques.push_back(E.second.HashValue);
  llvm::sort(Uniques);
  UniqueHashCount = llvm::unique(Uniques) - Uniques.begin();
  BucketCount = dwarf::getDebugNamesBucketCount(UniqueHashCount);
}

void AccelTableBase::finalize() {
  // Create the individual hash data outputs.
  SmallVector<std::pair<uint64_t, AccelTableData *>, 0> SortedValues;
  for (auto &E : Entries) {
    std::vector<AccelTableData *> &Values = E.second.Values;
    if (Values.size() < 2)
      continue;
    // Sort the values by order(), which is computed once per value.
    SortedValues.clear();
    for (AccelTableData *Value : Values)
      SortedValues.emplace_back(Value->order(), Value);
    llvm::stable_sort(SortedValues, llvm::less_first());
    llvm::copy(make_second_range(SortedValues), Values.begin());
    // Unique the entries.
    Values.erase(llvm::unique(Values), Values.end());
  }

  // Figure out how many buckets we need, then compute the bucket contents and
  // the final ordering. The hashes and offsets can be emitted by walking these
  // data structures.
  computeBucketCount();

  // Compute bucket contents and final ordering.
  Buckets.resize(BucketCount);
  for (auto &E : Entries)
    Buckets[E.second.HashValue % BucketCount].push_back(&E.second);

  // Sort the contents of the buckets by hash value so that hash collisions end
  // up together. Entries is keyed by name, so breaking ties by name yields a
  // total order that does not depend on the order names were added in.
  for (HashList &Bucket : Buckets)
    llvm::sort(Bucket, [](const HashData *LHS, const HashData *RHS) {
      if (LHS->HashValue != RHS->HashValue)
        return LHS->HashValue < RHS->HashValue;
      return LHS->Name.getString() < RHS->Name.getString();
    });
}

namespace {
/// The accelerator table writers below are templates over their output, which
/// is one of two classes providing the same functions. AsmPrinterOutput emits
/// through an AsmPrinter: string and unit offsets are relocated where the
/// target needs it.
class AsmPrinterOutput {
public:
  using Label = MCSymbol *;

  AsmPrinterOutput(AsmPrinter *Asm) : Asm(Asm) {}

  dwarf::FormParams getFormParams() const { return Asm->getDwarfFormParams(); }

  void addComment(const Twine &Comment) {
    Asm->OutStreamer->AddComment(Comment);
  }
  void emitInt8(uint8_t Value) { Asm->emitInt8(Value); }
  void emitInt16(uint16_t Value) { Asm->emitInt16(Value); }
  void emitInt32(uint32_t Value) { Asm->emitInt32(Value); }
  void emitIntValue(uint64_t Value, unsigned Size) {
    Asm->OutStreamer->emitIntValue(Value, Size);
  }
  void emitULEB128(uint64_t Value, const char *Desc = nullptr) {
    Asm->emitULEB128(Value, Desc);
  }
  void emitBytes(StringRef Data) { Asm->OutStreamer->emitBytes(Data); }
  void emitDwarfStringOffset(DwarfStringPoolEntryRef String) {
    Asm->emitDwarfStringOffset(String);
  }
  void emitDwarfSymbolReference(const MCSymbol *Sym) {
    Asm->emitDwarfSymbolReference(Sym);
  }
  void emitDwarfLengthOrOffset(uint64_t Value) {
    Asm->emitDwarfLengthOrOffset(Value);
  }
  Label emitDwarfUnitLength(const Twine &Prefix, const Twine &Comment) {
    return Asm->emitDwarfUnitLength(Prefix, Comment);
  }
  void emitValueToAlignment(Align Alignment) {
    Asm->OutStreamer->emitValueToAlignment(Alignment, 0);
  }

  Label createLabel(const Twine &Name) { return Asm->createTempSymbol(Name); }
  void emitLabel(Label L) { Asm->OutStreamer->emitLabel(L); }
  void emitLabelDifference(Label Hi, Label Lo, unsigned Size) {
    Asm->emitLabelDifference(Hi, Lo, Size);
  }

private:
  AsmPrinter *const Asm;
};

/// BufferOutput writes the tables into a buffer, when the offsets of all the
/// strings and units are known, without going through the MC layer. It writes
/// 32-bit DWARF, and patches the two forward label differences of .debug_names
/// (the unit length and the abbreviation table size) in finish().
class BufferOutput {
public:
  /// A label is an index in LabelOffsets.
  using Label = unsigned;

  BufferOutput(SmallVectorImpl<char> &Buffer, llvm::endianness Endianness)
      : Buffer(Buffer), Start(Buffer.size()), Endianness(Endianness) {}

  void finish() {
    for (auto [Offset, Hi, Lo] : Fixups)
      support::endian::write32(Buffer.data() + Offset,
                               LabelOffsets[Hi] - LabelOffsets[Lo], Endianness);
  }

  dwarf::FormParams getFormParams() const { return {5, 4, dwarf::DWARF32}; }

  void addComment(const Twine &) {}
  void emitInt8(uint8_t Value) { Buffer.push_back(Value); }
  void emitInt16(uint16_t Value) { write(Value); }
  void emitInt32(uint32_t Value) { write(Value); }
  void emitIntValue(uint64_t Value, unsigned Size) {
    assert(isUIntN(8 * Size, Value) && "Value does not fit");
    switch (Size) {
    case 1:
      return emitInt8(Value);
    case 2:
      return emitInt16(Value);
    case 4:
      return emitInt32(Value);
    }
    assert(Size == 8 && "Unsupported integer size");
    write(Value);
  }
  void emitULEB128(uint64_t Value, const char * = nullptr) {
    appendLEB128<LEB128Sign::Unsigned>(Buffer, Value);
  }
  void emitBytes(StringRef Data) { Buffer.append(Data.begin(), Data.end()); }
  void emitDwarfStringOffset(DwarfStringPoolEntryRef String) {
    emitIntValue(String.getOffset(), sizeof(uint32_t));
  }
  void emitDwarfSymbolReference(const MCSymbol *) {
    llvm_unreachable("Symbols cannot be written into a buffer");
  }
  void emitDwarfLengthOrOffset(uint64_t Value) {
    emitIntValue(Value, sizeof(uint32_t));
  }
  Label emitDwarfUnitLength(const Twine &, const Twine &) {
    Label End = createLabel(""), Begin = createLabel("");
    emitLabelDifference(End, Begin, sizeof(uint32_t));
    emitLabel(Begin);
    return End;
  }
  void emitValueToAlignment(Align Alignment) {
    Buffer.resize(Start + alignTo(Buffer.size() - Start, Alignment));
  }

  Label createLabel(const Twine &) {
    LabelOffsets.push_back(0);
    return LabelOffsets.size() - 1;
  }
  void emitLabel(Label L) { LabelOffsets[L] = Buffer.size(); }
  void emitLabelDifference(Label Hi, Label Lo, unsigned Size) {
    assert(Size == sizeof(uint32_t) && "Unsupported label difference size");
    Fixups.push_back({Buffer.size(), Hi, Lo});
    emitInt32(0);
  }

private:
  template <typename T> void write(T Value) {
    support::endian::write(Buffer, Value, Endianness);
  }

  SmallVectorImpl<char> &Buffer;
  const size_t Start;
  const llvm::endianness Endianness;
  SmallVector<uint64_t, 4> LabelOffsets;
  /// The label differences to write: their offset in Buffer and their labels.
  SmallVector<std::tuple<size_t, Label, Label>, 2> Fixups;
};

/// Base class for writing out Accelerator tables. It holds the common
/// functionality for the two Accelerator table types.
class AccelTableWriter {
protected:
  const AccelTableBase &Contents; ///< Data to emit.

  /// Controls whether to emit duplicate hash and offset table entries for names
  /// with identical hashes. Apple tables don't emit duplicate entries, DWARF v5
  /// tables do.
  const bool SkipIdenticalHashes;

  template <typename OutT> void emitHashes(OutT &Out) const;

public:
  AccelTableWriter(const AccelTableBase &Contents, bool SkipIdenticalHashes)
      : Contents(Contents), SkipIdenticalHashes(SkipIdenticalHashes) {}
};

template <typename OutT> class AppleAccelTableWriter : public AccelTableWriter {
  using Atom = AppleAccelTableData::Atom;

  /// The fixed header of an Apple Accelerator Table.
  struct Header {
    uint32_t Magic = MagicHash;
    uint16_t Version = 1;
    uint16_t HashFunction = dwarf::DW_hash_function_djb;
    uint32_t BucketCount;
    uint32_t HashCount;
    uint32_t HeaderDataLength;

    /// 'HASH' magic value to detect endianness.
    static const uint32_t MagicHash = 0x48415348;

    Header(uint32_t BucketCount, uint32_t UniqueHashCount, uint32_t DataLength)
        : BucketCount(BucketCount), HashCount(UniqueHashCount),
          HeaderDataLength(DataLength) {}

    void emit(OutT &Out) const;
#ifndef NDEBUG
    void print(raw_ostream &OS) const;
    void dump() const { print(dbgs()); }
#endif
  };

  /// The HeaderData describes the structure of an Apple accelerator table
  /// through a list of Atoms.
  struct HeaderData {
    /// In the case of data that is referenced via DW_FORM_ref_* the offset
    /// base is used to describe the offset for all forms in the list of atoms.
    uint32_t DieOffsetBase;

    const SmallVector<Atom, 4> Atoms;

    HeaderData(ArrayRef<Atom> AtomList, uint32_t Offset = 0)
        : DieOffsetBase(Offset), Atoms(AtomList) {}

    void emit(OutT &Out) const;
#ifndef NDEBUG
    void print(raw_ostream &OS) const;
    void dump() const { print(dbgs()); }
#endif
  };

  OutT &Out; ///< Destination.
  Header Header;
  HeaderData HeaderData;
  /// The size of the value of each atom.
  SmallVector<unsigned, 4> AtomSizes;

  void emitBuckets() const;
  void emitOffsets() const;
  void emitData() const;

public:
  AppleAccelTableWriter(OutT &Out, const AccelTableBase &Contents,
                        ArrayRef<Atom> Atoms)
      : AccelTableWriter(Contents, true), Out(Out),
        Header(Contents.getBucketCount(), Contents.getUniqueHashCount(),
               8 + (Atoms.size() * 4)),
        HeaderData(Atoms) {
    for (const Atom &A : Atoms) {
      std::optional<uint8_t> Size = dwarf::getFixedFormByteSize(
          static_cast<dwarf::Form>(A.Form), Out.getFormParams());
      assert(Size && "Atom values must have a fixed size");
      AtomSizes.push_back(*Size);
    }
  }

  void emit() const;

#ifndef NDEBUG
  void print(raw_ostream &OS) const;
  void dump() const { print(dbgs()); }
#endif
};

/// Class responsible for emitting a DWARF v5 Accelerator Table. The only
/// public function is emit(), which performs the actual emission.
///
/// A callback abstracts the logic to provide a CU index for a given entry.
template <typename OutT>
class Dwarf5AccelTableWriter : public AccelTableWriter {
  using Label = typename OutT::Label;

  struct Header {
    uint16_t Version = 5;
    uint16_t Padding = 0;
    uint32_t CompUnitCount;
    uint32_t LocalTypeUnitCount = 0;
    uint32_t ForeignTypeUnitCount = 0;
    uint32_t BucketCount = 0;
    uint32_t NameCount = 0;
    uint32_t AugmentationStringSize = sizeof(AugmentationString);
    char AugmentationString[8] = {'L', 'L', 'V', 'M', '0', '7', '0', '0'};

    Header(uint32_t CompUnitCount, uint32_t LocalTypeUnitCount,
           uint32_t ForeignTypeUnitCount, uint32_t BucketCount,
           uint32_t NameCount)
        : CompUnitCount(CompUnitCount), LocalTypeUnitCount(LocalTypeUnitCount),
          ForeignTypeUnitCount(ForeignTypeUnitCount), BucketCount(BucketCount),
          NameCount(NameCount) {}

    void emit(Dwarf5AccelTableWriter &Ctx);
  };

  OutT &Out; ///< Destination.
  Header Header;
  /// The number of each abbreviation, by getAbbrevKey().
  DenseMap<uint64_t, uint32_t> AbbrevNumbers;
  /// Vector containing DebugNames abbreviations for iteration in order.
  SmallVector<DebugNamesAbbrev *, 5> AbbreviationsVector;
  /// The size of the entries using each abbreviation of AbbreviationsVector.
  SmallVector<uint32_t, 5> AbbrevEntrySizes;
  /// The bump allocator to use when creating DIEAbbrev objects in the uniqued
  /// storage container.
  BumpPtrAllocator Alloc;
  ArrayRef<std::variant<MCSymbol *, uint64_t>> CompUnits;
  ArrayRef<std::variant<MCSymbol *, uint64_t>> TypeUnits;
  llvm::function_ref<std::optional<DWARF5AccelTable::UnitIndexAndEncoding>(
      const DWARF5AccelTableData &)>
      getIndexForEntry;
  Label ContributionEnd = {};
  Label AbbrevStart = Out.createLabel("names_abbrev_start");
  Label AbbrevEnd = Out.createLabel("names_abbrev_end");
  Label EntryPool = Out.createLabel("names_entries");
  // Indicates if this module is built with Split Dwarf enabled.
  bool IsSplitDwarf = false;
  /// The DIEs indexed by this table, and the offset in the entry pool of the
  /// first entry of each of them, once it is known.
  DenseMap<OffsetAndUnitID, uint64_t> EntryOffsets;
  /// The offset in the entry pool of the list of entries of each name, in
  /// bucket order.
  SmallVector<uint64_t, 0> EntryListOffsets;
  static constexpr uint64_t NoOffset = std::numeric_limits<uint64_t>::max();

  /// Number the abbreviations of the entries, and compute the entry pool
  /// offsets of the list of entries of each name and of the first entry of
  /// each DIE.
  void populateAbbrevsMap();
  uint32_t getAbbrevEntrySize(const DebugNamesAbbrev &Abbrev) const;

  void emitCUList() const;
  void emitTUList() const;
  void emitBuckets() const;
  void emitStringOffsets() const;
  void emitOffsets() const;
  void emitAbbrevs() const;
  void emitEntry(const DWARF5AccelTableData &Entry);
  void emitData();

public:
  Dwarf5AccelTableWriter(
      OutT &Out, const AccelTableBase &Contents,
      ArrayRef<std::variant<MCSymbol *, uint64_t>> CompUnits,
      ArrayRef<std::variant<MCSymbol *, uint64_t>> TypeUnits,
      llvm::function_ref<std::optional<DWARF5AccelTable::UnitIndexAndEncoding>(
          const DWARF5AccelTableData &)>
          getIndexForEntry,
      bool IsSplitDwarf);
  ~Dwarf5AccelTableWriter() {
    for (DebugNamesAbbrev *Abbrev : AbbreviationsVector)
      Abbrev->~DebugNamesAbbrev();
  }
  void emit();
};
} // namespace

/// \returns the size of the values of \p Form, which must have a fixed size.
static unsigned getFixedFormSize(dwarf::Form Form,
                                 dwarf::FormParams FormParams) {
  std::optional<uint8_t> Size = dwarf::getFixedFormByteSize(Form, FormParams);
  assert(Size && "Form must have a fixed size");
  return *Size;
}

template <typename OutT> void AccelTableWriter::emitHashes(OutT &Out) const {
  uint64_t PrevHash = std::numeric_limits<uint64_t>::max();
  unsigned BucketIdx = 0;
  for (const auto &Bucket : Contents.getBuckets()) {
    for (const auto &Hash : Bucket) {
      uint32_t HashValue = Hash->HashValue;
      if (SkipIdenticalHashes && PrevHash == HashValue)
        continue;
      Out.addComment("Hash in Bucket " + Twine(BucketIdx));
      Out.emitInt32(HashValue);
      PrevHash = HashValue;
    }
    BucketIdx++;
  }
}

template <typename OutT>
void AppleAccelTableWriter<OutT>::Header::emit(OutT &Out) const {
  Out.addComment("Header Magic");
  Out.emitInt32(Magic);
  Out.addComment("Header Version");
  Out.emitInt16(Version);
  Out.addComment("Header Hash Function");
  Out.emitInt16(HashFunction);
  Out.addComment("Header Bucket Count");
  Out.emitInt32(BucketCount);
  Out.addComment("Header Hash Count");
  Out.emitInt32(HashCount);
  Out.addComment("Header Data Length");
  Out.emitInt32(HeaderDataLength);
}

template <typename OutT>
void AppleAccelTableWriter<OutT>::HeaderData::emit(OutT &Out) const {
  Out.addComment("HeaderData Die Offset Base");
  Out.emitInt32(DieOffsetBase);
  Out.addComment("HeaderData Atom Count");
  Out.emitInt32(Atoms.size());

  for (const Atom &A : Atoms) {
    Out.addComment(dwarf::AtomTypeString(A.Type));
    Out.emitInt16(A.Type);
    Out.addComment(dwarf::FormEncodingString(A.Form));
    Out.emitInt16(A.Form);
  }
}

template <typename OutT> void AppleAccelTableWriter<OutT>::emitBuckets() const {
  const auto &Buckets = Contents.getBuckets();
  unsigned index = 0;
  for (size_t i = 0, e = Buckets.size(); i < e; ++i) {
    Out.addComment("Bucket " + Twine(i));
    if (!Buckets[i].empty())
      Out.emitInt32(index);
    else
      Out.emitInt32(std::numeric_limits<uint32_t>::max());
    // Buckets point in the list of hashes, not to the data. Do not increment
    // the index multiple times in case of hash collisions.
    uint64_t PrevHash = std::numeric_limits<uint64_t>::max();
    for (auto *HD : Buckets[i]) {
      uint32_t HashValue = HD->HashValue;
      if (PrevHash != HashValue)
        ++index;
      PrevHash = HashValue;
    }
  }
}

template <typename OutT> void AppleAccelTableWriter<OutT>::emitOffsets() const {
  // The offsets are relative to the start of the table and point to the data
  // of each unique hash, which follows the offsets. Compute them from the
  // sizes of the data written by emitData().
  const auto &Buckets = Contents.getBuckets();
  const unsigned OffsetSize = Out.getFormParams().getDwarfOffsetByteSize();
  unsigned ValueSize = 0;
  for (unsigned Size : AtomSizes)
    ValueSize += Size;
  uint64_t Offset = 5 * sizeof(uint32_t) + Header.HeaderDataLength +
                    Header.BucketCount * sizeof(uint32_t) +
                    Header.HashCount * (sizeof(uint32_t) + OffsetSize);
  for (size_t i = 0, e = Buckets.size(); i < e; ++i) {
    uint64_t PrevHash = std::numeric_limits<uint64_t>::max();
    for (auto *Hash : Buckets[i]) {
      if (PrevHash != Hash->HashValue) {
        // Account for the terminator of the previous hash in this bucket.
        if (PrevHash != std::numeric_limits<uint64_t>::max())
          Offset += sizeof(uint32_t);
        Out.addComment("Offset in Bucket " + Twine(i));
        Out.emitDwarfLengthOrOffset(Offset);
      }
      // String offset, number of DIEs and the DIEs.
      Offset += OffsetSize + sizeof(uint32_t) + Hash->Values.size() * ValueSize;
      PrevHash = Hash->HashValue;
    }
    // Account for the terminator of the last hash in the bucket.
    if (!Buckets[i].empty())
      Offset += sizeof(uint32_t);
  }
}

template <typename OutT> void AppleAccelTableWriter<OutT>::emitData() const {
  const auto &Buckets = Contents.getBuckets();
  SmallVector<uint64_t, 4> AtomValues(AtomSizes.size());
  for (const AccelTableBase::HashList &Bucket : Buckets) {
    uint64_t PrevHash = std::numeric_limits<uint64_t>::max();
    for (const auto &Hash : Bucket) {
      // Terminate the previous entry if there is no hash collision with the
      // current one.
      if (PrevHash != std::numeric_limits<uint64_t>::max() &&
          PrevHash != Hash->HashValue)
        Out.emitInt32(0);
      Out.addComment(Hash->Name.getString());
      Out.emitDwarfStringOffset(Hash->Name);
      Out.addComment("Num DIEs");
      Out.emitInt32(Hash->Values.size());
      for (const auto *V : Hash->getValues<const AppleAccelTableData *>()) {
        V->getAtomValues(AtomValues);
        for (auto [Value, Size] : zip_equal(AtomValues, AtomSizes))
          Out.emitIntValue(Value, Size);
      }
      PrevHash = Hash->HashValue;
    }
    // Emit the final end marker for the bucket.
    if (!Bucket.empty())
      Out.emitInt32(0);
  }
}

template <typename OutT> void AppleAccelTableWriter<OutT>::emit() const {
  Header.emit(Out);
  HeaderData.emit(Out);
  emitBuckets();
  emitHashes(Out);
  emitOffsets();
  emitData();
}

DWARF5AccelTableData::DWARF5AccelTableData(const DIE &Die,
                                           const uint32_t UnitID,
                                           const bool IsTU)
    : OffsetVal(&Die), DieTag(Die.getTag()), AbbrevNumber(0), IsTU(IsTU),
      UnitID(UnitID) {}

template <typename OutT>
void Dwarf5AccelTableWriter<OutT>::Header::emit(Dwarf5AccelTableWriter &Ctx) {
  assert(CompUnitCount > 0 && "Index must have at least one CU.");

  OutT &Out = Ctx.Out;
  Ctx.ContributionEnd = Out.emitDwarfUnitLength("names", "Header: unit length");
  Out.addComment("Header: version");
  Out.emitInt16(Version);
  Out.addComment("Header: padding");
  Out.emitInt16(Padding);
  Out.addComment("Header: compilation unit count");
  Out.emitInt32(CompUnitCount);
  Out.addComment("Header: local type unit count");
  Out.emitInt32(LocalTypeUnitCount);
  Out.addComment("Header: foreign type unit count");
  Out.emitInt32(ForeignTypeUnitCount);
  Out.addComment("Header: bucket count");
  Out.emitInt32(BucketCount);
  Out.addComment("Header: name count");
  Out.emitInt32(NameCount);
  Out.addComment("Header: abbreviation table size");
  Out.emitLabelDifference(Ctx.AbbrevEnd, Ctx.AbbrevStart, sizeof(uint32_t));
  Out.addComment("Header: augmentation string size");
  assert(AugmentationStringSize % 4 == 0);
  Out.emitInt32(AugmentationStringSize);
  Out.addComment("Header: augmentation string");
  Out.emitBytes({AugmentationString, AugmentationStringSize});
}

std::optional<uint64_t>
DWARF5AccelTableData::getDefiningParentDieOffset(const DIE &Die) {
  if (auto *Parent = Die.getParent();
      Parent && !Parent->findAttribute(dwarf::Attribute::DW_AT_declaration))
    return Parent->getOffset();
  return {};
}

static std::optional<dwarf::Form>
getFormForIdxParent(const DenseMap<OffsetAndUnitID, uint64_t> &IndexedOffsets,
                    std::optional<OffsetAndUnitID> ParentOffset) {
  // No parent information
  if (!ParentOffset)
    return std::nullopt;
  // Parent is indexed by this table.
  if (IndexedOffsets.contains(*ParentOffset))
    return dwarf::Form::DW_FORM_ref4;
  // Parent is not indexed by this table.
  return dwarf::Form::DW_FORM_flag_present;
}

void DebugNamesAbbrev::Profile(FoldingSetNodeID &ID) const {
  ID.AddInteger(DieTag);
  for (const DebugNamesAbbrev::AttributeEncoding &Enc : AttrVect) {
    ID.AddInteger(Enc.Index);
    ID.AddInteger(Enc.Form);
  }
}

/// \returns a key identifying the abbreviation of the entries of tag \p Tag,
/// with the unit attribute \p UnitEncoding and the form \p ParentForm of
/// DW_IDX_parent, if any: the abbreviations differ only by these.
static uint64_t
getAbbrevKey(unsigned Tag,
             std::optional<DebugNamesAbbrev::AttributeEncoding> UnitEncoding,
             std::optional<dwarf::Form> ParentForm) {
  assert(Tag <= UINT16_MAX && "Tag does not fit in the key");
  uint64_t Key = uint64_t(Tag) << 48;
  if (UnitEncoding) {
    // Index and Form are 16-bit values, and the index of a unit is never 0.
    assert(UnitEncoding->Index != 0 && "Unexpected unit index attribute");
    Key |= uint64_t(UnitEncoding->Index) << 32;
    Key |= uint64_t(UnitEncoding->Form) << 16;
  }
  if (ParentForm)
    Key |= *ParentForm;
  return Key;
}

template <typename OutT>
void Dwarf5AccelTableWriter<OutT>::populateAbbrevsMap() {
  EntryListOffsets.reserve(Contents.getUniqueNameCount());
  uint64_t Offset = 0;
  for (const AccelTableBase::HashList &Bucket : Contents.getBuckets()) {
    for (auto *Hash : Bucket) {
      EntryListOffsets.push_back(Offset);
      for (auto *Value : Hash->getValues<DWARF5AccelTableData *>()) {
        std::optional<DWARF5AccelTable::UnitIndexAndEncoding> EntryRet =
            getIndexForEntry(*Value);
        std::optional<dwarf::Form> MaybeParentForm = getFormForIdxParent(
            EntryOffsets, Value->getParentDieOffsetAndUnitID());
        std::optional<DebugNamesAbbrev::AttributeEncoding> UnitEncoding;
        if (EntryRet)
          UnitEncoding = EntryRet->Encoding;
        auto [It, Inserted] = AbbrevNumbers.try_emplace(
            getAbbrevKey(Value->getDieTag(), UnitEncoding, MaybeParentForm));
        if (Inserted) {
          DebugNamesAbbrev *NewAbbrev =
              new (Alloc) DebugNamesAbbrev(Value->getDieTag());
          if (UnitEncoding)
            NewAbbrev->addAttribute(*UnitEncoding);
          NewAbbrev->addAttribute(
              {dwarf::DW_IDX_die_offset, dwarf::DW_FORM_ref4});
          if (MaybeParentForm)
            NewAbbrev->addAttribute({dwarf::DW_IDX_parent, *MaybeParentForm});
          AbbreviationsVector.push_back(NewAbbrev);
          NewAbbrev->setNumber(AbbreviationsVector.size());
          AbbrevEntrySizes.push_back(getAbbrevEntrySize(*NewAbbrev));
          It->second = NewAbbrev->getNumber();
        }
        Value->setAbbrevNumber(It->second);

        // Entries are emitted in this order: remember the offset of the first
        // entry of each DIE, for DW_IDX_parent references.
        uint64_t &EntryOffset =
            EntryOffsets.find(Value->getDieOffsetAndUnitID())->second;
        if (EntryOffset == NoOffset)
          EntryOffset = Offset;
        Offset += AbbrevEntrySizes[It->second - 1];
      }
      Offset += 1; // End of list
    }
  }
}

template <typename OutT> void Dwarf5AccelTableWriter<OutT>::emitCUList() const {
  for (const auto &CU : enumerate(CompUnits)) {
    Out.addComment("Compilation unit " + Twine(CU.index()));
    if (std::holds_alternative<MCSymbol *>(CU.value()))
      Out.emitDwarfSymbolReference(std::get<MCSymbol *>(CU.value()));
    else
      Out.emitDwarfLengthOrOffset(std::get<uint64_t>(CU.value()));
  }
}

template <typename OutT> void Dwarf5AccelTableWriter<OutT>::emitTUList() const {
  for (const auto &TU : enumerate(TypeUnits)) {
    Out.addComment("Type unit " + Twine(TU.index()));
    if (std::holds_alternative<MCSymbol *>(TU.value()))
      Out.emitDwarfSymbolReference(std::get<MCSymbol *>(TU.value()));
    else if (IsSplitDwarf)
      Out.emitIntValue(std::get<uint64_t>(TU.value()), sizeof(uint64_t));
    else
      Out.emitDwarfLengthOrOffset(std::get<uint64_t>(TU.value()));
  }
}

template <typename OutT>
void Dwarf5AccelTableWriter<OutT>::emitBuckets() const {
  uint32_t Index = 1;
  for (const auto &Bucket : enumerate(Contents.getBuckets())) {
    Out.addComment("Bucket " + Twine(Bucket.index()));
    Out.emitInt32(Bucket.value().empty() ? 0 : Index);
    Index += Bucket.value().size();
  }
}

template <typename OutT>
void Dwarf5AccelTableWriter<OutT>::emitStringOffsets() const {
  for (const auto &Bucket : enumerate(Contents.getBuckets())) {
    for (auto *Hash : Bucket.value()) {
      DwarfStringPoolEntryRef String = Hash->Name;
      Out.addComment("String in Bucket " + Twine(Bucket.index()) + ": " +
                     String.getString());
      Out.emitDwarfStringOffset(String);
    }
  }
}

template <typename OutT>
void Dwarf5AccelTableWriter<OutT>::emitOffsets() const {
  // The offsets are relative to the start of the entry pool.
  const uint64_t *Offset = EntryListOffsets.begin();
  for (const auto &Bucket : enumerate(Contents.getBuckets())) {
    for (size_t I = 0, E = Bucket.value().size(); I != E; ++I) {
      Out.addComment("Offset in Bucket " + Twine(Bucket.index()));
      Out.emitDwarfLengthOrOffset(*Offset++);
    }
  }
  assert(Offset == EntryListOffsets.end());
}

template <typename OutT>
void Dwarf5AccelTableWriter<OutT>::emitAbbrevs() const {
  Out.emitLabel(AbbrevStart);
  for (const DebugNamesAbbrev *Abbrev : AbbreviationsVector) {
    Out.addComment("Abbrev code");
    Out.emitULEB128(Abbrev->getNumber());
    Out.addComment(dwarf::TagString(Abbrev->getDieTag()));
    Out.emitULEB128(Abbrev->getDieTag());
    for (const DebugNamesAbbrev::AttributeEncoding &AttrEnc :
         Abbrev->getAttributes()) {
      Out.emitULEB128(AttrEnc.Index, dwarf::IndexString(AttrEnc.Index).data());
      Out.emitULEB128(AttrEnc.Form,
                      dwarf::FormEncodingString(AttrEnc.Form).data());
    }
    Out.emitULEB128(0, "End of abbrev");
    Out.emitULEB128(0, "End of abbrev");
  }
  Out.emitULEB128(0, "End of abbrev list");
  Out.emitLabel(AbbrevEnd);
}

template <typename OutT>
void Dwarf5AccelTableWriter<OutT>::emitEntry(
    const DWARF5AccelTableData &Entry) {
  unsigned AbbrevIndex = Entry.getAbbrevNumber() - 1;
  assert(AbbrevIndex < AbbreviationsVector.size() &&
         "Entry abbrev index is outside of abbreviations vector range.");
  DebugNamesAbbrev *Abbrev = AbbreviationsVector[AbbrevIndex];
  std::optional<DWARF5AccelTable::UnitIndexAndEncoding> EntryRet =
      getIndexForEntry(Entry);
  std::optional<OffsetAndUnitID> MaybeParentOffset =
      Entry.getParentDieOffsetAndUnitID();

  Out.emitULEB128(Entry.getAbbrevNumber(), "Abbreviation code");

  for (const DebugNamesAbbrev::AttributeEncoding &AttrEnc :
       Abbrev->getAttributes()) {
    Out.addComment(dwarf::IndexString(AttrEnc.Index));
    switch (AttrEnc.Index) {
    case dwarf::DW_IDX_compile_unit:
    case dwarf::DW_IDX_type_unit:
      Out.emitIntValue(EntryRet->Index,
                       getFixedFormSize(AttrEnc.Form, Out.getFormParams()));
      break;
    case dwarf::DW_IDX_die_offset:
      assert(AttrEnc.Form == dwarf::DW_FORM_ref4);
      Out.emitInt32(Entry.getDieOffset());
      break;
    case dwarf::DW_IDX_parent: {
      if (AttrEnc.Form == dwarf::Form::DW_FORM_flag_present)
        break;
      auto It = EntryOffsets.find(*MaybeParentOffset);
      assert(It != EntryOffsets.end() && It->second != NoOffset);
      Out.emitInt32(It->second);
      break;
    }
    default:
      llvm_unreachable("Unexpected index attribute!");
    }
  }
}

template <typename OutT>
uint32_t Dwarf5AccelTableWriter<OutT>::getAbbrevEntrySize(
    const DebugNamesAbbrev &Abbrev) const {
  uint32_t Size = getULEB128Size(Abbrev.getNumber());
  for (const auto &AttrEnc : Abbrev.getAttributes()) {
    switch (AttrEnc.Index) {
    case dwarf::DW_IDX_compile_unit:
    case dwarf::DW_IDX_type_unit:
      Size += getFixedFormSize(AttrEnc.Form, Out.getFormParams());
      break;
    case dwarf::DW_IDX_die_offset:
      Size += 4;
      break;
    case dwarf::DW_IDX_parent:
      if (AttrEnc.Form != dwarf::Form::DW_FORM_flag_present)
        Size += 4;
      break;
    default:
      llvm_unreachable("Unexpected index attribute!");
    }
  }
  return Size;
}

template <typename OutT> void Dwarf5AccelTableWriter<OutT>::emitData() {
  Out.emitLabel(EntryPool);
  for (const AccelTableBase::HashList &Bucket : Contents.getBuckets()) {
    for (auto *Hash : Bucket) {
      for (const auto *Value : Hash->getValues<DWARF5AccelTableData *>())
        emitEntry(*Value);
      Out.addComment("End of list: " + Hash->Name.getString());
      Out.emitInt8(0);
    }
  }
}

template <typename OutT>
Dwarf5AccelTableWriter<OutT>::Dwarf5AccelTableWriter(
    OutT &Out, const AccelTableBase &Contents,
    ArrayRef<std::variant<MCSymbol *, uint64_t>> CompUnits,
    ArrayRef<std::variant<MCSymbol *, uint64_t>> TypeUnits,
    llvm::function_ref<std::optional<DWARF5AccelTable::UnitIndexAndEncoding>(
        const DWARF5AccelTableData &)>
        getIndexForEntry,
    bool IsSplitDwarf)
    : AccelTableWriter(Contents, false), Out(Out),
      Header(CompUnits.size(), IsSplitDwarf ? 0 : TypeUnits.size(),
             IsSplitDwarf ? TypeUnits.size() : 0, Contents.getBucketCount(),
             Contents.getUniqueNameCount()),
      CompUnits(CompUnits), TypeUnits(TypeUnits),
      getIndexForEntry(std::move(getIndexForEntry)),
      IsSplitDwarf(IsSplitDwarf) {

  size_t NumEntries = 0;
  for (auto &Bucket : Contents.getBuckets())
    for (auto *Hash : Bucket)
      NumEntries += Hash->Values.size();
  EntryOffsets.reserve(NumEntries);
  for (auto &Bucket : Contents.getBuckets())
    for (auto *Hash : Bucket)
      for (auto *Value : Hash->getValues<DWARF5AccelTableData *>())
        EntryOffsets.try_emplace(Value->getDieOffsetAndUnitID(), NoOffset);

  populateAbbrevsMap();
}

template <typename OutT> void Dwarf5AccelTableWriter<OutT>::emit() {
  Header.emit(*this);
  emitCUList();
  emitTUList();
  emitBuckets();
  emitHashes(Out);
  emitStringOffsets();
  emitOffsets();
  emitAbbrevs();
  emitData();
  Out.emitValueToAlignment(Align(4));
  Out.emitLabel(ContributionEnd);
}

void llvm::emitAppleAccelTableImpl(AsmPrinter *Asm, AccelTableBase &Contents,
                                   StringRef Prefix, const MCSymbol *SecBegin,
                                   ArrayRef<AppleAccelTableData::Atom> Atoms) {
  Contents.finalize();
  // The offsets of the hash data are computed relative to the start of the
  // table, which SecBegin labels.
  AsmPrinterOutput Out(Asm);
  AppleAccelTableWriter<AsmPrinterOutput>(Out, Contents, Atoms).emit();
}

void llvm::emitAppleAccelTableImpl(SmallVectorImpl<char> &Buffer,
                                   llvm::endianness Endianness,
                                   AccelTableBase &Contents,
                                   ArrayRef<AppleAccelTableData::Atom> Atoms) {
  Contents.finalize();
  BufferOutput Out(Buffer, Endianness);
  AppleAccelTableWriter<BufferOutput>(Out, Contents, Atoms).emit();
}

void llvm::emitDWARF5AccelTable(
    AsmPrinter *Asm, DWARF5AccelTable &Contents, const DwarfDebug &DD,
    ArrayRef<std::unique_ptr<DwarfCompileUnit>> CUs) {
  TUVectorTy TUSymbols = Contents.getTypeUnitsSymbols();
  std::vector<std::variant<MCSymbol *, uint64_t>> CompUnits;
  std::vector<std::variant<MCSymbol *, uint64_t>> TypeUnits;
  SmallVector<unsigned, 1> CUIndex(CUs.size());
  DenseMap<unsigned, unsigned> TUIndex(TUSymbols.size());
  int CUCount = 0;
  int TUCount = 0;
  for (const auto &CU : enumerate(CUs)) {
    switch (CU.value()->getCUNode()->getNameTableKind()) {
    case DICompileUnit::DebugNameTableKind::Default:
    case DICompileUnit::DebugNameTableKind::Apple:
      break;
    default:
      continue;
    }
    CUIndex[CU.index()] = CUCount++;
    assert(CU.index() == CU.value()->getUniqueID());
    const DwarfCompileUnit *MainCU =
        DD.useSplitDwarf() ? CU.value()->getSkeleton() : CU.value().get();
    CompUnits.push_back(MainCU->getLabelBegin());
  }

  for (const auto &TU : TUSymbols) {
    TUIndex[TU.UniqueID] = TUCount++;
    if (DD.useSplitDwarf())
      TypeUnits.push_back(std::get<uint64_t>(TU.LabelOrSignature));
    else
      TypeUnits.push_back(std::get<MCSymbol *>(TU.LabelOrSignature));
  }

  if (CompUnits.empty())
    return;

  Asm->OutStreamer->switchSection(
      Asm->getObjFileLowering().getDwarfDebugNamesSection());

  Contents.finalize();
  dwarf::Form CUIndexForm =
      DIEInteger::BestForm(/*IsSigned*/ false, CompUnits.size() - 1);
  dwarf::Form TUIndexForm =
      DIEInteger::BestForm(/*IsSigned*/ false, TypeUnits.size() - 1);
  AsmPrinterOutput Out(Asm);
  Dwarf5AccelTableWriter<AsmPrinterOutput>(
      Out, Contents, CompUnits, TypeUnits,
      [&](const DWARF5AccelTableData &Entry)
          -> std::optional<DWARF5AccelTable::UnitIndexAndEncoding> {
        if (Entry.isTU())
          return {{TUIndex[Entry.getUnitID()],
                   {dwarf::DW_IDX_type_unit, TUIndexForm}}};
        if (CUIndex.size() > 1)
          return {{CUIndex[Entry.getUnitID()],
                   {dwarf::DW_IDX_compile_unit, CUIndexForm}}};
        return std::nullopt;
      },
      DD.useSplitDwarf())
      .emit();
}

void DWARF5AccelTable::addTypeUnitSymbol(DwarfTypeUnit &U) {
  TUSymbolsOrHashes.push_back({U.getLabelBegin(), U.getUniqueID()});
}

void DWARF5AccelTable::addTypeUnitSignature(DwarfTypeUnit &U) {
  TUSymbolsOrHashes.push_back({U.getTypeSignature(), U.getUniqueID()});
}

void llvm::emitDWARF5AccelTable(
    AsmPrinter *Asm, DWARF5AccelTable &Contents,
    ArrayRef<std::variant<MCSymbol *, uint64_t>> CUs,
    llvm::function_ref<std::optional<DWARF5AccelTable::UnitIndexAndEncoding>(
        const DWARF5AccelTableData &)>
        getIndexForEntry) {
  std::vector<std::variant<MCSymbol *, uint64_t>> TypeUnits;
  Contents.finalize();
  AsmPrinterOutput Out(Asm);
  Dwarf5AccelTableWriter<AsmPrinterOutput>(Out, Contents, CUs, TypeUnits,
                                           getIndexForEntry, false)
      .emit();
}

void llvm::emitDWARF5AccelTable(
    SmallVectorImpl<char> &Buffer, llvm::endianness Endianness,
    DWARF5AccelTable &Contents, ArrayRef<uint64_t> CUs,
    llvm::function_ref<std::optional<DWARF5AccelTable::UnitIndexAndEncoding>(
        const DWARF5AccelTableData &)>
        getIndexForEntry) {
  std::vector<std::variant<MCSymbol *, uint64_t>> CompUnits(CUs.begin(),
                                                            CUs.end());
  Contents.finalize();
  BufferOutput Out(Buffer, Endianness);
  Dwarf5AccelTableWriter<BufferOutput>(Out, Contents, CompUnits,
                                       /*TypeUnits=*/{}, getIndexForEntry,
                                       false)
      .emit();
  Out.finish();
}

void AppleAccelTableOffsetData::getAtomValues(
    MutableArrayRef<uint64_t> Values) const {
  assert(Die.getDebugSectionOffset() <= UINT32_MAX &&
         "The section offset exceeds the limit.");
  Values[0] = Die.getDebugSectionOffset();
}

void AppleAccelTableTypeData::getAtomValues(
    MutableArrayRef<uint64_t> Values) const {
  assert(Die.getDebugSectionOffset() <= UINT32_MAX &&
         "The section offset exceeds the limit.");
  Values[0] = Die.getDebugSectionOffset();
  Values[1] = Die.getTag();
  Values[2] = 0;
}

void AppleAccelTableStaticOffsetData::getAtomValues(
    MutableArrayRef<uint64_t> Values) const {
  Values[0] = Offset;
}

void AppleAccelTableStaticTypeData::getAtomValues(
    MutableArrayRef<uint64_t> Values) const {
  Values[0] = Offset;
  Values[1] = Tag;
  Values[2] =
      ObjCClassIsImplementation ? dwarf::DW_FLAG_type_implementation : 0;
  Values[3] = QualifiedNameHash;
}

#ifndef NDEBUG
template <typename OutT>
void AppleAccelTableWriter<OutT>::Header::print(raw_ostream &OS) const {
  OS << "Magic: " << format("0x%x", Magic) << "\n"
     << "Version: " << Version << "\n"
     << "Hash Function: " << HashFunction << "\n"
     << "Bucket Count: " << BucketCount << "\n"
     << "Header Data Length: " << HeaderDataLength << "\n";
}

void AppleAccelTableData::Atom::print(raw_ostream &OS) const {
  OS << "Type: " << dwarf::AtomTypeString(Type) << "\n"
     << "Form: " << dwarf::FormEncodingString(Form) << "\n";
}

template <typename OutT>
void AppleAccelTableWriter<OutT>::HeaderData::print(raw_ostream &OS) const {
  OS << "DIE Offset Base: " << DieOffsetBase << "\n";
  for (auto Atom : Atoms)
    Atom.print(OS);
}

template <typename OutT>
void AppleAccelTableWriter<OutT>::print(raw_ostream &OS) const {
  Header.print(OS);
  HeaderData.print(OS);
  Contents.print(OS);
}

void AccelTableBase::HashData::print(raw_ostream &OS) const {
  OS << "Name: " << Name.getString() << "\n";
  OS << "  Hash Value: " << format("0x%x", HashValue) << "\n";
  for (auto *Value : Values)
    Value->print(OS);
}

void AccelTableBase::print(raw_ostream &OS) const {
  // Print Content.
  OS << "Entries: \n";
  for (const auto &[Name, Data] : Entries) {
    OS << "Name: " << Name << "\n";
    for (auto *V : Data.Values)
      V->print(OS);
  }

  OS << "Buckets and Hashes: \n";
  for (const auto &Bucket : Buckets)
    for (const auto &Hash : Bucket)
      Hash->print(OS);

  OS << "Data: \n";
  for (const auto &E : Entries)
    E.second.print(OS);
}

void DWARF5AccelTableData::print(raw_ostream &OS) const {
  OS << "  Offset: " << getDieOffset() << "\n";
  OS << "  Tag: " << dwarf::TagString(getDieTag()) << "\n";
}

void AppleAccelTableOffsetData::print(raw_ostream &OS) const {
  OS << "  Offset: " << Die.getOffset() << "\n";
}

void AppleAccelTableTypeData::print(raw_ostream &OS) const {
  OS << "  Offset: " << Die.getOffset() << "\n";
  OS << "  Tag: " << dwarf::TagString(Die.getTag()) << "\n";
}

void AppleAccelTableStaticOffsetData::print(raw_ostream &OS) const {
  OS << "  Static Offset: " << Offset << "\n";
}

void AppleAccelTableStaticTypeData::print(raw_ostream &OS) const {
  OS << "  Static Offset: " << Offset << "\n";
  OS << "  QualifiedNameHash: " << format("%x\n", QualifiedNameHash) << "\n";
  OS << "  Tag: " << dwarf::TagString(Tag) << "\n";
  OS << "  ObjCClassIsImplementation: "
     << (ObjCClassIsImplementation ? "true" : "false");
  OS << "\n";
}
#endif
