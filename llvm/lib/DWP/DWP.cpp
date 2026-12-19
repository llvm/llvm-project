//===-- llvm-dwp.cpp - Split DWARF merging tool for llvm ------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A utility for merging DWARF 5 Split DWARF .dwo files into .dwp (DWARF
// package files).
//
//===----------------------------------------------------------------------===//
#include "llvm/DWP/DWP.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/CachedHashString.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/Twine.h"
#include "llvm/BinaryFormat/ELF.h"
#include "llvm/DWP/DWPError.h"
#include "llvm/DWP/ELFWriter.h"
#include "llvm/DebugInfo/DWARF/DWARFDebugAbbrev.h"
#include "llvm/Object/Decompressor.h"
#include "llvm/Object/ELFObjectFile.h"
#include "llvm/Support/EndianStream.h"
#include "llvm/Support/LEB128.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/Parallel.h"
#include "llvm/Support/xxhash.h"
#include <limits>
#include <optional>

using namespace llvm;
using namespace llvm::object;

// Returns the size of debug_str_offsets section headers in bytes.
static uint64_t debugStrOffsetsHeaderSize(DataExtractor StrOffsetsData,
                                          uint16_t DwarfVersion) {
  if (DwarfVersion <= 4)
    return 0; // There is no header before dwarf 5.
  uint64_t Offset = 0;
  uint64_t Length = StrOffsetsData.getU32(&Offset);
  if (Length == llvm::dwarf::DW_LENGTH_DWARF64)
    return 16; // unit length: 12 bytes, version: 2 bytes, padding: 2 bytes.
  return 8;    // unit length: 4 bytes, version: 2 bytes, padding: 2 bytes.
}

static Expected<uint64_t> getCUAbbrev(StringRef Abbrev, uint64_t AbbrCode,
                                      bool IsLittleEndian) {
  uint64_t Offset = 0;
  DataExtractor AbbrevData(Abbrev, IsLittleEndian);
  while (AbbrevData.isValidOffset(Offset)) {
    uint64_t Code = AbbrevData.getULEB128(&Offset);
    if (Code == AbbrCode)
      return Offset;
    // A zero abbreviation code marks the end of the abbreviation table.
    if (Code == 0)
      break;
    // Tag
    AbbrevData.getULEB128(&Offset);
    // DW_CHILDREN
    AbbrevData.getU8(&Offset);
    // Attribute specifications, terminated by a (0, 0) pair.
    dwarf::Attribute Name;
    dwarf::Form Form;
    std::optional<int64_t> ImplicitConst;
    while (readAbbrevAttribute(AbbrevData, &Offset, Name, Form, ImplicitConst))
      ;
  }
  return make_error<DWPError>("abbrev code " + utostr(AbbrCode) +
                              " not found in abbrev section");
}

static Expected<const char *>
getIndexedString(dwarf::Form Form, DataExtractor InfoData, uint64_t &InfoOffset,
                 StringRef StrOffsets, StringRef Str, uint16_t Version) {
  if (Form == dwarf::DW_FORM_string)
    return InfoData.getCStr(&InfoOffset);
  uint64_t StrIndex;
  switch (Form) {
  case dwarf::DW_FORM_strx1:
    StrIndex = InfoData.getU8(&InfoOffset);
    break;
  case dwarf::DW_FORM_strx2:
    StrIndex = InfoData.getU16(&InfoOffset);
    break;
  case dwarf::DW_FORM_strx3:
    StrIndex = InfoData.getU24(&InfoOffset);
    break;
  case dwarf::DW_FORM_strx4:
    StrIndex = InfoData.getU32(&InfoOffset);
    break;
  case dwarf::DW_FORM_strx:
  case dwarf::DW_FORM_GNU_str_index:
    StrIndex = InfoData.getULEB128(&InfoOffset);
    break;
  default:
    return make_error<DWPError>(
        "string field must be encoded with one of the following: "
        "DW_FORM_string, DW_FORM_strx, DW_FORM_strx1, DW_FORM_strx2, "
        "DW_FORM_strx3, DW_FORM_strx4, or DW_FORM_GNU_str_index.");
  }
  DataExtractor StrOffsetsData(StrOffsets, InfoData.isLittleEndian());
  uint64_t StrOffsetsOffset = 4 * StrIndex;
  StrOffsetsOffset += debugStrOffsetsHeaderSize(StrOffsetsData, Version);

  uint64_t StrOffset = StrOffsetsData.getU32(&StrOffsetsOffset);
  DataExtractor StrData(Str, InfoData.isLittleEndian());
  return StrData.getCStr(&StrOffset);
}

static Expected<CompileUnitIdentifiers>
getCUIdentifiers(InfoSectionUnitHeader &Header, StringRef Abbrev,
                 StringRef Info, StringRef StrOffsets, StringRef Str,
                 bool IsLittleEndian) {
  DataExtractor InfoData(Info, IsLittleEndian);
  uint64_t Offset = Header.HeaderSize;
  if (Header.Version >= 5 && Header.UnitType != dwarf::DW_UT_split_compile)
    return make_error<DWPError>(
        std::string("unit type DW_UT_split_compile type not found in "
                    "debug_info header. Unexpected unit type 0x" +
                    utostr(Header.UnitType) + " found"));

  CompileUnitIdentifiers ID;

  uint32_t AbbrCode = InfoData.getULEB128(&Offset);
  DataExtractor AbbrevData(Abbrev, IsLittleEndian);
  Expected<uint64_t> AbbrevOffsetOrErr =
      getCUAbbrev(Abbrev, AbbrCode, IsLittleEndian);
  if (!AbbrevOffsetOrErr)
    return AbbrevOffsetOrErr.takeError();
  uint64_t AbbrevOffset = *AbbrevOffsetOrErr;
  auto Tag = static_cast<dwarf::Tag>(AbbrevData.getULEB128(&AbbrevOffset));
  if (Tag != dwarf::DW_TAG_compile_unit)
    return make_error<DWPError>("top level DIE is not a compile unit");
  // DW_CHILDREN
  AbbrevData.getU8(&AbbrevOffset);
  dwarf::Attribute Name;
  dwarf::Form Form;
  std::optional<int64_t> ImplicitConst;
  while (readAbbrevAttribute(AbbrevData, &AbbrevOffset, Name, Form,
                             ImplicitConst)) {
    switch (Name) {
    case dwarf::DW_AT_name: {
      Expected<const char *> EName = getIndexedString(
          Form, InfoData, Offset, StrOffsets, Str, Header.Version);
      if (!EName)
        return EName.takeError();
      ID.Name = *EName;
      break;
    }
    case dwarf::DW_AT_GNU_dwo_name:
    case dwarf::DW_AT_dwo_name: {
      Expected<const char *> EName = getIndexedString(
          Form, InfoData, Offset, StrOffsets, Str, Header.Version);
      if (!EName)
        return EName.takeError();
      ID.DWOName = *EName;
      break;
    }
    case dwarf::DW_AT_GNU_dwo_id:
      Header.Signature = ImplicitConst ? static_cast<uint64_t>(*ImplicitConst)
                                       : InfoData.getU64(&Offset);
      break;
    default:
      DWARFFormValue::skipValue(
          Form, InfoData, &Offset,
          dwarf::FormParams({Header.Version, Header.AddrSize, Header.Format}));
    }
  }
  if (!Header.Signature)
    return make_error<DWPError>("compile unit missing dwo_id");
  ID.Signature = *Header.Signature;
  return ID;
}

static bool isSupportedSectionKind(DWARFSectionKind Kind) {
  return Kind != DW_SECT_EXT_unknown;
}

// Convert an internal section identifier into the index to use with
// UnitIndexEntry::Contributions.
static unsigned getContributionIndex(DWARFSectionKind Kind,
                                     uint32_t IndexVersion) {
  assert(serializeSectionKind(Kind, IndexVersion) >= DW_SECT_INFO);
  return serializeSectionKind(Kind, IndexVersion) - DW_SECT_INFO;
}

// Convert a UnitIndexEntry::Contributions index to the corresponding on-disk
// value of the section identifier.
static unsigned getOnDiskSectionId(unsigned Index) {
  return Index + DW_SECT_INFO;
}

static StringRef getSubsection(StringRef Section,
                               const DWARFUnitIndex::Entry &Entry,
                               DWARFSectionKind Kind) {
  const auto *Off = Entry.getContribution(Kind);
  if (!Off)
    return StringRef();
  return Section.substr(Off->getOffset(), Off->getLength());
}

static Error sectionOverflowErrorOrWarning(uint32_t PrevOffset,
                                           uint32_t OverflowedOffset,
                                           StringRef SectionName,
                                           OnCuIndexOverflow OverflowOptValue,
                                           bool &AnySectionOverflow) {
  std::string Msg =
      (SectionName +
       Twine(" Section Contribution Offset overflow 4G. Previous Offset ") +
       Twine(PrevOffset) + Twine(", After overflow offset ") +
       Twine(OverflowedOffset) + Twine("."))
          .str();
  if (OverflowOptValue == OnCuIndexOverflow::Continue) {
    WithColor::defaultWarningHandler(make_error<DWPError>(Msg));
    return Error::success();
  } else if (OverflowOptValue == OnCuIndexOverflow::SoftStop) {
    AnySectionOverflow = true;
    WithColor::defaultWarningHandler(make_error<DWPError>(Msg));
    return Error::success();
  }
  return make_error<DWPError>(Msg);
}

static Error addAllTypesFromDWP(
    DWPWriter &Out, MapVector<uint64_t, UnitIndexEntry> &TypeIndexEntries,
    const DWARFUnitIndex &TUIndex, DWPSectionId OutputSection, StringRef Types,
    const UnitIndexEntry &TUEntry, uint32_t &TypesOffset,
    unsigned TypesContributionIndex, OnCuIndexOverflow OverflowOptValue,
    bool &AnySectionOverflow) {
  Out.switchSection(OutputSection);
  for (const DWARFUnitIndex::Entry &E : TUIndex.getRows()) {
    auto *I = E.getContributions();
    if (!I)
      continue;
    auto P = TypeIndexEntries.insert(std::make_pair(E.getSignature(), TUEntry));
    if (!P.second)
      continue;
    auto &Entry = P.first->second;
    // Zero out the debug_info contribution
    Entry.Contributions[0] = {};
    for (auto Kind : TUIndex.getColumnKinds()) {
      if (!isSupportedSectionKind(Kind))
        continue;
      auto &C =
          Entry.Contributions[getContributionIndex(Kind, TUIndex.getVersion())];
      C.setOffset(C.getOffset() + I->getOffset());
      C.setLength(I->getLength());
      ++I;
    }
    auto &C = Entry.Contributions[TypesContributionIndex];
    Out.emitBytes(Types.substr(
        C.getOffset() -
            TUEntry.Contributions[TypesContributionIndex].getOffset(),
        C.getLength()));
    C.setOffset(TypesOffset);
    uint32_t OldOffset = TypesOffset;
    static_assert(sizeof(OldOffset) == sizeof(TypesOffset));
    TypesOffset += C.getLength();
    if (OldOffset > TypesOffset) {
      if (Error Err = sectionOverflowErrorOrWarning(OldOffset, TypesOffset,
                                                    "Types", OverflowOptValue,
                                                    AnySectionOverflow))
        return Err;
      if (AnySectionOverflow) {
        TypesOffset = OldOffset;
        return Error::success();
      }
    }
  }
  return Error::success();
}

static Error addAllTypesFromTypesSection(
    DWPWriter &Out, MapVector<uint64_t, UnitIndexEntry> &TypeIndexEntries,
    DWPSectionId OutputSection, const std::vector<StringRef> &TypesSections,
    const UnitIndexEntry &CUEntry, uint32_t &TypesOffset,
    OnCuIndexOverflow OverflowOptValue, bool &AnySectionOverflow,
    bool IsLittleEndian) {
  for (StringRef Types : TypesSections) {
    Out.switchSection(OutputSection);
    uint64_t Offset = 0;
    DataExtractor Data(Types, IsLittleEndian);
    while (Data.isValidOffset(Offset)) {
      UnitIndexEntry Entry = CUEntry;
      // Zero out the debug_info contribution
      Entry.Contributions[0] = {};
      auto &C = Entry.Contributions[getContributionIndex(DW_SECT_EXT_TYPES, 2)];
      C.setOffset(TypesOffset);
      auto PrevOffset = Offset;
      // Length of the unit, including the 4 byte length field.
      C.setLength(Data.getU32(&Offset) + 4);

      Data.getU16(&Offset); // Version
      Data.getU32(&Offset); // Abbrev offset
      Data.getU8(&Offset);  // Address size
      auto Signature = Data.getU64(&Offset);
      Offset = PrevOffset + C.getLength32();

      auto P = TypeIndexEntries.insert(std::make_pair(Signature, Entry));
      if (!P.second)
        continue;

      Out.emitBytes(Types.substr(PrevOffset, C.getLength32()));
      uint32_t OldOffset = TypesOffset;
      TypesOffset += C.getLength32();
      if (OldOffset > TypesOffset) {
        if (Error Err = sectionOverflowErrorOrWarning(OldOffset, TypesOffset,
                                                      "Types", OverflowOptValue,
                                                      AnySectionOverflow))
          return Err;
        if (AnySectionOverflow) {
          TypesOffset = OldOffset;
          return Error::success();
        }
      }
    }
  }
  return Error::success();
}

static std::string buildDWODescription(StringRef Name, StringRef DWPName,
                                       StringRef DWOName) {
  std::string Text = "\'";
  Text += Name;
  Text += '\'';
  bool HasDWO = !DWOName.empty();
  bool HasDWP = !DWPName.empty();
  if (HasDWO || HasDWP) {
    Text += " (from ";
    if (HasDWO) {
      Text += '\'';
      Text += DWOName;
      Text += '\'';
    }
    if (HasDWO && HasDWP)
      Text += " in ";
    if (!DWPName.empty()) {
      Text += '\'';
      Text += DWPName;
      Text += '\'';
    }
    Text += ")";
  }
  return Text;
}

static Error createError(StringRef Name, Error E) {
  return make_error<DWPError>(
      ("failure while decompressing compressed section: '" + Name + "', " +
       llvm::toString(std::move(E)))
          .str());
}

static Error
handleCompressedSection(std::deque<SmallString<32>> &UncompressedSections,
                        SectionRef Sec, StringRef Name, StringRef &Contents) {
  auto *Obj = dyn_cast<ELFObjectFileBase>(Sec.getObject());
  if (!Obj ||
      !(static_cast<ELFSectionRef>(Sec).getFlags() & ELF::SHF_COMPRESSED))
    return Error::success();
  bool IsLE = isa<object::ELF32LEObjectFile>(Obj) ||
              isa<object::ELF64LEObjectFile>(Obj);
  bool Is64 = isa<object::ELF64LEObjectFile>(Obj) ||
              isa<object::ELF64BEObjectFile>(Obj);
  Expected<Decompressor> Dec = Decompressor::create(Name, Contents, IsLE, Is64);
  if (!Dec)
    return createError(Name, Dec.takeError());

  UncompressedSections.emplace_back();
  if (Error E = Dec->resizeAndDecompress(UncompressedSections.back()))
    return createError(Name, std::move(E));

  Contents = UncompressedSections.back();
  return Error::success();
}

static Error
buildDuplicateError(const std::pair<uint64_t, UnitIndexEntry> &PrevE,
                    const CompileUnitIdentifiers &ID, StringRef DWPName) {
  return make_error<DWPError>(
      std::string("duplicate DWO ID (") + utohexstr(PrevE.first) + ") in " +
      buildDWODescription(PrevE.second.Name, PrevE.second.DWPName,
                          PrevE.second.DWOName) +
      " and " + buildDWODescription(ID.Name, DWPName, ID.DWOName));
}

namespace llvm {
// Parse and return the header of an info section compile/type unit.
Expected<InfoSectionUnitHeader>
parseInfoSectionUnitHeader(StringRef Info, bool IsLittleEndian) {
  InfoSectionUnitHeader Header;
  Error Err = Error::success();
  uint64_t Offset = 0;
  DWARFDataExtractor InfoData(Info, IsLittleEndian, 0);
  std::tie(Header.Length, Header.Format) =
      InfoData.getInitialLength(&Offset, &Err);
  if (Err)
    return make_error<DWPError>("cannot parse compile unit length: " +
                                llvm::toString(std::move(Err)));

  if (!InfoData.isValidOffset(Offset + (Header.Length - 1))) {
    return make_error<DWPError>(
        "compile unit exceeds .debug_info section range: " +
        utostr(Offset + Header.Length) + " >= " + utostr(InfoData.size()));
  }

  Header.Version = InfoData.getU16(&Offset, &Err);
  if (Err)
    return make_error<DWPError>("cannot parse compile unit version: " +
                                llvm::toString(std::move(Err)));

  uint64_t MinHeaderLength;
  if (Header.Version >= 5) {
    // Size: Version (2), UnitType (1), AddrSize (1), DebugAbbrevOffset (4),
    // Signature (8)
    MinHeaderLength = 16;
  } else {
    // Size: Version (2), DebugAbbrevOffset (4), AddrSize (1)
    MinHeaderLength = 7;
  }
  if (Header.Length < MinHeaderLength) {
    return make_error<DWPError>("unit length is too small: expected at least " +
                                utostr(MinHeaderLength) + " got " +
                                utostr(Header.Length) + ".");
  }
  if (Header.Version >= 5) {
    Header.UnitType = InfoData.getU8(&Offset);
    Header.AddrSize = InfoData.getU8(&Offset);
    Header.DebugAbbrevOffset = InfoData.getU32(&Offset);
    Header.Signature = InfoData.getU64(&Offset);
    if (Header.UnitType == dwarf::DW_UT_split_type) {
      // Type offset.
      MinHeaderLength += 4;
      if (Header.Length < MinHeaderLength)
        return make_error<DWPError>("type unit is missing type offset");
      InfoData.getU32(&Offset);
    }
  } else {
    // Note that, address_size and debug_abbrev_offset fields have switched
    // places between dwarf version 4 and 5.
    Header.DebugAbbrevOffset = InfoData.getU32(&Offset);
    Header.AddrSize = InfoData.getU8(&Offset);
  }

  Header.HeaderSize = Offset;
  return Header;
}

namespace {
/// Everything write() needs from one input. Filled in parallel by loadInput()
/// and mergeStrings(), then consumed in input order.
struct InputFile {
  std::optional<OwningBinary<ObjectFile>> Binary;
  // The error from loading this input. It is only reported once write()
  // reaches this input, so that errors are reported in input order and not at
  // all for inputs after a soft-stop overflow.
  std::optional<Error> Err;
  std::deque<SmallString<32>> UncompressedSections;
  // Sections copied to the output unchanged, in input order.
  SmallVector<std::pair<DWPSectionId, StringRef>, 8> PassThrough;
  StringRef StrSection;
  StringRef StrOffsetsSection;
  StringRef AbbrevSection;
  StringRef CUIndexSection;
  StringRef TUIndexSection;
  std::vector<StringRef> TypesSections;
  std::vector<StringRef> InfoSections;
  // The length of each section, used to compute the unit contributions.
  SectionLengths SectionLength;
  // The header of the first unit in InfoSections, if there is one.
  InfoSectionUnitHeader Header;

  // The units in InfoSections, for inputs that are not .dwp files.
  struct InfoUnit {
    // The type signature, or for compile units the DWO ID.
    uint64_t Signature;
    uint32_t Length;
    uint16_t Version;
    uint8_t UnitType;
  };
  std::vector<InfoUnit> Units;
  // The name and DWO name of each compile unit in Units, from
  // CompileUnitIdentifiers.
  std::vector<std::pair<const char *, const char *>> CUNames;
  // The end of each section's units in Units.
  SmallVector<size_t, 1> InfoSectionUnitEnd;
  // The error that stopped parsing the units. If UnitErrInHeader is set, it
  // occurred parsing the unit that would have followed Units; otherwise it
  // occurred reading the identifiers of the last compile unit in Units.
  std::optional<Error> UnitErr;
  bool UnitErrInHeader = false;

  // Whether this input's strings take part in mergeStrings().
  bool MergeStrings = false;
  // Runs of adjacent strings that first occur in this input, to append to
  // .debug_str.dwo.
  SmallVector<StringRef, 0> NewStrs;
  // This input's .debug_str_offsets.dwo, rewritten for the merged strings.
  SmallVector<char, 0> NewStrOffsets;

  ~InputFile() {
    if (Err)
      consumeError(std::move(*Err));
    if (UnitErr)
      consumeError(std::move(*UnitErr));
  }

  ObjectFile &getObj() { return *Binary->getBinary(); }
};

/// The state of the strings of one input while mergeStrings() processes the
/// batch of inputs it belongs to.
struct InputStrings {
  // The input's .debug_str.dwo.
  StringRef Section;
  // The offset of each string in Section, followed by the end of the last
  // string.
  std::vector<uint64_t> Starts;
  std::vector<uint32_t> Hashes;
  // The string indices grouped by shard; shard S is
  // [ShardBegin[S], ShardBegin[S + 1]). Empty if there is only one shard.
  std::vector<uint32_t> ByShard;
  std::vector<uint32_t> ShardBegin;
  // For each string, first the value of the slot of its first occurrence, and
  // then its output offset.
  std::vector<uint64_t> OwnerOrOffset;
  // Whether each string occurs here first.
  BitVector IsNew;
  // The total size of the strings that first occur in this input.
  uint64_t NewBytes = 0;

  size_t size() const { return Starts.empty() ? 0 : Starts.size() - 1; }

  StringRef get(size_t I) const {
    return Section.slice(Starts[I], Starts[I + 1]);
  }
};
} // namespace

// Strings are deduplicated with one hash table per shard so that the shards can
// be processed in parallel. The shard is taken from the top bits of the hash.
// Each shard visits the strings of all inputs, which costs locality, so use no
// more shards than threads.
static unsigned getStrShardBits() {
  return Log2_32_Ceil(
      std::min(parallel::strategy.compute_thread_count(), 256u));
}

static unsigned getStrShard(uint32_t Hash, unsigned ShardBits) {
  return ShardBits ? Hash >> (32 - ShardBits) : 0;
}

static uint64_t addressAsInt(const uint64_t *P) {
  return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(P));
}

static void appendIntValue(SmallVectorImpl<char> &Buf, uint64_t Value,
                           unsigned Size, bool IsLittleEndian) {
  for (unsigned I = 0; I < Size; ++I) {
    unsigned Shift = IsLittleEndian ? 8 * I : 8 * (Size - 1 - I);
    Buf.push_back(static_cast<char>((Value >> Shift) & 0xff));
  }
}

// Split a .debug_str.dwo into strings, hash them, and group them by shard.
static void scanStrings(StringRef Section, InputStrings &Strs,
                        unsigned ShardBits) {
  Strs.Section = Section;
  // Like DataExtractor::getCStr, ignore trailing bytes without a terminator.
  uint64_t Offset = 0;
  while (Offset < Section.size()) {
    size_t End = Section.find('\0', Offset);
    if (End == StringRef::npos)
      break;
    Strs.Starts.push_back(Offset);
    StringRef S = Section.slice(Offset, End + 1);
    Strs.Hashes.push_back(static_cast<uint32_t>(xxh3_64bits(S)));
    Offset = End + 1;
  }
  if (Strs.Starts.empty())
    return;
  Strs.Starts.push_back(Offset);
  Strs.OwnerOrOffset.resize(Strs.Hashes.size());

  if (ShardBits == 0)
    return;
  unsigned NumShards = 1 << ShardBits;
  Strs.ShardBegin.assign(NumShards + 1, 0);
  for (uint32_t H : Strs.Hashes)
    ++Strs.ShardBegin[getStrShard(H, ShardBits) + 1];
  for (unsigned S = 0; S < NumShards; ++S)
    Strs.ShardBegin[S + 1] += Strs.ShardBegin[S];
  SmallVector<uint32_t, 0> Pos(Strs.ShardBegin.begin(),
                               Strs.ShardBegin.end() - 1);
  Strs.ByShard.resize(Strs.Hashes.size());
  for (size_t I = 0, E = Strs.Hashes.size(); I != E; ++I)
    Strs.ByShard[Pos[getStrShard(Strs.Hashes[I], ShardBits)]++] = I;
}

// Rewrite this input's .debug_str_offsets.dwo using the output offsets of its
// strings.
static void writeStrOffsets(InputFile &F, const InputStrings &Strs,
                            uint16_t Version,
                            const Dwarf64StrOffsetsPromotion StrOffsetsOptValue,
                            bool IsLittleEndian) {
  // Keep track if any new string offsets exceed UINT32_MAX. If any do, we can
  // emit a DWARF64 .debug_str_offsets table for this compile unit. If the
  // \a StrOffsetsOptValue argument is Dwarf64StrOffsetsPromotion::Always, then
  // force the emission of DWARF64 .debug_str_offsets for testing.
  uint32_t OldOffsetSize = 4;
  uint32_t NewOffsetSize =
      StrOffsetsOptValue == Dwarf64StrOffsetsPromotion::Always ? 8 : 4;
  // Only promote the .debug_str_offsets to DWARF64 if our setting allows it.
  if (StrOffsetsOptValue != Dwarf64StrOffsetsPromotion::Disabled)
    for (uint64_t NewOffset : Strs.OwnerOrOffset)
      if (NewOffset > UINT32_MAX)
        NewOffsetSize = 8;

  ArrayRef<uint64_t> Starts =
      ArrayRef(Strs.Starts).drop_back(Strs.Starts.empty() ? 0 : 1);
  // The offsets usually refer to the strings in order, so try the string after
  // the previous one before searching.
  size_t Next = 0;
  auto Remap = [&](uint64_t OldOffset) -> uint64_t {
    if (Next < Starts.size() && Starts[Next] == OldOffset)
      return Strs.OwnerOrOffset[Next++];
    const uint64_t *It = llvm::lower_bound(Starts, OldOffset);
    if (It == Starts.end() || *It != OldOffset)
      return 0;
    Next = It - Starts.begin() + 1;
    return Strs.OwnerOrOffset[Next - 1];
  };

  // Create a mask so we don't trigger a emitIntValue() assert below if the
  // NewOffset is over 4GB.
  const uint64_t NewOffsetMask = NewOffsetSize == 8 ? UINT64_MAX : UINT32_MAX;
  SmallVectorImpl<char> &Out = F.NewStrOffsets;
  Out.reserve(F.StrOffsetsSection.size() * (NewOffsetSize / OldOffsetSize));
  DataExtractor Data(F.StrOffsetsSection, IsLittleEndian);
  auto WriteNewOffsets = [&](uint64_t &Offset, uint64_t Size) {
    while (Offset < Size) {
      const uint64_t OldOffset = Data.getUnsigned(&Offset, OldOffsetSize);
      // Truncate the string offset like the old llvm-dwp would have if we
      // aren't promoting the .debug_str_offsets to DWARF64.
      appendIntValue(Out, Remap(OldOffset) & NewOffsetMask, NewOffsetSize,
                     IsLittleEndian);
    }
  };

  uint64_t Offset = 0;
  uint64_t Size = F.StrOffsetsSection.size();
  if (Version > 4) {
    while (Offset < Size) {
      const uint64_t HeaderSize = debugStrOffsetsHeaderSize(Data, Version);
      assert(HeaderSize <= Size - Offset &&
             "StrOffsetSection size is less than its header");

      uint64_t ContributionEnd = 0;
      uint64_t ContributionSize = 0;
      uint64_t HeaderLengthOffset = Offset;
      if (HeaderSize == 8) {
        ContributionSize = Data.getU32(&HeaderLengthOffset);
      } else if (HeaderSize == 16) {
        OldOffsetSize = 8;
        HeaderLengthOffset += 4; // skip the dwarf64 marker
        ContributionSize = Data.getU64(&HeaderLengthOffset);
      }
      ContributionEnd = ContributionSize + HeaderLengthOffset;

      StringRef HeaderBytes = Data.getBytes(&Offset, HeaderSize);
      if (OldOffsetSize == 4 && NewOffsetSize == 8) {
        // We had a DWARF32 .debug_str_offsets header, but we need to emit
        // some string offsets that require 64 bit offsets on the .debug_str
        // section. Emit the .debug_str_offsets header in DWARF64 format so we
        // can emit string offsets that exceed UINT32_MAX without truncating
        // the string offset.

        // 2 bytes for DWARF version, 2 bytes pad.
        const uint64_t VersionPadSize = 4;
        const uint64_t NewLength =
            (ContributionSize - VersionPadSize) * 2 + VersionPadSize;
        // Emit the DWARF64 length that starts with a 4 byte DW_LENGTH_DWARF64
        // value followed by the 8 byte updated length.
        appendIntValue(Out, llvm::dwarf::DW_LENGTH_DWARF64, 4, IsLittleEndian);
        appendIntValue(Out, NewLength, 8, IsLittleEndian);
        // Emit DWARF version as a 2 byte integer.
        appendIntValue(Out, Version, 2, IsLittleEndian);
        // Emit 2 bytes of padding.
        appendIntValue(Out, 0, 2, IsLittleEndian);
        // Update the .debug_str_offsets section length contribution for the
        // this .dwo file.
        for (auto &Pair : F.SectionLength) {
          if (Pair.first == DW_SECT_STR_OFFSETS) {
            Pair.second = NewLength + 12;
            break;
          }
        }
      } else {
        // Just emit the same .debug_str_offsets header.
        Out.append(HeaderBytes.begin(), HeaderBytes.end());
      }
      WriteNewOffsets(Offset, ContributionEnd);
    }

  } else {
    assert(OldOffsetSize == NewOffsetSize);
    WriteNewOffsets(Offset, Size);
  }
}

// The inputs are merged in batches of about this much .debug_str.dwo, so that
// the per-string state of only one batch is alive at a time.
static constexpr uint64_t StrMergeBatchBytes = uint64_t(1) << 30;

// The first occurrence of each string is recorded in a slot, which holds either
// the address of the OwnerOrOffset entry of a string first seen in the current
// batch, which is 8-byte aligned, or the tagged output offset of a string first
// seen in an earlier batch.
static uint64_t tagStrOffset(uint64_t Offset) { return (Offset << 1) | 1; }
static bool isTaggedStrOffset(uint64_t Value) { return Value & 1; }

// Deduplicate the strings of all inputs with MergeStrings set and rewrite their
// .debug_str_offsets.dwo. Each string is placed in the output when it is first
// seen in input order, exactly as merging the inputs one by one would, so the
// output does not depend on the number of threads.
static void mergeStrings(MutableArrayRef<InputFile> Files, unsigned ShardBits,
                         const Dwarf64StrOffsetsPromotion StrOffsetsOptValue) {
  // Each shard is updated by a different thread, so keep them on separate
  // cache lines.
  struct alignas(64) Shard {
    // Maps each string to the index of its slot.
    DenseMap<CachedHashStringRef, uint64_t> Map;
    std::vector<uint64_t> Slots;
    // The first slot added in the current batch.
    size_t BatchBegin = 0;
  };
  std::vector<Shard> Shards(1u << ShardBits);

  uint64_t TotalStrBytes = 0;
  std::vector<uint64_t> NewStrBase;
  for (size_t Begin = 0, End = 0; Begin != Files.size(); Begin = End) {
    uint64_t BatchBytes = 0;
    do {
      if (Files[End].MergeStrings)
        BatchBytes += Files[End].StrSection.size();
      ++End;
    } while (End != Files.size() && BatchBytes < StrMergeBatchBytes);
    MutableArrayRef<InputFile> Batch = Files.slice(Begin, End - Begin);
    const bool IsLastBatch = End == Files.size();
    // Freed at the end of the batch.
    std::vector<InputStrings> Strs(Batch.size());

    parallelFor(0, Batch.size(), [&](size_t FI) {
      if (Batch[FI].MergeStrings)
        scanStrings(Batch[FI].StrSection, Strs[FI], ShardBits);
    });

    // Find the first occurrence of each string. Visiting the inputs in order
    // within each shard makes the first insertion the first occurrence.
    parallelFor(0, Shards.size(), [&](size_t ShardIdx) {
      Shard &S = Shards[ShardIdx];
      S.BatchBegin = S.Slots.size();
      for (InputStrings &FS : Strs) {
        auto Visit = [&](size_t I) {
          auto P = S.Map.try_emplace(
              CachedHashStringRef(FS.get(I), FS.Hashes[I]), S.Slots.size());
          if (P.second)
            S.Slots.push_back(addressAsInt(&FS.OwnerOrOffset[I]));
          FS.OwnerOrOffset[I] = S.Slots[P.first->second];
        };
        if (ShardBits == 0) {
          for (size_t I = 0, E = FS.size(); I != E; ++I)
            Visit(I);
        } else if (!FS.ShardBegin.empty()) {
          for (uint32_t J = FS.ShardBegin[ShardIdx],
                        JE = FS.ShardBegin[ShardIdx + 1];
               J != JE; ++J)
            Visit(FS.ByShard[J]);
        }
      }
    });

    parallelFor(0, Batch.size(), [&](size_t FI) {
      InputStrings &FS = Strs[FI];
      FS.IsNew.resize(FS.size());
      for (size_t I = 0, E = FS.size(); I != E; ++I) {
        if (FS.OwnerOrOffset[I] == addressAsInt(&FS.OwnerOrOffset[I])) {
          FS.IsNew.set(I);
          FS.NewBytes += FS.Starts[I + 1] - FS.Starts[I];
        }
      }
    });

    // Assign output offsets to the strings that first occur in each input.
    NewStrBase.resize(Batch.size());
    for (size_t FI = 0, FE = Batch.size(); FI != FE; ++FI) {
      NewStrBase[FI] = TotalStrBytes;
      TotalStrBytes += Strs[FI].NewBytes;
    }
    parallelFor(0, Batch.size(), [&](size_t FI) {
      InputStrings &FS = Strs[FI];
      uint64_t NewOffset = NewStrBase[FI];
      size_t RunBegin = 0, RunEnd = 0;
      auto FlushRun = [&] {
        if (RunBegin != RunEnd)
          Batch[FI].NewStrs.push_back(FS.Section.slice(RunBegin, RunEnd));
        RunBegin = RunEnd = 0;
      };
      for (size_t I = 0, E = FS.size(); I != E; ++I) {
        if (!FS.IsNew[I]) {
          FlushRun();
          continue;
        }
        FS.OwnerOrOffset[I] = NewOffset;
        NewOffset += FS.Starts[I + 1] - FS.Starts[I];
        if (RunBegin == RunEnd)
          RunBegin = FS.Starts[I];
        RunEnd = FS.Starts[I + 1];
      }
      FlushRun();
    });

    // Resolve the remaining strings to the offset of their first occurrence and
    // rewrite the string offsets. This only reads entries that the previous
    // step assigned, so the inputs can be processed in parallel.
    parallelFor(0, Batch.size(), [&](size_t FI) {
      InputFile &F = Batch[FI];
      InputStrings &FS = Strs[FI];
      if (!F.MergeStrings)
        return;
      for (size_t I = 0, E = FS.size(); I != E; ++I) {
        if (FS.IsNew[I])
          continue;
        uint64_t V = FS.OwnerOrOffset[I];
        FS.OwnerOrOffset[I] = isTaggedStrOffset(V)
                                  ? V >> 1
                                  : *reinterpret_cast<const uint64_t *>(
                                        static_cast<uintptr_t>(V));
      }
      writeStrOffsets(F, FS, F.Header.Version, StrOffsetsOptValue,
                      F.getObj().isLittleEndian());
    });

    // Replace the addresses in this batch's slots with the output offsets,
    // since this batch's state is about to be freed.
    if (!IsLastBatch) {
      parallelFor(0, Shards.size(), [&](size_t ShardIdx) {
        Shard &S = Shards[ShardIdx];
        for (size_t I = S.BatchBegin, E = S.Slots.size(); I != E; ++I)
          S.Slots[I] = tagStrOffset(*reinterpret_cast<const uint64_t *>(
              static_cast<uintptr_t>(S.Slots[I])));
      });
    }
  }
}

enum AccessField { Offset, Length };

static void
writeIndexTable(DWPWriter &Out, ArrayRef<unsigned> ContributionOffsets,
                const MapVector<uint64_t, UnitIndexEntry> &IndexEntries,
                const AccessField &Field) {
  for (const auto &E : IndexEntries)
    for (size_t I = 0; I != std::size(E.second.Contributions); ++I)
      if (ContributionOffsets[I])
        Out.emitIntValue((Field == AccessField::Offset
                              ? E.second.Contributions[I].getOffset32()
                              : E.second.Contributions[I].getLength32()),
                         4);
}

static void writeIndex(DWPWriter &Out, DWPSectionId Section,
                       ArrayRef<unsigned> ContributionOffsets,
                       const MapVector<uint64_t, UnitIndexEntry> &IndexEntries,
                       uint32_t IndexVersion) {
  if (IndexEntries.empty())
    return;

  unsigned Columns = 0;
  for (auto &C : ContributionOffsets)
    if (C)
      ++Columns;

  std::vector<unsigned> Buckets(NextPowerOf2(3 * IndexEntries.size() / 2));
  uint64_t Mask = Buckets.size() - 1;
  size_t I = 0;
  for (const auto &P : IndexEntries) {
    auto S = P.first;
    auto H = S & Mask;
    auto HP = ((S >> 32) & Mask) | 1;
    while (Buckets[H]) {
      assert(S != IndexEntries.begin()[Buckets[H] - 1].first &&
             "Duplicate unit");
      H = (H + HP) & Mask;
    }
    Buckets[H] = I + 1;
    ++I;
  }

  Out.switchSection(Section);
  // Header layout differs between v2 and v5; see DWARFUnitIndex::Header::parse.
  if (IndexVersion >= 5) {
    Out.emitIntValue(IndexVersion, 2); // Version
    Out.emitIntValue(0, 2);            // Padding
  } else {
    Out.emitIntValue(IndexVersion, 4); // Version
  }
  Out.emitIntValue(Columns, 4);             // Columns
  Out.emitIntValue(IndexEntries.size(), 4); // Num Units
  Out.emitIntValue(Buckets.size(), 4);      // Num Buckets

  // Write the signatures.
  for (const auto &I : Buckets)
    Out.emitIntValue(I ? IndexEntries.begin()[I - 1].first : 0, 8);

  // Write the indexes.
  for (const auto &I : Buckets)
    Out.emitIntValue(I, 4);

  // Write the column headers (which sections will appear in the table)
  for (size_t I = 0; I != ContributionOffsets.size(); ++I)
    if (ContributionOffsets[I])
      Out.emitIntValue(getOnDiskSectionId(I), 4);

  // Write the offsets.
  writeIndexTable(Out, ContributionOffsets, IndexEntries, AccessField::Offset);

  // Write the lengths.
  writeIndexTable(Out, ContributionOffsets, IndexEntries, AccessField::Length);
}

/// Map input ELF section names to DWP section IDs and DWARF section kinds.
static const StringMap<std::pair<DWPSectionId, DWARFSectionKind>> &
getKnownSections() {
  static const StringMap<std::pair<DWPSectionId, DWARFSectionKind>> Map = {
      {"debug_info.dwo", {DS_Info, DW_SECT_INFO}},
      {"debug_types.dwo", {DS_Types, DW_SECT_EXT_TYPES}},
      {"debug_str_offsets.dwo", {DS_StrOffsets, DW_SECT_STR_OFFSETS}},
      {"debug_str.dwo", {DS_Str, static_cast<DWARFSectionKind>(0)}},
      {"debug_loc.dwo", {DS_Loc, DW_SECT_EXT_LOC}},
      {"debug_line.dwo", {DS_Line, DW_SECT_LINE}},
      {"debug_macro.dwo", {DS_Macro, DW_SECT_MACRO}},
      {"debug_abbrev.dwo", {DS_Abbrev, DW_SECT_ABBREV}},
      {"debug_loclists.dwo", {DS_Loclists, DW_SECT_LOCLISTS}},
      {"debug_rnglists.dwo", {DS_Rnglists, DW_SECT_RNGLISTS}},
      {"debug_cu_index", {DS_CUIndex, static_cast<DWARFSectionKind>(0)}},
      {"debug_tu_index", {DS_TUIndex, static_cast<DWARFSectionKind>(0)}},
  };
  return Map;
}

static Error handleSection(
    const StringMap<std::pair<DWPSectionId, DWARFSectionKind>> &KnownSections,
    const SectionRef &Section, InputFile &F) {
  if (Section.isBSS())
    return Error::success();

  if (Section.isVirtual())
    return Error::success();

  Expected<StringRef> NameOrErr = Section.getName();
  if (!NameOrErr)
    return NameOrErr.takeError();
  StringRef Name = *NameOrErr;

  Expected<StringRef> ContentsOrErr = Section.getContents();
  if (!ContentsOrErr)
    return ContentsOrErr.takeError();
  StringRef Contents = *ContentsOrErr;

  if (auto Err = handleCompressedSection(F.UncompressedSections, Section, Name,
                                         Contents))
    return Err;

  Name = Name.substr(Name.find_first_not_of("._"));

  auto SectionPair = KnownSections.find(Name);
  if (SectionPair == KnownSections.end())
    return Error::success();

  DWPSectionId SectionId = SectionPair->second.first;
  DWARFSectionKind Kind = SectionPair->second.second;

  if (Kind) {
    if (Kind != DW_SECT_EXT_TYPES && Kind != DW_SECT_INFO)
      F.SectionLength.push_back(std::make_pair(Kind, Contents.size()));
    if (Kind == DW_SECT_ABBREV)
      F.AbbrevSection = Contents;
  }

  switch (SectionId) {
  case DS_StrOffsets:
    F.StrOffsetsSection = Contents;
    break;
  case DS_Str:
    F.StrSection = Contents;
    break;
  case DS_Types:
    F.TypesSections.push_back(Contents);
    break;
  case DS_CUIndex:
    F.CUIndexSection = Contents;
    break;
  case DS_TUIndex:
    F.TUIndexSection = Contents;
    break;
  case DS_Info:
    F.InfoSections.push_back(Contents);
    break;
  default:
    // Pass-through: emitted directly to the output (zero-copy).
    F.PassThrough.push_back({SectionId, Contents});
    break;
  }
  return Error::success();
}

// Parse the headers of the units in a .dwo file, and the identifiers of its
// compile units, ahead of write() which consumes them in input order.
static void parseUnits(StringRef Input, InputFile &F) {
  bool IsLittleEndian = F.getObj().isLittleEndian();
  for (StringRef Info : F.InfoSections) {
    uint64_t UnitOffset = 0;
    while (Info.size() > UnitOffset) {
      Expected<InfoSectionUnitHeader> HeaderOrError =
          parseInfoSectionUnitHeader(Info.substr(UnitOffset, Info.size()),
                                     IsLittleEndian);
      if (!HeaderOrError) {
        F.UnitErr.emplace(HeaderOrError.takeError());
        F.UnitErrInHeader = true;
        F.InfoSectionUnitEnd.push_back(F.Units.size());
        return;
      }
      InfoSectionUnitHeader &Header = *HeaderOrError;
      uint32_t Length = Header.Length + 4;
      InputFile::InfoUnit &U = F.Units.emplace_back();
      U.Signature = Header.Signature.value_or(0);
      U.Length = Header.Length;
      U.Version = Header.Version;
      U.UnitType = Header.UnitType;
      if (Header.Version < 5 || Header.UnitType == dwarf::DW_UT_split_compile) {
        Expected<CompileUnitIdentifiers> EID = getCUIdentifiers(
            Header, F.AbbrevSection, Info.substr(UnitOffset, Length),
            F.StrOffsetsSection, F.StrSection, IsLittleEndian);
        if (!EID) {
          F.UnitErr.emplace(createFileError(Input, EID.takeError()));
          F.InfoSectionUnitEnd.push_back(F.Units.size());
          return;
        }
        U.Signature = EID->Signature;
        F.CUNames.push_back({EID->Name, EID->DWOName});
      }
      UnitOffset += Length;
    }
    F.InfoSectionUnitEnd.push_back(F.Units.size());
  }
}

static Error loadInput(StringRef Input, InputFile &F) {
  auto ErrOrObj = object::ObjectFile::createObjectFile(Input);
  if (!ErrOrObj) {
    return handleErrors(ErrOrObj.takeError(),
                        [&](std::unique_ptr<ECError> EC) -> Error {
                          return createFileError(Input, Error(std::move(EC)));
                        });
  }
  F.Binary.emplace(std::move(*ErrOrObj));
  ObjectFile &Obj = F.getObj();

  const auto &KnownSections = getKnownSections();
  for (const auto &Section : Obj.sections())
    if (auto Err = handleSection(KnownSections, Section, F))
      return Err;

  if (F.InfoSections.empty())
    return Error::success();

  Expected<InfoSectionUnitHeader> HeaderOrErr =
      parseInfoSectionUnitHeader(F.InfoSections.front(), Obj.isLittleEndian());
  if (!HeaderOrErr)
    return HeaderOrErr.takeError();
  F.Header = *HeaderOrErr;

  if (F.CUIndexSection.empty()) {
    parseUnits(Input, F);
    // Type units can number in the millions, so drop the excess capacity.
    F.Units.shrink_to_fit();
    F.CUNames.shrink_to_fit();
  }
  return Error::success();
}

Error write(DWPWriter &Out, ArrayRef<std::string> Inputs,
            OnCuIndexOverflow OverflowOptValue,
            Dwarf64StrOffsetsPromotion StrOffsetsOptValue,
            raw_pwrite_stream *OutputOS) {
  MapVector<uint64_t, UnitIndexEntry> IndexEntries;
  MapVector<uint64_t, UnitIndexEntry> TypeIndexEntries;

  uint32_t ContributionOffsets[8] = {};
  uint16_t Version = 0;
  uint32_t IndexVersion = 0;
  StringRef FirstInput;
  bool AnySectionOverflow = false;

  // When there is only one input, all strings are unique and offsets don't
  // need remapping, so both sections are copied directly.
  const bool CopyStrings =
      Inputs.size() == 1 &&
      StrOffsetsOptValue != Dwarf64StrOffsetsPromotion::Always;

  // Load the inputs and merge their strings in parallel. The loop below then
  // assembles the output in input order. Inputs are kept alive until the
  // output is written since the output refers to their contents.
  std::vector<InputFile> Files(Inputs.size());
  parallelFor(0, Inputs.size(), [&](size_t I) {
    InputFile &F = Files[I];
    Error Err = loadInput(Inputs[I], F);
    F.MergeStrings = !Err && !CopyStrings && !F.InfoSections.empty() &&
                     !F.StrSection.empty() && !F.StrOffsetsSection.empty();
    F.Err.emplace(std::move(Err));
  });
  mergeStrings(Files, getStrShardBits(), StrOffsetsOptValue);

  bool MachineSet = false;

  for (size_t InputIdx = 0; InputIdx != Inputs.size(); ++InputIdx) {
    const std::string &Input = Inputs[InputIdx];
    InputFile &F = Files[InputIdx];
    if (*F.Err)
      return std::move(*F.Err);
    auto &Obj = F.getObj();

    // Set output format metadata from the first input file.
    if (!MachineSet) {
      if (auto *ELFObj = dyn_cast<ELFObjectFileBase>(&Obj)) {
        Out.setMachine(ELFObj->getEMachine());
        Out.setOSABI(ELFObj->getEIdentOSABI());
      } else if (Obj.isWasm()) {
        Out.setIsWASM(true);
      }
      Out.setIsLittleEndian(Obj.isLittleEndian());
      MachineSet = true;
    }

    UnitIndexEntry CurEntry = {};

    StringRef CurStrSection = F.StrSection;
    StringRef CurStrOffsetSection = F.StrOffsetsSection;
    const std::vector<StringRef> &CurTypesSection = F.TypesSections;
    const std::vector<StringRef> &CurInfoSection = F.InfoSections;
    StringRef AbbrevSection = F.AbbrevSection;
    StringRef CurCUIndexSection = F.CUIndexSection;
    StringRef CurTUIndexSection = F.TUIndexSection;

    // This maps each section contained in this file to its length.
    // This information is later on used to calculate the contributions,
    // i.e. offset and length, of each compile/type unit to a section.
    SectionLengths &SectionLength = F.SectionLength;

    for (auto [SectionId, Contents] : F.PassThrough) {
      Out.switchSection(SectionId);
      Out.emitBytes(Contents);
    }

    if (CurInfoSection.empty())
      continue;

    InfoSectionUnitHeader &Header = F.Header;

    if (Version == 0) {
      Version = Header.Version;
      IndexVersion = Version < 5 ? 2 : 5;
      FirstInput = Input;
    } else if (Version != Header.Version) {
      return make_error<DWPError>(
          "incompatible DWARF compile unit version: " + Input + " (version " +
          utostr(Header.Version) + ") and " + FirstInput.str() + " (version " +
          utostr(Version) + ")");
    }

    // Could possibly produce an error or warning if one of these was non-null
    // but the other was null.
    if (CopyStrings && !CurStrSection.empty() && !CurStrOffsetSection.empty()) {
      Out.switchSection(DS_Str);
      Out.emitBytes(CurStrSection);
      Out.switchSection(DS_StrOffsets);
      Out.emitBytes(CurStrOffsetSection);
    } else if (F.MergeStrings) {
      Out.switchSection(DS_Str);
      for (StringRef S : F.NewStrs)
        Out.emitBytes(S);
      Out.switchSection(DS_StrOffsets);
      Out.emitBytes(StringRef(F.NewStrOffsets.data(), F.NewStrOffsets.size()));
    }

    for (auto Pair : SectionLength) {
      auto Index = getContributionIndex(Pair.first, IndexVersion);
      CurEntry.Contributions[Index].setOffset(ContributionOffsets[Index]);
      CurEntry.Contributions[Index].setLength(Pair.second);
      uint32_t OldOffset = ContributionOffsets[Index];
      ContributionOffsets[Index] += CurEntry.Contributions[Index].getLength32();
      if (OldOffset > ContributionOffsets[Index]) {
        uint32_t SectionIndex = 0;
        for (auto &Section : Obj.sections()) {
          if (SectionIndex == Index) {
            if (Error Err = sectionOverflowErrorOrWarning(
                    OldOffset, ContributionOffsets[Index], *Section.getName(),
                    OverflowOptValue, AnySectionOverflow))
              return Err;
          }
          ++SectionIndex;
        }
        if (AnySectionOverflow)
          break;
      }
    }

    uint32_t &InfoSectionOffset =
        ContributionOffsets[getContributionIndex(DW_SECT_INFO, IndexVersion)];
    if (CurCUIndexSection.empty()) {
      bool FoundCUUnit = false;
      Out.switchSection(DS_Info);
      size_t UnitIdx = 0;
      size_t CUIdx = 0;
      for (size_t SectionIdx = 0; SectionIdx != F.InfoSectionUnitEnd.size();
           ++SectionIdx) {
        StringRef Info = CurInfoSection[SectionIdx];
        uint64_t UnitOffset = 0;
        bool Overflowed = false;
        for (; UnitIdx != F.InfoSectionUnitEnd[SectionIdx]; ++UnitIdx) {
          const InputFile::InfoUnit &U = F.Units[UnitIdx];

          UnitIndexEntry Entry = CurEntry;
          auto &C = Entry.Contributions[getContributionIndex(DW_SECT_INFO,
                                                             IndexVersion)];
          C.setOffset(InfoSectionOffset);
          C.setLength(U.Length + 4);

          if (std::numeric_limits<uint32_t>::max() - InfoSectionOffset <
              C.getLength32()) {
            if (Error Err = sectionOverflowErrorOrWarning(
                    InfoSectionOffset, InfoSectionOffset + C.getLength32(),
                    "debug_info", OverflowOptValue, AnySectionOverflow))
              return Err;
            if (AnySectionOverflow) {
              FoundCUUnit = true;
              Overflowed = true;
              break;
            }
          }

          UnitOffset += C.getLength32();
          if (U.Version < 5 || U.UnitType == dwarf::DW_UT_split_compile) {
            if (F.UnitErr && !F.UnitErrInHeader &&
                UnitIdx + 1 == F.Units.size())
              return std::move(*F.UnitErr);
            CompileUnitIdentifiers ID;
            ID.Signature = U.Signature;
            std::tie(ID.Name, ID.DWOName) = F.CUNames[CUIdx++];
            auto P = IndexEntries.insert(std::make_pair(ID.Signature, Entry));
            if (!P.second)
              return buildDuplicateError(*P.first, ID, "");
            P.first->second.Name = ID.Name;
            P.first->second.DWOName = ID.DWOName;

            FoundCUUnit = true;
          } else if (U.UnitType == dwarf::DW_UT_split_type) {
            auto P =
                TypeIndexEntries.insert(std::make_pair(U.Signature, Entry));
            if (!P.second)
              continue;
          }
          Out.emitBytes(
              Info.substr(UnitOffset - C.getLength32(), C.getLength32()));
          InfoSectionOffset += C.getLength32();
        }
        if (!Overflowed && F.UnitErr && F.UnitErrInHeader &&
            SectionIdx + 1 == F.InfoSectionUnitEnd.size())
          return std::move(*F.UnitErr);
        if (AnySectionOverflow)
          break;
      }

      if (!FoundCUUnit)
        return make_error<DWPError>("no compile unit found in file: " + Input);

      if (IndexVersion == 2) {
        // Add types from the .debug_types section from DWARF < 5.
        if (Error Err = addAllTypesFromTypesSection(
                Out, TypeIndexEntries, DS_Types, CurTypesSection, CurEntry,
                ContributionOffsets[getContributionIndex(DW_SECT_EXT_TYPES, 2)],
                OverflowOptValue, AnySectionOverflow, Obj.isLittleEndian()))
          return Err;
      }
      if (AnySectionOverflow)
        break;
      continue;
    }

    if (CurInfoSection.size() != 1)
      return make_error<DWPError>("expected exactly one occurrence of a debug "
                                  "info section in a .dwp file");
    StringRef DwpSingleInfoSection = CurInfoSection.front();

    DWARFUnitIndex CUIndex(DW_SECT_INFO);
    DataExtractor CUIndexData(CurCUIndexSection, Obj.isLittleEndian());
    if (!CUIndex.parse(CUIndexData))
      return make_error<DWPError>("failed to parse cu_index");
    if (CUIndex.getVersion() != IndexVersion)
      return make_error<DWPError>("incompatible cu_index versions, found " +
                                  utostr(CUIndex.getVersion()) +
                                  " and expecting " + utostr(IndexVersion));

    Out.switchSection(DS_Info);
    for (const DWARFUnitIndex::Entry &E : CUIndex.getRows()) {
      auto *I = E.getContributions();
      if (!I)
        continue;
      auto P = IndexEntries.insert(std::make_pair(E.getSignature(), CurEntry));
      StringRef CUInfoSection =
          getSubsection(DwpSingleInfoSection, E, DW_SECT_INFO);
      Expected<InfoSectionUnitHeader> HeaderOrError =
          parseInfoSectionUnitHeader(CUInfoSection, Obj.isLittleEndian());
      if (!HeaderOrError)
        return HeaderOrError.takeError();
      InfoSectionUnitHeader &Header = *HeaderOrError;

      Expected<CompileUnitIdentifiers> EID = getCUIdentifiers(
          Header, getSubsection(AbbrevSection, E, DW_SECT_ABBREV),
          CUInfoSection,
          getSubsection(CurStrOffsetSection, E, DW_SECT_STR_OFFSETS),
          CurStrSection, Obj.isLittleEndian());
      if (!EID)
        return createFileError(Input, EID.takeError());
      const auto &ID = *EID;
      if (!P.second)
        return buildDuplicateError(*P.first, ID, Input);
      auto &NewEntry = P.first->second;
      NewEntry.Name = ID.Name;
      NewEntry.DWOName = ID.DWOName;
      NewEntry.DWPName = Input;
      for (auto Kind : CUIndex.getColumnKinds()) {
        if (!isSupportedSectionKind(Kind))
          continue;
        auto &C =
            NewEntry.Contributions[getContributionIndex(Kind, IndexVersion)];
        C.setOffset(C.getOffset() + I->getOffset());
        C.setLength(I->getLength());
        ++I;
      }
      unsigned Index = getContributionIndex(DW_SECT_INFO, IndexVersion);
      auto &C = NewEntry.Contributions[Index];
      Out.emitBytes(CUInfoSection);
      C.setOffset(InfoSectionOffset);
      InfoSectionOffset += C.getLength32();
    }

    if (!CurTUIndexSection.empty()) {
      llvm::DWARFSectionKind TUSectionKind;
      DWPSectionId OutSection;
      StringRef TypeInputSection;
      // Write type units into debug info section for DWARFv5.
      if (Version >= 5) {
        TUSectionKind = DW_SECT_INFO;
        OutSection = DS_Info;
        TypeInputSection = DwpSingleInfoSection;
      } else {
        // Write type units into debug types section for DWARF < 5.
        if (CurTypesSection.size() != 1)
          return make_error<DWPError>(
              "multiple type unit sections in .dwp file");

        TUSectionKind = DW_SECT_EXT_TYPES;
        OutSection = DS_Types;
        TypeInputSection = CurTypesSection.front();
      }

      DWARFUnitIndex TUIndex(TUSectionKind);
      DataExtractor TUIndexData(CurTUIndexSection, Obj.isLittleEndian());
      if (!TUIndex.parse(TUIndexData))
        return make_error<DWPError>("failed to parse tu_index");
      if (TUIndex.getVersion() != IndexVersion)
        return make_error<DWPError>("incompatible tu_index versions, found " +
                                    utostr(TUIndex.getVersion()) +
                                    " and expecting " + utostr(IndexVersion));

      unsigned TypesContributionIndex =
          getContributionIndex(TUSectionKind, IndexVersion);
      if (Error Err = addAllTypesFromDWP(
              Out, TypeIndexEntries, TUIndex, OutSection, TypeInputSection,
              CurEntry, ContributionOffsets[TypesContributionIndex],
              TypesContributionIndex, OverflowOptValue, AnySectionOverflow))
        return Err;
    }
    if (AnySectionOverflow)
      break;
  }

  if (Version < 5) {
    // Lie about there being no info contributions so the TU index only includes
    // the type unit contribution for DWARF < 5. In DWARFv5 the TU index has a
    // contribution to the info section, so we do not want to lie about it.
    ContributionOffsets[0] = 0;
  }
  writeIndex(Out, DS_TUIndex, ContributionOffsets, TypeIndexEntries,
             IndexVersion);

  if (Version < 5) {
    // Lie about the type contribution for DWARF < 5. In DWARFv5 the type
    // section does not exist, so no need to do anything about this.
    ContributionOffsets[getContributionIndex(DW_SECT_EXT_TYPES, 2)] = 0;
    // Unlie about the info contribution
    ContributionOffsets[0] = 1;
  }

  writeIndex(Out, DS_CUIndex, ContributionOffsets, IndexEntries, IndexVersion);

  // Write ELF output while input data is still alive (zero-copy chunks
  // reference mmap'd input data held by the Files vector above).
  if (OutputOS)
    return Out.write(*OutputOS);

  return Error::success();
}

//===----------------------------------------------------------------------===//
// DWPWriter::writeELF — produce a minimal ELF64 relocatable object.
//===----------------------------------------------------------------------===//

Error DWPWriter::writeELF(raw_pwrite_stream &OS) {
  support::endian::Writer Wr(OS, IsLittleEndian ? llvm::endianness::little
                                                : llvm::endianness::big);

  // Section metadata table.
  struct SectionMeta {
    DWPSectionId Id;
    const char *Name;
    uint64_t Flags;
    uint64_t EntSize;
  };
  static constexpr SectionMeta Meta[] = {
      {DS_Loclists, ".debug_loclists.dwo", ELF::SHF_EXCLUDE, 0},
      {DS_Loc, ".debug_loc.dwo", ELF::SHF_EXCLUDE, 0},
      {DS_Abbrev, ".debug_abbrev.dwo", ELF::SHF_EXCLUDE, 0},
      {DS_Line, ".debug_line.dwo", ELF::SHF_EXCLUDE, 0},
      {DS_Rnglists, ".debug_rnglists.dwo", ELF::SHF_EXCLUDE, 0},
      {DS_Macro, ".debug_macro.dwo", ELF::SHF_EXCLUDE, 0},
      {DS_Str, ".debug_str.dwo",
       ELF::SHF_EXCLUDE | ELF::SHF_MERGE | ELF::SHF_STRINGS, 1},
      {DS_StrOffsets, ".debug_str_offsets.dwo", ELF::SHF_EXCLUDE, 0},
      {DS_Info, ".debug_info.dwo", ELF::SHF_EXCLUDE, 0},
      {DS_Types, ".debug_types.dwo", ELF::SHF_EXCLUDE, 0},
      {DS_TUIndex, ".debug_tu_index", 0, 0},
      {DS_CUIndex, ".debug_cu_index", 0, 0},
  };

  // Collect non-empty sections and build the section name string table.
  struct OutputEntry {
    SectionData *Data;
    const char *Name;
    uint64_t Flags;
    uint64_t EntSize;
    uint32_t NameOffset;
    uint64_t FileOffset; // filled in during layout
    uint64_t Size;       // filled in during layout
  };
  SmallVector<OutputEntry> Entries;

  SmallString<256> Strtab;
  Strtab.push_back('\0'); // null string at offset 0

  for (const auto &M : Meta) {
    if (Sections[M.Id].empty())
      continue;
    uint32_t NameOff = Strtab.size();
    Strtab.append(M.Name);
    Strtab.push_back('\0');
    Entries.push_back(
        {&Sections[M.Id], M.Name, M.Flags, M.EntSize, NameOff, 0, 0});
  }

  // Add .strtab and .symtab name entries.
  uint32_t StrtabNameOff = Strtab.size();
  Strtab.append(".strtab");
  Strtab.push_back('\0');
  uint32_t SymtabNameOff = Strtab.size();
  Strtab.append(".symtab");
  Strtab.push_back('\0');

  // Layout:
  //   [ELF Header]              64 bytes
  //   [section data...]         variable
  //   [.strtab data]            variable
  //   [padding to 8-byte align]
  //   [.symtab data]            24 bytes (one null entry)
  //   [padding to 8-byte align]
  //   [Section Header Table]    64 * NumSections bytes

  constexpr uint64_t EhdrSize = sizeof(ELF::Elf64_Ehdr);
  constexpr uint64_t SymEntSize = 24;

  uint64_t Offset = EhdrSize;
  for (auto &E : Entries) {
    E.FileOffset = Offset;
    E.Size = E.Data->totalSize();
    Offset += E.Size;
  }

  uint64_t StrtabOffset = Offset;
  Offset += Strtab.size();

  uint64_t SymtabOffset = alignTo(Offset, 8);
  Offset = SymtabOffset + SymEntSize;

  uint64_t SHTOffset = alignTo(Offset, 8);

  // Section indices: [0]=null, [1..N]=data, [N+1]=strtab, [N+2]=symtab
  uint32_t StrtabIdx = 1 + Entries.size();
  uint32_t SymtabIdx = StrtabIdx + 1;
  uint32_t NumSections = SymtabIdx + 1;

  // --- Write ELF header ---
  ELF::writeHeader(Wr, /*Is64Bit=*/true, ELFOSABI, /*ABIVersion=*/0, ELFMachine,
                   /*EFlags=*/0, SHTOffset, NumSections, StrtabIdx);

  // --- Write section data ---
  for (auto &E : Entries)
    E.Data->writeTo(OS);

  // --- Write .strtab ---
  OS.write(Strtab.data(), Strtab.size());

  // --- Pad + write .symtab (one null symbol entry) ---
  OS.write_zeros(SymtabOffset - (StrtabOffset + Strtab.size()));
  OS.write_zeros(SymEntSize);

  // --- Pad for section header table ---
  uint64_t CurPos = SymtabOffset + SymEntSize;
  OS.write_zeros(SHTOffset - CurPos);

  // [0] ELF::SHT_NULL
  ELF::writeSectionHeader(Wr, true, 0, ELF::SHT_NULL, 0, 0, 0, 0, 0, 0, 0, 0);

  // [1..N] data sections
  for (const auto &E : Entries)
    ELF::writeSectionHeader(Wr, true, E.NameOffset, ELF::SHT_PROGBITS, E.Flags,
                            0, E.FileOffset, E.Size, 0, 0, 1, E.EntSize);

  // [N+1] .strtab
  ELF::writeSectionHeader(Wr, true, StrtabNameOff, ELF::SHT_STRTAB, 0, 0,
                          StrtabOffset, Strtab.size(), 0, 0, 1, 0);

  // [N+2] .symtab
  ELF::writeSectionHeader(Wr, true, SymtabNameOff, ELF::SHT_SYMTAB, 0, 0,
                          SymtabOffset, SymEntSize, StrtabIdx, 1, 8,
                          SymEntSize);

  return Error::success();
}

//===----------------------------------------------------------------------===//
// DWPWriter::writeWASM — produce a minimal WASM object with custom sections.
//===----------------------------------------------------------------------===//

Error DWPWriter::writeWASM(raw_pwrite_stream &OS) {
  // Section name table (same names as ELF but without SHF_EXCLUDE flags).
  static constexpr struct {
    DWPSectionId Id;
    const char *Name;
  } Meta[] = {
      {DS_Loclists, ".debug_loclists.dwo"},
      {DS_Loc, ".debug_loc.dwo"},
      {DS_Abbrev, ".debug_abbrev.dwo"},
      {DS_Line, ".debug_line.dwo"},
      {DS_Rnglists, ".debug_rnglists.dwo"},
      {DS_Macro, ".debug_macro.dwo"},
      {DS_Str, ".debug_str.dwo"},
      {DS_StrOffsets, ".debug_str_offsets.dwo"},
      {DS_Info, ".debug_info.dwo"},
      {DS_Types, ".debug_types.dwo"},
      {DS_TUIndex, ".debug_tu_index"},
      {DS_CUIndex, ".debug_cu_index"},
  };

  // WASM magic and version.
  OS.write("\0asm", 4);
  const uint8_t Version[] = {0x01, 0x00, 0x00, 0x00};
  OS.write(reinterpret_cast<const char *>(Version), 4);

  // Emit each non-empty section as a WASM custom section (id=0).
  for (const auto &M : Meta) {
    SectionData &SD = Sections[M.Id];
    if (SD.empty())
      continue;

    size_t NameLen = strlen(M.Name);
    uint64_t PayloadSize = SD.totalSize();

    // Custom section payload = ULEB128(name_len) + name + data.
    uint8_t NameLenEncoded[10];
    unsigned NameLenSize = encodeULEB128(NameLen, NameLenEncoded);
    uint64_t SectionPayloadSize = NameLenSize + NameLen + PayloadSize;

    // Section header: id byte + ULEB128(section_payload_size).
    OS.write(0x00); // Custom section id
    uint8_t SizeEncoded[10];
    unsigned SizeLen = encodeULEB128(SectionPayloadSize, SizeEncoded);
    OS.write(reinterpret_cast<const char *>(SizeEncoded), SizeLen);

    // Name
    OS.write(reinterpret_cast<const char *>(NameLenEncoded), NameLenSize);
    OS.write(M.Name, NameLen);

    // Data
    SD.writeTo(OS);
  }

  return Error::success();
}

} // namespace llvm
