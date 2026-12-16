#include "llvm/ProfileData/DataAccessProf.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ProfileData/InstrProf.h"
#include "llvm/Support/Compression.h"
#include "llvm/Support/Endian.h"
#include "llvm/Support/EndianStream.h"
#include "llvm/Support/Errc.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/StringSaver.h"
#include "llvm/Support/raw_ostream.h"

namespace llvm {
namespace memprof {

// If `Map` has an entry keyed by `Str`, returns the entry iterator. Otherwise,
// creates an owned copy of `Str`, adds a map entry for it and returns the
// iterator.
static std::pair<StringRef, uint64_t>
saveStringToMap(DataAccessProfData::StringToIndexMap &Map,
                llvm::UniqueStringSaver &Saver, StringRef Str) {
  auto [Iter, Inserted] = Map.try_emplace(Saver.save(Str), Map.size());
  return *Iter;
}

// Returns the canonical name or error.
static Expected<StringRef> getCanonicalName(StringRef Name) {
  if (Name.empty())
    return make_error<StringError>("Empty symbol name",
                                   llvm::errc::invalid_argument);
  return InstrProfSymtab::getCanonicalName(Name);
}

std::optional<DataAccessProfRecord>
DataAccessProfData::getProfileRecord(const SymbolHandleRef SymbolID) const {
  auto Key = SymbolID;
  if (std::holds_alternative<StringRef>(SymbolID)) {
    auto NameOrErr = getCanonicalName(std::get<StringRef>(SymbolID));
    // If name canonicalization fails, suppress the error inside.
    if (!NameOrErr) {
      assert(
          std::get<StringRef>(SymbolID).empty() &&
          "Name canonicalization only fails when stringified string is empty.");
      return std::nullopt;
    }
    Key = *NameOrErr;
  }

  auto It = Records.find(Key);
  if (It != Records.end()) {
    return DataAccessProfRecord(Key, It->second.AccessCount,
                                It->second.Locations);
  }

  return std::nullopt;
}

bool DataAccessProfData::isKnownColdSymbol(const SymbolHandleRef SymID) const {
  if (std::holds_alternative<uint64_t>(SymID))
    return KnownColdHashes.contains(std::get<uint64_t>(SymID));
  return KnownColdSymbols.contains(std::get<StringRef>(SymID));
}

Error DataAccessProfData::setDataAccessProfile(SymbolHandleRef Symbol,
                                               uint64_t AccessCount) {
  uint64_t RecordID = -1;
  const bool IsStringLiteral = std::holds_alternative<uint64_t>(Symbol);
  SymbolHandleRef Key;
  if (IsStringLiteral) {
    RecordID = std::get<uint64_t>(Symbol);
    Key = RecordID;
  } else {
    auto CanonicalName = getCanonicalName(std::get<StringRef>(Symbol));
    if (!CanonicalName)
      return CanonicalName.takeError();
    std::tie(Key, RecordID) =
        saveStringToMap(StrToIndexMap, Saver, *CanonicalName);
  }

  auto [Iter, Inserted] =
      Records.try_emplace(Key, RecordID, AccessCount, IsStringLiteral);
  if (!Inserted)
    return make_error<StringError>("Duplicate symbol or string literal added. "
                                   "User of DataAccessProfData should "
                                   "aggregate count for the same symbol. ",
                                   llvm::errc::invalid_argument);

  return Error::success();
}

Error DataAccessProfData::setDataAccessProfile(
    SymbolHandleRef SymbolID, uint64_t AccessCount,
    ArrayRef<SourceLocation> Locations) {
  if (Error E = setDataAccessProfile(SymbolID, AccessCount))
    return E;

  auto &Record = Records.back().second;
  for (const auto &Location : Locations)
    Record.Locations.push_back(
        {saveStringToMap(StrToIndexMap, Saver, Location.FileName).first,
         Location.Line});

  return Error::success();
}

Error DataAccessProfData::addKnownSymbolWithoutSamples(
    SymbolHandleRef SymbolID) {
  if (std::holds_alternative<uint64_t>(SymbolID)) {
    KnownColdHashes.insert(std::get<uint64_t>(SymbolID));
    return Error::success();
  }
  auto CanonicalName = getCanonicalName(std::get<StringRef>(SymbolID));
  if (!CanonicalName)
    return CanonicalName.takeError();
  KnownColdSymbols.insert(
      saveStringToMap(StrToIndexMap, Saver, *CanonicalName).first);
  return Error::success();
}

void DataAccessProfData::merge(const DataAccessProfData &Other,
                               uint64_t Weight) {
  assert(!Other.isFiltered() && "Cannot merge a filtered profile");
  for (const auto &[SymHandleRef, RecordRef] : Other.getRecords()) {
    const bool IsStringLiteral = std::holds_alternative<uint64_t>(SymHandleRef);
    uint64_t RecordID;
    SymbolHandleRef Key;
    if (IsStringLiteral) {
      RecordID = std::get<uint64_t>(SymHandleRef);
      Key = RecordID;
      // Other has samples for this string literal, so it is no longer
      // known-cold.
      KnownColdHashes.remove(RecordID);
    } else {
      StringRef CanonicalName = std::get<StringRef>(SymHandleRef);
      std::tie(Key, RecordID) =
          saveStringToMap(StrToIndexMap, Saver, CanonicalName);
      // Other has samples for this symbol, so it is no longer known-cold.
      KnownColdSymbols.remove(CanonicalName);
    }

    [[maybe_unused]] auto [Iter, Inserted] =
        Records.try_emplace(Key, RecordID, 0, IsStringLiteral);
    auto &Record = Iter->second;
    Record.AccessCount = SaturatingMultiplyAdd(RecordRef.AccessCount, Weight,
                                               Record.AccessCount);

    for (const internal::SourceLocationRef &Loc : RecordRef.Locations) {
      internal::SourceLocationRef SavedLoc(
          saveStringToMap(StrToIndexMap, Saver, Loc.FileName).first, Loc.Line);
      if (!llvm::is_contained(Record.Locations, SavedLoc))
        Record.Locations.push_back(SavedLoc);
    }
  }

  for (StringRef ColdSym : Other.getKnownColdSymbols()) {
    if (!Records.contains(ColdSym))
      KnownColdSymbols.insert(
          saveStringToMap(StrToIndexMap, Saver, ColdSym).first);
  }

  for (uint64_t ColdHash : Other.getKnownColdHashes()) {
    if (!Records.contains(ColdHash))
      KnownColdHashes.insert(ColdHash);
  }
}

Error DataAccessProfData::deserialize(const unsigned char *&Ptr,
                                      const DataAccessProfFilter *Filter) {
  Filtered |= Filter != nullptr;
  uint64_t NumSampledSymbols =
      support::endian::readNext<uint64_t, llvm::endianness::little>(Ptr);
  uint64_t NumColdKnownSymbols =
      support::endian::readNext<uint64_t, llvm::endianness::little>(Ptr);
  // With a filter the sampled symbol / file name table is only needed to
  // resolve the indices in the record payload, so keep it as a plain array
  // instead of populating StrToIndexMap.
  SmallVector<StringRef> SampledStrings;
  if (Error E = deserializeSymbolsAndFilenames(
          Ptr, NumSampledSymbols, NumColdKnownSymbols, Filter,
          Filter ? &SampledStrings : nullptr))
    return E;

  uint64_t Num =
      support::endian::readNext<uint64_t, llvm::endianness::little>(Ptr);
  if (!Filter)
    KnownColdHashes.reserve(KnownColdHashes.size() + Num);
  for (uint64_t I = 0; I < Num; ++I) {
    uint64_t Hash =
        support::endian::readNext<uint64_t, llvm::endianness::little>(Ptr);
    if (!Filter || Filter->KeepColdHash(Hash))
      KnownColdHashes.insert(Hash);
    else
      ++NumFilteredColdHashes;
  }

  if (Filter)
    return deserializeRecords(Ptr, SampledStrings);
  return deserializeRecords(
      Ptr, llvm::to_vector(llvm::make_first_range(getStrToIndexMapRef())));
}

Error DataAccessProfData::serializeSymbolsAndFilenames(raw_ostream &OS) const {
  support::endian::Writer LE(OS, llvm::endianness::little);
  LE.write<uint64_t>(StrToIndexMap.size());
  LE.write<uint64_t>(KnownColdSymbols.size());

  std::vector<std::string> Strs;
  Strs.reserve(StrToIndexMap.size() + KnownColdSymbols.size());
  for (const auto &Str : StrToIndexMap)
    Strs.push_back(Str.first.str());
  for (const auto &Str : KnownColdSymbols)
    Strs.push_back(Str.str());

  std::string CompressedStrings;
  if (!Strs.empty())
    if (Error E = collectGlobalObjectNameStrings(
            Strs, compression::zlib::isAvailable(), CompressedStrings))
      return E;
  const uint64_t CompressedStringLen = CompressedStrings.length();
  // Record the length of compressed string.
  LE.write<uint64_t>(CompressedStringLen);
  // Write the chars in compressed strings.
  OS << CompressedStrings;
  // Pad up to a multiple of 8.
  // InstrProfReader could read bytes according to 'CompressedStringLen'.
  const uint64_t PaddedLength = alignTo(CompressedStringLen, 8);
  OS.write_zeros(PaddedLength - CompressedStringLen);
  return Error::success();
}

uint64_t
DataAccessProfData::getEncodedIndex(const SymbolHandleRef SymbolID) const {
  if (std::holds_alternative<uint64_t>(SymbolID))
    return std::get<uint64_t>(SymbolID);

  auto Iter = StrToIndexMap.find(std::get<StringRef>(SymbolID));
  assert(Iter != StrToIndexMap.end() &&
         "String literals not found in StrToIndexMap");
  return Iter->second;
}

Error DataAccessProfData::serialize(raw_ostream &OS) const {
  assert(!isFiltered() && "Cannot serialize a filtered profile");
  if (Error E = serializeSymbolsAndFilenames(OS))
    return E;
  support::endian::Writer LE(OS, llvm::endianness::little);
  LE.write<uint64_t>(KnownColdHashes.size());
  for (const auto &Hash : KnownColdHashes)
    LE.write<uint64_t>(Hash);
  LE.write<uint64_t>(Records.size());
  for (const auto &[Key, Rec] : Records) {
    LE.write<uint64_t>(getEncodedIndex(Rec.SymbolID));
    LE.write<uint8_t>(Rec.IsStringLiteral);
    LE.write<uint64_t>(Rec.AccessCount);
    LE.write<uint64_t>(Rec.Locations.size());
    for (const auto &Loc : Rec.Locations) {
      LE.write<uint64_t>(getEncodedIndex(Loc.FileName));
      LE.write<uint32_t>(Loc.Line);
    }
  }
  return Error::success();
}

YamlDataAccessProfData DataAccessProfData::toYaml() const {
  assert(!isFiltered() && "Cannot convert a filtered profile to YAML");
  YamlDataAccessProfData YamlData;
  YamlData.Records.reserve(Records.size());
  YamlData.KnownColdSymbols.reserve(KnownColdSymbols.size());
  YamlData.KnownColdStrHashes.reserve(KnownColdHashes.size());
  for (const auto &[SymHandleRef, RecordRef] : Records)
    YamlData.Records.emplace_back(SymHandleRef, RecordRef.AccessCount,
                                  RecordRef.Locations);
  for (StringRef ColdSymbol : KnownColdSymbols)
    YamlData.KnownColdSymbols.push_back(ColdSymbol.str());
  for (uint64_t Hash : KnownColdHashes)
    YamlData.KnownColdStrHashes.push_back(Hash);
  llvm::stable_sort(YamlData.Records, [](const DataAccessProfRecord &LHS,
                                         const DataAccessProfRecord &RHS) {
    return LHS.AccessCount > RHS.AccessCount;
  });
  llvm::stable_sort(YamlData.KnownColdSymbols);
  llvm::stable_sort(YamlData.KnownColdStrHashes);
  return YamlData;
}

Expected<std::unique_ptr<DataAccessProfData>>
DataAccessProfData::fromYaml(const YamlDataAccessProfData &YamlData) {
  auto ToSymHandleRef = [](const SymbolHandle &Handle) -> SymbolHandleRef {
    if (std::holds_alternative<std::string>(Handle))
      return StringRef(std::get<std::string>(Handle));
    return std::get<uint64_t>(Handle);
  };

  auto Data = std::make_unique<DataAccessProfData>();
  for (const auto &Record : YamlData.Records)
    if (Error E =
            Data->setDataAccessProfile(ToSymHandleRef(Record.SymHandle),
                                       Record.AccessCount, Record.Locations))
      return std::move(E);

  for (uint64_t Hash : YamlData.KnownColdStrHashes)
    if (Error E = Data->addKnownSymbolWithoutSamples(Hash))
      return std::move(E);

  for (const std::string &Sym : YamlData.KnownColdSymbols)
    if (Error E = Data->addKnownSymbolWithoutSamples(Sym))
      return std::move(E);

  return std::move(Data);
}

Error DataAccessProfData::deserializeSymbolsAndFilenames(
    const unsigned char *&Ptr, const uint64_t NumSampledSymbols,
    const uint64_t NumColdKnownSymbols, const DataAccessProfFilter *Filter,
    SmallVectorImpl<StringRef> *SampledStrings) {
  uint64_t Len =
      support::endian::readNext<uint64_t, llvm::endianness::little>(Ptr);

  // Profiles routinely carry hundreds of thousands of symbol names, so avoid
  // per-name work: size the tables up front (both are insertion-ordered, so
  // their iteration order does not depend on the reserved capacity) and keep
  // the decoded string data in `Allocator` instead of copying every name
  // through the string saver, which would hash and copy each one a second
  // time.
  if (SampledStrings)
    SampledStrings->reserve(NumSampledSymbols);
  else
    StrToIndexMap.reserve(StrToIndexMap.size() + NumSampledSymbols);
  if (!Filter)
    KnownColdSymbols.reserve(KnownColdSymbols.size() + NumColdKnownSymbols);

  // The first NumSampledSymbols strings are symbols with samples, and next
  // NumColdKnownSymbols strings are known cold symbols. Sampled symbols are
  // always kept because records refer to them by index; known-cold symbols
  // are subject to the filter.
  uint64_t StringCnt = 0;
  std::function<Error(StringRef)> addName = [&](StringRef Name) {
    if (StringCnt < NumSampledSymbols) {
      if (SampledStrings)
        SampledStrings->push_back(Name);
      else
        StrToIndexMap.try_emplace(Name, StrToIndexMap.size());
    } else if (!Filter || Filter->KeepColdSymbol(Name))
      KnownColdSymbols.insert(Name);
    else
      ++NumFilteredColdSymbols;
    ++StringCnt;
    return Error::success();
  };
  if (Error E = readAndDecodeStrings(StringRef((const char *)Ptr, Len),
                                     addName, &Allocator))
    return E;

  Ptr += alignTo(Len, 8);
  return Error::success();
}

Error DataAccessProfData::deserializeRecords(const unsigned char *&Ptr,
                                             ArrayRef<StringRef> Strings) {
  uint64_t NumRecords =
      support::endian::readNext<uint64_t, llvm::endianness::little>(Ptr);

  for (uint64_t I = 0; I < NumRecords; ++I) {
    uint64_t ID =
        support::endian::readNext<uint64_t, llvm::endianness::little>(Ptr);

    bool IsStringLiteral =
        support::endian::readNext<uint8_t, llvm::endianness::little>(Ptr);

    uint64_t AccessCount =
        support::endian::readNext<uint64_t, llvm::endianness::little>(Ptr);

    SymbolHandleRef SymbolID;
    if (IsStringLiteral)
      SymbolID = ID;
    else
      SymbolID = Strings[ID];
    if (Error E = setDataAccessProfile(SymbolID, AccessCount))
      return E;

    auto &Record = Records.back().second;

    uint64_t NumLocations =
        support::endian::readNext<uint64_t, llvm::endianness::little>(Ptr);

    Record.Locations.reserve(NumLocations);
    for (uint64_t J = 0; J < NumLocations; ++J) {
      uint64_t FileNameIndex =
          support::endian::readNext<uint64_t, llvm::endianness::little>(Ptr);
      uint32_t Line =
          support::endian::readNext<uint32_t, llvm::endianness::little>(Ptr);
      Record.Locations.push_back({Strings[FileNameIndex], Line});
    }
  }
  return Error::success();
}
} // namespace memprof
} // namespace llvm
