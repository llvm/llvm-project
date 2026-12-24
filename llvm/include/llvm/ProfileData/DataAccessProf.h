//===- DataAccessProf.h - Data access profile format support ---------*- C++
//-*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file contains support to construct and use data access profiles.
//
// For the original RFC of this pass please see
// https://discourse.llvm.org/t/rfc-profile-guided-static-data-partitioning/83744
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_PROFILEDATA_DATAACCESSPROF_H_
#define LLVM_PROFILEDATA_DATAACCESSPROF_H_

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseMapInfoVariant.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Allocator.h"
#include "llvm/Support/Compiler.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/StringSaver.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace llvm {

class raw_ostream;

namespace memprof {

/// The location of data in the source code. Used by profile lookup API.
struct SourceLocation {
  SourceLocation(StringRef FileNameRef, uint32_t Line)
      : FileName(FileNameRef.str()), Line(Line) {}

  // Empty constructor is used in yaml conversion.
  SourceLocation() = default;
  /// The filename where the data is located.
  std::string FileName;
  /// The line number in the source code.
  uint32_t Line;
};

namespace internal {

// Conceptually similar to SourceLocation except that FileNames are StringRef of
// which strings are owned by `DataAccessProfData`. Used by `DataAccessProfData`
// to represent data locations internally.
struct SourceLocationRef {
  SourceLocationRef(StringRef FileNameRef, uint32_t Line)
      : FileName(FileNameRef), Line(Line) {}
  bool operator==(const SourceLocationRef &Other) const {
    return FileName == Other.FileName && Line == Other.Line;
  }
  // The filename where the data is located.
  StringRef FileName;
  // The line number in the source code.
  uint32_t Line;
};

// The data access profiles for a symbol. Used by `DataAccessProfData`
// to represent records internally.
struct DataAccessProfRecordRef {
  DataAccessProfRecordRef(uint64_t SymbolID, uint64_t AccessCount,
                          bool IsStringLiteral)
      : SymbolID(SymbolID), AccessCount(AccessCount),
        IsStringLiteral(IsStringLiteral) {}

  // Represents a data symbol. The semantic comes in two forms: a symbol index
  // for symbol name if `IsStringLiteral` is false, or the hash of a string
  // content if `IsStringLiteral` is true. For most of the symbolizable static
  // data, the mangled symbol names remain stable relative to the source code
  // and therefore used to identify symbols across binary releases. String
  // literals have unstable name patterns like `.str.N[.llvm.hash]`, so we use
  // the content hash instead. This is a required field.
  uint64_t SymbolID;

  // The access count of symbol. Required.
  uint64_t AccessCount;

  // True iff this is a record for string literal (symbols with name pattern
  // `.str.*` in the symbol table). Required.
  bool IsStringLiteral;

  // The locations of data in the source code. Optional.
  llvm::SmallVector<SourceLocationRef, 0> Locations;
};
} // namespace internal

// SymbolID is either a string representing symbol name if the symbol has
// stable mangled name relative to source code, or a uint64_t representing the
// content hash of a string literal (with unstable name patterns like
// `.str.N[.llvm.hash]`). The StringRef is owned by the class's saver object.
using SymbolHandleRef = std::variant<StringRef, uint64_t>;

// The senamtic is the same as `SymbolHandleRef` above. The strings are owned.
using SymbolHandle = std::variant<std::string, uint64_t>;

/// The data access profiles for a symbol.
struct DataAccessProfRecord {
public:
  DataAccessProfRecord(SymbolHandleRef SymHandleRef, uint64_t AccessCount,
                       ArrayRef<internal::SourceLocationRef> LocRefs)
      : AccessCount(AccessCount) {
    if (std::holds_alternative<StringRef>(SymHandleRef)) {
      SymHandle = std::get<StringRef>(SymHandleRef).str();
    } else
      SymHandle = std::get<uint64_t>(SymHandleRef);

    for (auto Loc : LocRefs)
      Locations.emplace_back(Loc.FileName, Loc.Line);
  }
  // Empty constructor is used in yaml conversion.
  DataAccessProfRecord() = default;
  SymbolHandle SymHandle;
  uint64_t AccessCount = 0;
  // The locations of data in the source code. Optional.
  SmallVector<SourceLocation> Locations;
};

/// YAML representation of DataAccessProfData.
struct YamlDataAccessProfData {
  std::vector<DataAccessProfRecord> Records;
  std::vector<uint64_t> KnownColdStrHashes;
  std::vector<std::string> KnownColdSymbols;

  bool isEmpty() const {
    return Records.empty() && KnownColdStrHashes.empty() &&
           KnownColdSymbols.empty();
  }
};

/// Optional filter applied while deserializing a data access profile on
/// behalf of a single consumer (typically one module being compiled).
///
/// A profile lists every symbol of the profiled binary, which is hundreds of
/// thousands of known-cold names and string-literal hashes, while a consumer
/// only ever asks about the handful of globals it defines. The filter lets the
/// consumer declare up front which keys it may query so that the remaining
/// known-cold entries are not materialized at all. Sampled records (and the
/// symbol table they index into) are always fully deserialized.
///
/// Both callbacks are invoked once per entry during `deserialize` and are not
/// retained afterwards. Returning true for a key the consumer never queries is
/// harmless; returning false for a key it does query makes `isKnownColdSymbol`
/// report a false negative for that key.
struct DataAccessProfFilter {
  /// Returns true if `isKnownColdSymbol` may be queried with this symbol name
  /// (uncanonicalized, exactly as it will be queried).
  function_ref<bool(StringRef)> KeepColdSymbol;
  /// Returns true if `isKnownColdSymbol` may be queried with this string
  /// literal content hash.
  function_ref<bool(uint64_t)> KeepColdHash;
};

/// Encapsulates the data access profile data and the methods to operate on
/// it. This class provides profile look-up, serialization and
/// deserialization.
class DataAccessProfData {
public:
  DataAccessProfData() : Saver(Allocator) {}

  /// Serialize profile data to the output stream.
  /// Storage layout:
  /// - Serialized strings.
  /// - The encoded hashes.
  /// - Records.
  LLVM_ABI Error serialize(raw_ostream &OS) const;

  /// Deserialize this class from the given buffer. If \p Filter is provided,
  /// known-cold symbols and string hashes rejected by it are dropped (see
  /// DataAccessProfFilter); the resulting object is lookup-only and must not
  /// be serialized, merged or converted to YAML.
  LLVM_ABI Error deserialize(const unsigned char *&Ptr,
                             const DataAccessProfFilter *Filter = nullptr);

  /// Convert to a sorted YAML representation.
  LLVM_ABI YamlDataAccessProfData toYaml() const;

  /// Construct a DataAccessProfData instance from its YAML representation.
  LLVM_ABI static Expected<std::unique_ptr<DataAccessProfData>>
  fromYaml(const YamlDataAccessProfData &YamlData);

  /// Returns a profile record for \p SymbolID, or std::nullopt if there
  /// isn't a record. Internally, this function will canonicalize the symbol
  /// name before the lookup.
  LLVM_ABI std::optional<DataAccessProfRecord>
  getProfileRecord(const SymbolHandleRef SymID) const;

  /// Returns true if \p SymID is seen in profiled binaries and cold.
  LLVM_ABI bool isKnownColdSymbol(const SymbolHandleRef SymID) const;

  /// Methods to set symbolized data access profile. Returns error if
  /// duplicated symbol names or content hashes are seen. The user of this
  /// class should aggregate counters that correspond to the same symbol name
  /// or with the same string literal hash before calling 'set*' methods.
  LLVM_ABI Error setDataAccessProfile(SymbolHandleRef SymbolID,
                                      uint64_t AccessCount);
  /// Similar to the method above, for records with \p Locations representing
  /// the `filename:line` where this symbol shows up. Note because of linker's
  /// merge of identical symbols (e.g., unnamed_addr string literals), one
  /// symbol is likely to have multiple locations.
  LLVM_ABI Error setDataAccessProfile(SymbolHandleRef SymbolID,
                                      uint64_t AccessCount,
                                      ArrayRef<SourceLocation> Locations);
  /// Add a symbol that's seen in the profiled binary without samples.
  LLVM_ABI Error addKnownSymbolWithoutSamples(SymbolHandleRef SymbolID);

  /// Merge \p Other into this profile, scaling its counts by \p Weight:
  /// - Sampled counts are combined with saturating multiply-add.
  /// - Matching records union their source locations.
  /// - Sampled entries take precedence over known-cold ones.
  /// - \p Other can be freed afterwards.
  LLVM_ABI void merge(const DataAccessProfData &Other, uint64_t Weight = 1);

  /// The following methods return array reference for various internal data
  /// structures.
  ArrayRef<StringRef> getStrings() const { return Strings; }
  ArrayRef<
      MapVector<SymbolHandleRef, internal::DataAccessProfRecordRef>::value_type>
  getRecords() const {
    return Records.getArrayRef();
  }
  ArrayRef<StringRef> getKnownColdSymbols() const {
    return KnownColdSymbols.getArrayRef();
  }
  ArrayRef<uint64_t> getKnownColdHashes() const {
    return KnownColdHashes.getArrayRef();
  }
  /// Number of known-cold symbols / string hashes in the profile, including
  /// any that were dropped by a deserialization filter.
  size_t getNumKnownColdSymbols() const {
    return KnownColdSymbols.size() + NumFilteredColdSymbols;
  }
  size_t getNumKnownColdHashes() const {
    return KnownColdHashes.size() + NumFilteredColdHashes;
  }
  /// True if this object was deserialized with a filter and therefore only
  /// supports lookups.
  bool isFiltered() const { return Filtered; }
  [[nodiscard]] bool empty() const {
    return Records.empty() && KnownColdSymbols.empty() &&
           KnownColdHashes.empty();
  }

private:
  /// Serialize the symbol strings into the output stream.
  Error serializeSymbolsAndFilenames(raw_ostream &OS) const;

  /// Deserialize the symbol strings from \p Ptr and increment \p Ptr to the
  /// start of the next payload.
  /// If \p SampledStrings is provided, the sampled symbol and file names are
  /// appended to it instead of being recorded in StrToIndexMap.
  Error deserializeSymbolsAndFilenames(
      const unsigned char *&Ptr, const uint64_t NumSampledSymbols,
      const uint64_t NumColdKnownSymbols, const DataAccessProfFilter *Filter,
      SmallVectorImpl<StringRef> *SampledStrings);

  /// Decode the records and increment \p Ptr to the start of the next
  /// payload. \p SampledStrings resolves the symbol and file name indices used
  /// by the records.
  Error deserializeRecords(const unsigned char *&Ptr,
                           ArrayRef<StringRef> SampledStrings);

  /// A helper function to compute a storage index for \p SymbolID.
  uint64_t getEncodedIndex(const SymbolHandleRef SymbolID) const;

  /// If `StrToIndexMap` has an entry keyed by \p Str, returns the entry.
  /// Otherwise, creates an owned copy of \p Str, appends it to `Strings`, adds
  /// a map entry for it, and returns the entry.
  std::pair<StringRef, uint64_t> saveStringToMap(StringRef Str);

  // Keeps owned copies of the input strings.
  // NOTE: Keep `Saver` initialized before other class members that reference
  // its string copies and destructed after they are destructed.
  llvm::BumpPtrAllocator Allocator;
  llvm::UniqueStringSaver Saver;

  // `Records` stores the records.
  MapVector<SymbolHandleRef, internal::DataAccessProfRecordRef> Records;

  // Maps each owned string to its insertion-order index in `Strings` so
  // records can store integer indices instead of raw names. For encoding and
  // decoding correctness, `Strings` preserves insertion order and
  // `StrToIndexMap[Strings[i]] == i`.
  llvm::DenseMap<StringRef, uint64_t> StrToIndexMap;
  llvm::SmallVector<StringRef> Strings;
  // Use SetVector to preserve insertion order during iteration so serialized
  // profiles stay deterministic.
  llvm::SetVector<uint64_t> KnownColdHashes;
  llvm::SetVector<StringRef> KnownColdSymbols;

  // Bookkeeping for filtered deserialization (see DataAccessProfFilter).
  bool Filtered = false;
  size_t NumFilteredColdSymbols = 0;
  size_t NumFilteredColdHashes = 0;
};

} // namespace memprof
} // namespace llvm

#endif // LLVM_PROFILEDATA_DATAACCESSPROF_H_
