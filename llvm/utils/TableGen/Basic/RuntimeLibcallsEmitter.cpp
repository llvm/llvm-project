//===- RuntimeLibcallEmitter.cpp - Properties from RuntimeLibcalls.td -----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#define DEBUG_TYPE "runtime-libcall-emitter"

#include "AttributeTableEmitter.h"
#include "RuntimeLibcalls.h"

#include "SequenceToOffsetTable.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/ModRef.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/TableGen/CodeGenHelpers.h"
#include "llvm/TableGen/Error.h"
#include "llvm/TableGen/Record.h"
#include "llvm/TableGen/SetTheory.h"
#include "llvm/TableGen/StringToOffsetTable.h"
#include "llvm/TableGen/TableGenBackend.h"

using namespace llvm;

namespace {
// Pair of a RuntimeLibcallAvailability and LibcallCallingConv to use as a map
// key.
struct PredicateWithCC {
  const Record *Availability = nullptr;
  const Record *CallingConv = nullptr;

  PredicateWithCC() = default;
  PredicateWithCC(std::pair<const Record *, const Record *> P)
      : Availability(P.first), CallingConv(P.second) {}

  PredicateWithCC(const Record *P, const Record *C)
      : Availability(P), CallingConv(C) {}
};

inline bool operator==(PredicateWithCC LHS, PredicateWithCC RHS) {
  return LHS.Availability == RHS.Availability &&
         LHS.CallingConv == RHS.CallingConv;
}
} // namespace

namespace {
/// A floating-point libcall family parsed from a RuntimeLibcallFamily record.
struct FPLibcallFamily {
  StringRef Base;
  std::vector<StringRef> Intrinsics;
  std::vector<StringRef> VectorSuffixes;

  explicit FPLibcallFamily(const Record *R)
      : Base(R->getValueAsString("LibcallBase")),
        Intrinsics(R->getValueAsListOfStrings("Intrinsics")),
        VectorSuffixes(R->getValueAsListOfStrings("VectorSuffixes")) {}
};
} // namespace

namespace llvm {
template <> struct DenseMapInfo<PredicateWithCC, void> {
  static unsigned getHashValue(const PredicateWithCC Val) {
    auto Pair = std::make_pair(Val.Availability, Val.CallingConv);
    return DenseMapInfo<
        std::pair<const Record *, const Record *>>::getHashValue(Pair);
  }

  static bool isEqual(PredicateWithCC LHS, PredicateWithCC RHS) {
    return LHS == RHS;
  }
};

class RuntimeLibcallEmitter {
private:
  const RecordKeeper &Records;
  RuntimeLibcalls Libcalls;

  void emitGetRuntimeLibcallEnum(raw_ostream &OS) const;

  // Emit the RTLIB::RuntimeSymbol constants for the symbols which are not
  // emittable, and so have no RTLIB::LibcallImpl.
  void emitRuntimeSymbols(raw_ostream &OS) const;

  void emitNameMatchHashTable(raw_ostream &OS,
                              StringToOffsetTable &OffsetTable) const;

  void emitGetInitRuntimeLibcallNames(raw_ostream &OS) const;
  void emitGetInitRuntimeLibcallSignatures(raw_ostream &OS) const;
  void emitRuntimeLibcallAttributes(raw_ostream &OS) const;
  void emitMaskedVectorLibcallMapping(raw_ostream &OS) const;

  // Emit the sorted per-predicate `setAvailable` tables/loops. The
  // always-available bucket emits at \p BaseIndent; each predicated bucket is
  // wrapped in `if (pred)`. All calls are emitted in member context (no
  // receiver prefix).
  void
  emitPredicateGroups(raw_ostream &OS, const Record *R,
                      DenseMap<PredicateWithCC, LibcallsWithCC> &Pred2Funcs,
                      SetVector<PredicateWithCC> &PredicateSorter,
                      unsigned BaseIndent) const;

  // A LibraryExclusion: the impls dropped from a shared library on triples
  // matching TriplePred.
  struct LibraryExclusion {
    const Record *TriplePred;
    std::vector<const RuntimeLibcallImpl *> Impls;
  };

  // A SystemRuntimeLibrary's default calling convention and default library
  // names.
  struct SystemLibraryDispatch {
    const Record *System;
    StringRef DefaultCC;
    SmallVector<StringRef> Libs;
  };

  // A single LibcallLibrary variant, expanded into its per-predicate impl
  // groups. Unconditional impls are tracked separately for cross-variant
  // deduplication. A variant is Deferred when it re-adds an impl its own
  // consumer excludes; deferred variants are emitted after the
  // LibraryExclusions so the re-add wins over the opt-out.
  struct ExpandedLibrary {
    const Record *Lib;
    DenseMap<PredicateWithCC, LibcallsWithCC> Pred2Funcs;
    SetVector<PredicateWithCC> PredicateSorter;
    SetVector<const RuntimeLibcallImpl *> Unconditional;
    bool Deferred = false;
  };

  // Emit one variant's guarded `setAvailable` block into the enclosing
  // `setAvailableLibFuncs_<name>` function.
  void emitLibraryVariant(raw_ostream &OS, ExpandedLibrary &EL) const;

  // Emit a `setAvailableLibFuncs_<name>` member function for all LibcallLibrary
  // defs sharing \p Name, each gated by its own availability predicate. \p
  // Exclusions are emitted as guarded setUnavailable calls at the end.
  void emitLibraryFunction(raw_ostream &OS, StringRef Name,
                           ArrayRef<const Record *> Libs,
                           ArrayRef<LibraryExclusion> Exclusions) const;

  // Group all LibcallLibrary defs by their shared LibraryName, preserving
  // definition order. Both the member-declaration fragment and the definitions
  // iterate this to stay in lockstep.
  MapVector<StringRef, std::vector<const Record *>>
  collectLibrariesByName() const;

  // Get the sorted, unique list of every defined LibraryName.
  std::vector<StringRef> collectLibraryNames() const;

  void emitRuntimeLibcallsInfoMemberDecls(raw_ostream &OS) const;

  std::vector<SystemLibraryDispatch> collectSystemLibraryDispatch() const;

  void emitLibraryFunctions(raw_ostream &OS) const;

  // Emit getDefaultLibcallCallingConv, getDefaultRuntimeLibraries, and
  // setAvailableLibraryLibcalls, which enables a library by name.
  void emitLibraryByNameSetCalls(raw_ostream &OS,
                                 ArrayRef<SystemLibraryDispatch> Systems) const;

  DenseSet<StringRef> collectLibcallNames() const;

  void checkFPLibcallFamilies(ArrayRef<FPLibcallFamily> Families,
                              const DenseSet<StringRef> &LibcallNames) const;

  void emitFPLibcallSelectorDecls(raw_ostream &OS,
                                  ArrayRef<FPLibcallFamily> Families) const;

  void emitFPLibcallSelectors(raw_ostream &OS,
                              ArrayRef<FPLibcallFamily> Families,
                              const DenseSet<StringRef> &LibcallNames) const;

  void
  emitGetLibcallForIntrinsic(raw_ostream &OS,
                             ArrayRef<FPLibcallFamily> Families,
                             const DenseSet<StringRef> &LibcallNames) const;

public:
  RuntimeLibcallEmitter(const RecordKeeper &R) : Records(R), Libcalls(R) {}

  void run(raw_ostream &OS);
};

} // namespace llvm

// Emit the linker name \p Name as a C++ identifier suffix, replacing characters
// invalid in an identifier (e.g. the '-' in "compiler-rt") with '_'.
static void emitLibFuncSuffix(raw_ostream &OS, StringRef Name) {
  for (char C : Name)
    OS << (isAlnum(C) || C == '_' ? C : '_');
}

static void emitRuntimeLibraryEnumerator(raw_ostream &OS, StringRef Name) {
  OS << "RTLIB::RuntimeLibrary::";
  emitLibFuncSuffix(OS, Name);
}

void RuntimeLibcallEmitter::emitGetRuntimeLibcallEnum(raw_ostream &OS) const {
  IfDefEmitter IfDef(OS, "GET_RUNTIME_LIBCALL_ENUM");

  OS << "namespace llvm {\n"
        "namespace RTLIB {\n"
        "enum Libcall : unsigned short {\n"
        "  UNKNOWN_LIBCALL = 0,\n";

  for (const RuntimeLibcall &LibCall : Libcalls.getRuntimeLibcallDefList()) {
    StringRef Name = LibCall.getName();
    OS << "  " << Name << " = " << LibCall.getEnumVal() << ",\n";
  }

  OS << "};\n"
        "constexpr size_t NumLibcalls = "
     << Libcalls.getRuntimeLibcallDefList().size() + 1
     << ";\n"
        "constexpr size_t NumEmittableLibcalls = "
     << Libcalls.getNumEmittableLibcalls() + 1
     << ";\n\n"
        "enum LibcallImpl : unsigned short {\n"
        "  Unsupported = 0,\n";

  for (const RuntimeLibcallImpl &LibCall : Libcalls.getEmittableImpls()) {
    OS << "  impl_" << LibCall.getName() << " = " << LibCall.getEnumVal()
       << ", // " << LibCall.getLibcallFuncName() << '\n';
  }

  OS << "};\n"
     << "constexpr size_t NumLibcallImpls = "
     << Libcalls.getEmittableImpls().size() + 1
     << ";\n"
        "constexpr size_t NumRuntimeSymbols = "
     << Libcalls.getRuntimeLibcallImplDefList().size() + 1
     << ";\n\n"
        "enum FuncArgTypeID : char {\n"
        "  NoFuncArgType = 0,\n";

  for (const auto *R : Libcalls.getFuncArgTypeList()) {
    if (R->getName() == "NoneType")
      continue;
    OS << "  " << R->getName() << ",\n";
  }

  OS << "};\n\n"
        "enum class RuntimeLibrary : unsigned char {\n"
        "  UnknownLibrary = 0,\n";
  for (StringRef Name : collectLibraryNames()) {
    OS << "  ";
    emitLibFuncSuffix(OS, Name);
    OS << ",\n";
  }

  OS << "};\n"
        "} // End namespace RTLIB\n"
        "} // End namespace llvm\n";
}

// StringMap uses xxh3_64bits, truncated to uint32_t.
static uint64_t hash(StringRef Str) {
  return static_cast<uint32_t>(xxh3_64bits(Str));
}

static void emitHashFunction(raw_ostream &OS) {
  OS << "static inline uint64_t hash(StringRef Str) {\n"
        "  return static_cast<uint32_t>(xxh3_64bits(Str));\n"
        "}\n\n";
}

/// Return the table size, maximum number of collisions for the set of hashes
static std::pair<int, int>
computePerfectHashParameters(ArrayRef<uint64_t> Hashes) {
  // Chosen based on experimentation with llvm/benchmarks/RuntimeLibcalls.cpp
  const int SizeOverhead = 4;

  // Index derived from hash -> number of collisions.
  DenseMap<uint64_t, int> Table;

  unsigned NumHashes = Hashes.size();

  for (int MaxCollisions = 1;; ++MaxCollisions) {
    for (unsigned N = NextPowerOf2(NumHashes - 1); N < SizeOverhead * NumHashes;
         N <<= 1) {
      Table.clear();

      bool NeedResize = false;
      for (uint64_t H : Hashes) {
        uint64_t Idx = H % static_cast<uint64_t>(N);
        if (++Table[Idx] > MaxCollisions) {
          // Need to resize the final table if we increased the collision count.
          NeedResize = true;
          break;
        }
      }

      if (!NeedResize)
        return {N, MaxCollisions};
    }
  }
}

static std::vector<unsigned>
constructPerfectHashTable(ArrayRef<RuntimeLibcallImpl> Keywords,
                          ArrayRef<uint64_t> Hashes,
                          ArrayRef<unsigned> TableValues, int Size,
                          int Collisions, StringToOffsetTable &OffsetTable) {
  std::vector<unsigned> Lookup(Size * Collisions);

  for (auto [HashValue, TableValue] : zip(Hashes, TableValues)) {
    uint64_t Idx = (HashValue % static_cast<uint64_t>(Size)) *
                   static_cast<uint64_t>(Collisions);

    bool Found = false;
    for (int J = 0; J < Collisions; ++J) {
      unsigned &Entry = Lookup[Idx + J];
      if (Entry == 0) {
        Entry = TableValue;
        Found = true;
        break;
      }
    }

    if (!Found)
      reportFatalInternalError("failure to hash");
  }

  return Lookup;
}

void RuntimeLibcallEmitter::emitRuntimeSymbols(raw_ostream &OS) const {
  IfDefEmitter IfDef(OS, "GET_RUNTIME_SYMBOLS");

  for (const RuntimeLibcallImpl &Impl :
       Libcalls.getRuntimeLibcallImplDefList().drop_front(
           Libcalls.getEmittableImpls().size())) {
    OS << "inline constexpr RuntimeSymbol sym_" << Impl.getName()
       << " = RuntimeSymbol::fromIndex(" << Impl.getEnumVal() << "); // "
       << Impl.getLibcallFuncName() << '\n';
  }
}

/// Generate hash table based lookup by name.
void RuntimeLibcallEmitter::emitNameMatchHashTable(
    raw_ostream &OS, StringToOffsetTable &OffsetTable) const {
  ArrayRef<RuntimeLibcallImpl> RuntimeLibcallImplDefList =
      Libcalls.getRuntimeLibcallImplDefList();
  std::vector<uint64_t> Hashes(RuntimeLibcallImplDefList.size());
  std::vector<unsigned> TableValues(RuntimeLibcallImplDefList.size());
  DenseSet<StringRef> SeenFuncNames;

  size_t MaxFuncNameSize = 0;
  size_t Index = 0;

  for (const RuntimeLibcallImpl &LibCallImpl : RuntimeLibcallImplDefList) {
    StringRef ImplName = LibCallImpl.getLibcallFuncName();
    if (SeenFuncNames.insert(ImplName).second) {
      MaxFuncNameSize = std::max(MaxFuncNameSize, ImplName.size());
      TableValues[Index] = LibCallImpl.getEnumVal();
      Hashes[Index++] = hash(ImplName);
    }
  }

  // Trim excess elements from non-unique entries.
  Hashes.resize(SeenFuncNames.size());
  TableValues.resize(SeenFuncNames.size());

  LLVM_DEBUG({
    for (const RuntimeLibcallImpl &LibCallImpl : RuntimeLibcallImplDefList) {
      StringRef ImplName = LibCallImpl.getLibcallFuncName();
      if (ImplName.size() == MaxFuncNameSize) {
        dbgs() << "Maximum runtime libcall name size: " << ImplName << '('
               << MaxFuncNameSize << ")\n";
      }
    }
  });

  // Early exiting on the symbol name provides a significant speedup in the miss
  // case on the set of symbols in a clang binary. Emit this as an inlinable
  // precondition in the header.
  //
  // The empty check is also used to get sensible behavior on anonymous
  // functions.
  //
  // TODO: It may make more sense to split the search by string size more. There
  // are a few outliers, most call names are small.
  {
    IfDefEmitter IfDef(OS, "GET_LOOKUP_LIBCALL_IMPL_NAME_BODY");

    OS << "  size_t Size = Name.size();\n"
          "  if (Size == 0 || Size > "
       << MaxFuncNameSize
       << ")\n"
          "    return enum_seq(RTLIB::Unsupported, RTLIB::Unsupported);\n"
          " return lookupLibcallImplNameImpl(Name);\n";
  }

  {
    IfDefEmitter IfDef(OS, "GET_LOOKUP_SYMBOL_NAME_BODY");

    OS << "  size_t Size = Name.size();\n"
          "  if (Size == 0 || Size > "
       << MaxFuncNameSize
       << ")\n"
          "    return RTLIB::runtime_symbols(0, 0);\n"
          " return lookupSymbolNameImpl(Name);\n";
  }

  auto [Size, Collisions] = computePerfectHashParameters(Hashes);
  std::vector<unsigned> Lookup =
      constructPerfectHashTable(RuntimeLibcallImplDefList, Hashes, TableValues,
                                Size, Collisions, OffsetTable);

  LLVM_DEBUG(dbgs() << "Runtime libcall perfect hashing parameters: Size = "
                    << Size << ", maximum collisions = " << Collisions << '\n');

  IfDefEmitter IfDef(OS, "DEFINE_GET_LOOKUP_LIBCALL_IMPL_NAME");
  emitHashFunction(OS);

  OS << "LLVM_ATTRIBUTE_ALWAYS_INLINE\n"
        "RTLIB::RuntimeSymbolRange RTLIB::RuntimeLibcallsInfo::"
        "lookupSymbolRange(StringRef Name) {\n";

  // Emit the symbol indexes
  OS << "  static constexpr uint16_t HashTableNameToEnum[" << Lookup.size()
     << "] = {\n";

  for (unsigned TableVal : Lookup)
    OS << "    " << TableVal << ",\n";

  OS << "  };\n\n";

  OS << "  unsigned Idx = (hash(Name) % " << Size << ") * " << Collisions
     << ";\n\n"
        "  for (int I = 0; I != "
     << Collisions << R"(; ++I) {
    const uint16_t Entry = HashTableNameToEnum[Idx + I];
    const uint16_t StrOffset = RuntimeLibcallNameOffsetTable[Entry];
    const uint8_t StrSize = RuntimeLibcallNameSizeTable[Entry];
    StringRef Str(
      &RTLIB::RuntimeLibcallsInfo::RuntimeLibcallImplNameTableStorage[StrOffset],
      StrSize);
    if (Str == Name)
      return libcallImplNameHit(Entry, StrOffset);
  }

  return RTLIB::runtime_symbols(0, 0);
}
)";
}

void RuntimeLibcallEmitter::emitGetInitRuntimeLibcallNames(
    raw_ostream &OS) const {
  // Emit the implementation names
  StringToOffsetTable Table(/*AppendZero=*/true,
                            "RTLIB::RuntimeLibcallsInfo::");

  {
    IfDefEmitter IfDef(OS, "GET_INIT_RUNTIME_LIBCALL_NAMES");

    for (const RuntimeLibcallImpl &LibCallImpl :
         Libcalls.getRuntimeLibcallImplDefList())
      Table.GetOrAddStringOffset(LibCallImpl.getLibcallFuncName());

    Table.EmitStringTableDef(OS, "RuntimeLibcallImplNameTable");
    OS << R"(
const uint16_t RTLIB::RuntimeLibcallsInfo::RuntimeLibcallNameOffsetTable[] = {
)";

    OS << formatv("  {}, // {}\n", Table.GetStringOffset(""),
                  ""); // Unsupported entry
    for (const RuntimeLibcallImpl &LibCallImpl :
         Libcalls.getRuntimeLibcallImplDefList()) {
      StringRef ImplName = LibCallImpl.getLibcallFuncName();
      OS << formatv("  {}, // {}\n", Table.GetStringOffset(ImplName), ImplName);
    }
    OS << "};\n";

    OS << R"(
const uint8_t RTLIB::RuntimeLibcallsInfo::RuntimeLibcallNameSizeTable[] = {
)";

    OS << "  0,\n";
    for (const RuntimeLibcallImpl &LibCallImpl :
         Libcalls.getRuntimeLibcallImplDefList())
      OS << "  " << LibCallImpl.getLibcallFuncName().size() << ",\n";
    OS << "};\n\n";

    // Emit the reverse mapping from implementation libraries to RTLIB::Libcall
    OS << "const RTLIB::Libcall llvm::RTLIB::RuntimeLibcallsInfo::"
          "ImplToLibcall[RTLIB::NumRuntimeSymbols] = {\n"
          "  RTLIB::UNKNOWN_LIBCALL, // RTLIB::Unsupported\n";

    for (const RuntimeLibcallImpl &LibCallImpl :
         Libcalls.getRuntimeLibcallImplDefList()) {
      OS << "  ";
      if (const RuntimeLibcall *Provides = LibCallImpl.getProvides())
        Provides->emitEnumEntry(OS);
      else
        OS << "RTLIB::UNKNOWN_LIBCALL";
      OS << ", // ";
      LibCallImpl.emitEnumEntry(OS);
      OS << '\n';
    }

    OS << "};\n\n";

    OS << "RTLIB::Libcall llvm::RTLIB::RuntimeLibcallsInfo::"
          "getLibcallFromImpl(RTLIB::RuntimeSymbol Impl) const {\n"
          "  switch (Impl) {\n";
    for (const RuntimeLibcallImpl &LibCallImpl :
         Libcalls.getRuntimeLibcallImplDefList()) {
      if (!LibCallImpl.isLongDouble())
        continue;

      OS << "  case ";
      LibCallImpl.emitEnumEntry(OS);
      OS << ":\n    return selectLongDoubleLibcall(";
      LibCallImpl.getProvidesF80()->emitEnumEntry(OS);
      OS << ", ";
      LibCallImpl.getProvidesF128()->emitEnumEntry(OS);
      OS << ", ";
      LibCallImpl.getProvidesPPCF128()->emitEnumEntry(OS);
      OS << ");\n";
    }

    OS << "  default:\n"
          "    return ImplToLibcall[Impl];\n"
          "  }\n"
          "}\n\n";
  }

  emitNameMatchHashTable(OS, Table);
}

using Signature = std::vector<StringRef>;

static Signature getSignature(const Record *R) {
  const auto *Tys = R->getValueAsListInit("ArgumentTypes");
  Signature Sig;
  Sig.reserve(Tys->size() + 1);
  const Record *RetType = R->getValueAsOptionalDef("ReturnType");
  if (RetType && RetType->getName() != "NoneType")
    Sig.push_back(RetType->getName());
  for (unsigned I = 0, E = Tys->size(); I < E; ++I)
    Sig.push_back(Tys->getElementAsRecord(I)->getName());
  return Sig;
}

void RuntimeLibcallEmitter::emitGetInitRuntimeLibcallSignatures(
    raw_ostream &OS) const {
  SequenceToOffsetTable<Signature> SignatureTable("NoFuncArgType");

  const Signature NoSignature;
  SignatureTable.add(NoSignature);
  for (const RuntimeLibcallImpl &LibCallImpl :
       Libcalls.getRuntimeLibcallImplDefList())
    SignatureTable.add(getSignature(LibCallImpl.getDef()));
  SignatureTable.layout();

  IfDefEmitter IfDef(OS, "GET_INIT_RUNTIME_LIBCALL_SIGNATURES");

  OS << R"(
const FuncArgTypeID RTLIB::RuntimeLibcallsInfo::SignatureTable[] = {
)";
  SignatureTable.emit(OS, [](raw_ostream &OS, StringRef E) { OS << E; });
  OS << "};\n";

  OS << R"(
const uint16_t RTLIB::RuntimeLibcallsInfo::SignatureOffset[] = {
)";
  OS << formatv("  {}, // RTLIB::Unsupported\n",
                SignatureTable.get(NoSignature));
  for (const RuntimeLibcallImpl &LibCallImpl :
       Libcalls.getRuntimeLibcallImplDefList()) {
    OS << formatv("  {}, // ",
                  SignatureTable.get(getSignature(LibCallImpl.getDef())));
    LibCallImpl.emitEnumEntry(OS);
    OS << '\n';
  }

  OS << "};\n";

  OS << "\nstatic ArrayRef<RTLIB::FuncArgTypeID>\n"
        "getStructElementTypes(RTLIB::FuncArgTypeID ID) {\n"
        "  switch (ID) {\n";

  for (const Record *R : Libcalls.getFuncArgTypeList()) {
    if (!R->isSubClassOf("StructFuncArgType"))
      continue;

    OS << "  case RTLIB::" << R->getName() << ": {\n"
       << "    static constexpr RTLIB::FuncArgTypeID Elts[] = {";

    ListSeparator LS;
    for (const Record *Elt : R->getValueAsListOfDefs("ElementTypes"))
      OS << LS << "RTLIB::" << Elt->getName();

    OS << "};\n"
          "    return Elts;\n"
          "  }\n";
  }

  OS << "  default:\n"
        "    return {};\n"
        "  }\n"
        "}\n";

  OS << "\nstatic bool isInRegStruct(RTLIB::FuncArgTypeID ID) {\n"
        "  switch (ID) {\n";

  bool HasInRegStruct = false;
  for (const Record *R : Libcalls.getFuncArgTypeList()) {
    if (R->isSubClassOf("StructFuncArgType") && R->getValueAsBit("InReg")) {
      OS << "  case RTLIB::" << R->getName() << ":\n";
      HasInRegStruct = true;
    }
  }

  if (HasInRegStruct)
    OS << "    return true;\n";

  OS << "  default:\n"
        "    return false;\n"
        "  }\n"
        "}\n";
}

using AttrExprs = std::vector<std::string>;
using ArgAttrEntry = std::tuple<unsigned, unsigned, StringRef, bool>;

static AttrExprs getAttrExprs(const Record *R, const ListInit *L,
                              StringRef Kind) {
  const Record *KindDef = R->getRecords().getDef(Kind);
  AttrExprs Exprs;
  for (const Init *I : L->getElements()) {
    const Record *A = cast<DefInit>(I)->getDef();
    if (!is_contained(A->getValueAsListOfDefs("Properties"), KindDef))
      PrintFatalError(R, "'" + A->getName() + "' is not a valid " + Kind);

    if (A->isSubClassOf("ValueAttr")) {
      Exprs.push_back(A->getValueAsString("Expr").str());
    } else if (A->isSubClassOf("EnumAttr")) {
      Exprs.push_back(
          formatv("Attribute::get(C, Attribute::{})", A->getName()).str());
    } else {
      PrintFatalError(R, "'" + A->getName() +
                             "' requires a value; use a ValueAttr");
    }
  }

  sort(Exprs);
  return Exprs;
}

static ModRefInfo getModRefInfo(const Record *R, StringRef Field) {
  StringRef Name = R->getValueAsDef(Field)->getName();
  return StringSwitch<ModRefInfo>(Name)
      .Case("NoModRef", ModRefInfo::NoModRef)
      .Case("Ref", ModRefInfo::Ref)
      .Case("Mod", ModRefInfo::Mod)
      .Case("ModRef", ModRefInfo::ModRef);
}

static std::optional<uint32_t> getMemoryEffects(const Record *R,
                                                bool MathErrno) {
  const Record *Memory = R->getValueAsDef("Memory");
  static constexpr std::pair<IRMemLocation, StringRef> Locations[] = {
      {IRMemLocation::ArgMem, "ArgMem"},
      {IRMemLocation::InaccessibleMem, "InaccessibleMem"},
      {IRMemLocation::ErrnoMem, "ErrnoMem"},
      {IRMemLocation::Other, "Other"},
      {IRMemLocation::TargetMem0, "TargetMem0"},
      {IRMemLocation::TargetMem1, "TargetMem1"},
  };

  MemoryEffects ME = MemoryEffects::none();
  for (auto [Loc, Field] : Locations)
    ME = ME.getWithModRef(Loc, getModRefInfo(Memory, Field));
  if (MathErrno && R->getValueAsBit("MathErrno"))
    ME |= MemoryEffects::errnoMemOnly(ModRefInfo::Mod);
  if (ME == MemoryEffects::unknown())
    return std::nullopt;
  return ME.toIntValue();
}

static StringRef getMinimalUIntType(size_t MaxValue) {
  if (MaxValue <= std::numeric_limits<uint8_t>::max())
    return "uint8_t";
  if (MaxValue <= std::numeric_limits<uint16_t>::max())
    return "uint16_t";
  return "uint32_t";
}

namespace {
struct FnAttrSet {
  AttrExprs Attrs;
  std::optional<uint32_t> Memory;

  bool operator<(const FnAttrSet &RHS) const {
    return std::tie(Attrs, Memory) < std::tie(RHS.Attrs, RHS.Memory);
  }

  bool empty() const { return Attrs.empty() && !Memory; }
};
} // namespace

static void printAttributes(raw_ostream &OS, const AttrExprs &Exprs) {
  for (StringRef Expr : Exprs)
    OS.indent(6) << Expr << ",\n";
}

static void printFnAttributes(raw_ostream &OS, const FnAttrSet &FnAttrs) {
  printAttributes(OS, FnAttrs.Attrs);
  if (FnAttrs.Memory) {
    OS.indent(6) << formatv("Attribute::getWithMemoryEffects(C, "
                            "MemoryEffects::createFromIntValue({})),\n",
                            *FnAttrs.Memory);
  }
}

void RuntimeLibcallEmitter::emitRuntimeLibcallAttributes(
    raw_ostream &OS) const {
  AttributeSetTable<FnAttrSet> FnAttrSets;
  AttributeSetTable<AttrExprs> ArgAttrSets;
  AttributeSequenceTable<ArgAttrEntry> ArgAttrSeqs;
  std::vector<std::tuple<unsigned, unsigned, unsigned, unsigned>> ImplAttrIDs;

  FnAttrSets.add({});
  ArgAttrSets.add({});
  ArgAttrSeqs.add({});

  for (const RuntimeLibcallImpl &LibCallImpl :
       Libcalls.getRuntimeLibcallImplDefList()) {
    const Record *R = LibCallImpl.getDef();
    std::vector<const Record *> ArgTypes =
        R->getValueAsListOfDefs("ArgumentTypes");
    const ListInit *ParamAttrs = R->getValueAsListInit("ParamAttrs");
    std::vector<const Record *> ParamPointeeTypes =
        R->getValueAsListOfDefs("ParamPointeeTypes");
    bool AlignToElement = R->getValueAsBit("AlignPointeesToElementType");

    if (ParamAttrs->size() > ArgTypes.size()) {
      PrintFatalError(R, "ParamAttrs has " + Twine(ParamAttrs->size()) +
                             " entries but the function has " +
                             Twine(ArgTypes.size()) + " arguments");
    }

    if (ParamPointeeTypes.size() > ArgTypes.size()) {
      PrintFatalError(R, "ParamPointeeTypes has " +
                             Twine(ParamPointeeTypes.size()) +
                             " entries but the function has " +
                             Twine(ArgTypes.size()) + " arguments");
    }

    AttrExprs FnAttrExprs =
        getAttrExprs(R, R->getValueAsListInit("FnAttrs"), "FnAttr");
    unsigned FnAttrSetID =
        FnAttrSets.add({FnAttrExprs, getMemoryEffects(R, /*MathErrno=*/true)});
    unsigned NoMathErrnoFnAttrSetID =
        FnAttrSets.add({FnAttrExprs, getMemoryEffects(R, /*MathErrno=*/false)});
    unsigned RetAttrSetID = ArgAttrSets.add(
        getAttrExprs(R, R->getValueAsListInit("RetAttrs"), "RetAttr"));

    AttributeSequenceTable<ArgAttrEntry>::Sequence ArgAttrSeq;
    for (unsigned ArgNo = 0, E = ArgTypes.size(); ArgNo != E; ++ArgNo) {
      AttrExprs Attrs;
      if (ArgNo < ParamAttrs->size()) {
        Attrs = getAttrExprs(R, cast<ListInit>(ParamAttrs->getElement(ArgNo)),
                             "ParamAttr");
      }

      StringRef PointeeType;
      if (ArgNo < ParamPointeeTypes.size() &&
          ParamPointeeTypes[ArgNo]->getName() != "NoneType") {
        if (ArgTypes[ArgNo]->getName() != "Ptr") {
          PrintFatalError(R,
                          "ParamPointeeTypes entry for non-pointer argument " +
                              Twine(ArgNo));
        }

        PointeeType = ParamPointeeTypes[ArgNo]->getName();
      }

      if (Attrs.empty() && PointeeType.empty())
        continue;

      ArgAttrSeq.emplace_back(ArgNo, ArgAttrSets.add(std::move(Attrs)),
                              PointeeType,
                              !PointeeType.empty() && AlignToElement);
    }

    ImplAttrIDs.emplace_back(FnAttrSetID, NoMathErrnoFnAttrSetID, RetAttrSetID,
                             ArgAttrSeqs.add(std::move(ArgAttrSeq)));
  }

  ArgAttrSeqs.layout();

  IfDefEmitter IfDef(OS, "GET_RUNTIME_LIBCALL_ATTRIBUTES");

  OS << "static AttributeSet getLibcallFnAttributeSet(LLVMContext &C, "
        "unsigned ID) {\n"
        "  switch (ID) {\n"
        "  default:\n"
        "    llvm_unreachable(\"invalid libcall attribute set\");";
  FnAttrSets.emitCases(OS, printFnAttributes);
  OS << "\n  }\n"
        "}\n\n";

  OS << "static AttributeSet getLibcallArgAttributeSet(LLVMContext &C, "
        "unsigned ID) {\n"
        "  switch (ID) {\n"
        "  default:\n"
        "    llvm_unreachable(\"invalid libcall attribute set\");";
  ArgAttrSets.emitCases(OS, printAttributes);
  OS << "\n  }\n"
        "}\n\n";

  OS << "namespace {\n"
        "struct LibcallArgAttrs {\n"
        "  uint8_t ArgNo;\n"
     << "  " << getMinimalUIntType(ArgAttrSets.size()) << " AttrSetID;\n"
     << "  RTLIB::FuncArgTypeID PointeeType;\n"
        "  bool AlignToElement;\n"
        "};\n"
        "} // namespace\n\n"
        "static constexpr LibcallArgAttrs LibcallArgAttrTable[] = {\n";
  ArgAttrSeqs.emitEntries(OS, [](raw_ostream &OS, ArgAttrEntry Entry) {
    auto [ArgNo, SetID, PointeeType, AlignToElement] = Entry;
    OS << formatv("{{{}, {}, RTLIB::{}, {}}", ArgNo, SetID,
                  PointeeType.empty() ? "NoFuncArgType" : PointeeType,
                  AlignToElement);
  });
  OS << "};\n\n";

  OS << "static constexpr struct {\n"
     << "  " << getMinimalUIntType(ArgAttrSeqs.size()) << " Start;\n"
     << "  uint8_t Size;\n"
        "} LibcallArgAttrSeqs[] = {\n";
  ArgAttrSeqs.emitInfo(OS);
  OS << "};\n\n";

  OS << "static constexpr struct {\n"
     << "  " << getMinimalUIntType(FnAttrSets.size()) << " FnAttrSetID;\n"
     << "  " << getMinimalUIntType(FnAttrSets.size())
     << " NoMathErrnoFnAttrSetID;\n"
     << "  " << getMinimalUIntType(ArgAttrSets.size()) << " RetAttrSetID;\n"
     << "  " << getMinimalUIntType(ArgAttrSeqs.numSequences())
     << " ArgAttrSeqID;\n"
     << "} LibcallImplAttrIDs[] = {\n"
        "  {0, 0, 0, 0}, // RTLIB::Unsupported\n";
  for (auto [LibCallImpl, IDs] :
       zip_equal(Libcalls.getRuntimeLibcallImplDefList(), ImplAttrIDs)) {
    auto [FnAttrSetID, NoMathErrnoFnAttrSetID, RetAttrSetID, ArgAttrSeqID] =
        IDs;
    OS << formatv("  {{{}, {}, {}, {}}, // ", FnAttrSetID,
                  NoMathErrnoFnAttrSetID, RetAttrSetID, ArgAttrSeqID);
    LibCallImpl.emitEnumEntry(OS);
    OS << '\n';
  }

  OS << "};\n\n";

  OS << "static AttributeSet getLibcallImplFnAttributes(LLVMContext &C,\n"
        "    RTLIB::RuntimeSymbol Impl, bool MathErrno) {\n"
        "  return getLibcallFnAttributeSet(C, MathErrno\n"
        "      ? LibcallImplAttrIDs[Impl].FnAttrSetID\n"
        "      : LibcallImplAttrIDs[Impl].NoMathErrnoFnAttrSetID);\n"
        "}\n\n"
        "static AttributeSet getLibcallImplRetAttributes(LLVMContext &C,\n"
        "    RTLIB::RuntimeSymbol Impl) {\n"
        "  return getLibcallArgAttributeSet(C, "
        "LibcallImplAttrIDs[Impl].RetAttrSetID);\n"
        "}\n\n"
        "static ArrayRef<LibcallArgAttrs>\n"
        "getLibcallImplArgAttributes(RTLIB::RuntimeSymbol Impl) {\n"
        "  auto [Start, Size] =\n"
        "      LibcallArgAttrSeqs[LibcallImplAttrIDs[Impl].ArgAttrSeqID];\n"
        "  return ArrayRef(LibcallArgAttrTable).slice(Start, Size);\n"
        "}\n";
}

static void emitMaskedVectorLibcallSwitch(
    raw_ostream &OS, StringRef FuncName, bool ToUnmasked,
    ArrayRef<std::pair<const RuntimeLibcall *, const RuntimeLibcall *>>
        MaskedToUnmasked) {
  OS << "RTLIB::Libcall RTLIB::RuntimeLibcallsInfo::" << FuncName
     << "(RTLIB::Libcall LC) {\n"
        "  switch (LC) {\n";
  for (auto [Masked, Unmasked] : MaskedToUnmasked) {
    OS << "  case ";
    if (ToUnmasked) {
      Masked->emitEnumEntry(OS);
      OS << ":\n    return ";
      Unmasked->emitEnumEntry(OS);
    } else {
      Unmasked->emitEnumEntry(OS);
      OS << ":\n    return ";
      Masked->emitEnumEntry(OS);
    }

    OS << ";\n";
  }

  OS << "  default:\n"
        "    return RTLIB::UNKNOWN_LIBCALL;\n"
        "  }\n"
        "}\n";
}

void RuntimeLibcallEmitter::emitMaskedVectorLibcallMapping(
    raw_ostream &OS) const {
  IfDefEmitter IfDef(OS, "GET_RUNTIME_LIBCALL_MASKED_VECTOR_LIBCALL_MAPPING");

  SmallVector<std::pair<const RuntimeLibcall *, const RuntimeLibcall *>, 0>
      MaskedToUnmasked;
  for (const RuntimeLibcall &LC : Libcalls.getRuntimeLibcallDefList()) {
    const Record *Def = LC.getDef();
    if (Def->isSubClassOf("MaskedRuntimeLibcall")) {
      MaskedToUnmasked.emplace_back(
          &LC, Libcalls.getRuntimeLibcall(Def->getValueAsDef("Unmasked")));
    }
  }

  emitMaskedVectorLibcallSwitch(OS, "getUnmaskedVectorLibcall",
                                /*ToUnmasked=*/true, MaskedToUnmasked);
  OS << '\n';
  emitMaskedVectorLibcallSwitch(OS, "getMaskedVectorLibcall",
                                /*ToUnmasked=*/false, MaskedToUnmasked);
}

/// Emit a table of \p Funcs with elements of type RTLIB::\p TypeName, and the
/// loop which makes each of them available.
static void emitAvailableTable(raw_ostream &OS,
                               ArrayRef<const RuntimeLibcallImpl *> Funcs,
                               StringRef TypeName, StringRef TableNamePrefix,
                               const AvailabilityPredicate &SubsetPredicate,
                               const Record *CallingConv,
                               unsigned IndentDepth) {
  if (Funcs.empty())
    return;

  std::string TableName = TableNamePrefix.str();
  raw_string_ostream TableNameOS(TableName);
  SubsetPredicate.emitTableVariableNameSuffix(TableNameOS);
  if (CallingConv)
    TableNameOS << '_' << CallingConv->getName();

  OS << indent(IndentDepth + 2) << "static const RTLIB::" << TypeName << ' '
     << TableName << "[] = {\n";
  for (const RuntimeLibcallImpl *LibCallImpl : Funcs) {
    OS << indent(IndentDepth + 6);
    LibCallImpl->emitEnumEntry(OS);
    OS << ", // " << LibCallImpl->getLibcallFuncName() << '\n';
  }

  OS << indent(IndentDepth + 2) << "};\n\n"
     << indent(IndentDepth + 2) << "for (const RTLIB::" << TypeName
     << " Impl : " << TableName << ") {\n"
     << indent(IndentDepth + 4) << "setAvailable(Impl);\n";

  if (CallingConv) {
    StringRef CCEnum = CallingConv->getValueAsString("CallingConv");
    OS << indent(IndentDepth + 4) << "setLibcallImplCallingConv(Impl, "
       << CCEnum << ");\n";
  }

  OS << indent(IndentDepth + 2) << "}\n";
  OS << '\n';
}

void RuntimeLibcallEmitter::emitPredicateGroups(
    raw_ostream &OS, const Record *R,
    DenseMap<PredicateWithCC, LibcallsWithCC> &Pred2Funcs,
    SetVector<PredicateWithCC> &PredicateSorter, unsigned BaseIndent) const {
  SmallVector<PredicateWithCC, 0> SortedPredicates =
      PredicateSorter.takeVector();

  llvm::sort(SortedPredicates, [](PredicateWithCC A, PredicateWithCC B) {
    StringRef AName = A.Availability ? A.Availability->getName() : "";
    StringRef BName = B.Availability ? B.Availability->getName() : "";
    if (AName != BName)
      return AName < BName;
    // Break name ties on the calling convention for a deterministic order.
    StringRef ACC = A.CallingConv ? A.CallingConv->getName() : "";
    StringRef BCC = B.CallingConv ? B.CallingConv->getName() : "";
    return ACC < BCC;
  });

  for (PredicateWithCC Entry : SortedPredicates) {
    AvailabilityPredicate SubsetPredicate(Entry.Availability);
    unsigned IndentDepth = BaseIndent;

    auto It = Pred2Funcs.find(Entry);
    if (It == Pred2Funcs.end())
      continue;

    // Shared-core deduplication can empty a bucket.
    if (It->second.LibcallImpls.empty())
      continue;

    if (!SubsetPredicate.isAlwaysAvailable()) {
      IndentDepth = BaseIndent + 2;

      OS << indent(IndentDepth);
      SubsetPredicate.emitIf(OS);
    }

    LibcallsWithCC &FuncsWithCC = It->second;

    std::vector<const RuntimeLibcallImpl *> &Funcs = FuncsWithCC.LibcallImpls;

    // Records which impls are available, not which is selected, so a libcall
    // may have more than one. Order is irrelevant (each entry is a setAvailable
    // call); sort by the impl enum for a deterministic order.
    llvm::sort(Funcs,
               [](const RuntimeLibcallImpl *A, const RuntimeLibcallImpl *B) {
                 return A->getEnumVal() < B->getEnumVal();
               });

    // Only the emittable implementations are RTLIB::LibcallImpls; the rest
    // are listed as RTLIB::RuntimeSymbols.
    ArrayRef<const RuntimeLibcallImpl *> AllFuncs = Funcs;
    const RuntimeLibcallImpl *const *FirstOther =
        llvm::partition_point(AllFuncs, [](const RuntimeLibcallImpl *Impl) {
          return Impl->isEmittable();
        });
    size_t NumEmittable = FirstOther - AllFuncs.begin();

    emitAvailableTable(OS, AllFuncs.take_front(NumEmittable), "LibcallImpl",
                       "LibraryCalls", SubsetPredicate, FuncsWithCC.CallingConv,
                       IndentDepth);
    emitAvailableTable(OS, AllFuncs.drop_front(NumEmittable), "RuntimeSymbol",
                       "LibrarySymbols", SubsetPredicate,
                       FuncsWithCC.CallingConv, IndentDepth);

    if (!SubsetPredicate.isAlwaysAvailable()) {
      OS << indent(IndentDepth);
      SubsetPredicate.emitEndIf(OS);
      OS << '\n';
    }
  }
}

void RuntimeLibcallEmitter::emitLibraryVariant(raw_ostream &OS,
                                               ExpandedLibrary &EL) const {
  AvailabilityPredicate LibPred(EL.Lib->getValueAsDef("Pred"));

  if (!LibPred.isAlwaysAvailable()) {
    OS << indent(2);
    LibPred.emitIf(OS);
  } else {
    // Own block scope so per-variant `LibraryCalls` tables do not collide.
    OS << indent(2) << "{\n";
  }

  emitPredicateGroups(OS, EL.Lib, EL.Pred2Funcs, EL.PredicateSorter,
                      /*BaseIndent=*/2);

  if (!LibPred.isAlwaysAvailable()) {
    OS << indent(2);
    LibPred.emitEndIf(OS);
  } else {
    OS << indent(2) << "}\n";
  }
}

void RuntimeLibcallEmitter::emitLibraryFunction(
    raw_ostream &OS, StringRef Name, ArrayRef<const Record *> Libs,
    ArrayRef<LibraryExclusion> Exclusions) const {
  OS << "void llvm::RTLIB::RuntimeLibcallsInfo::setAvailableLibFuncs_";
  emitLibFuncSuffix(OS, Name);
  OS << "(const llvm::Triple &TT, "
        "ExceptionHandling ExceptionModel, FloatABI::ABIType FloatABI, "
        "StringRef ABIName, "
        "LongDoubleFormat LongDoubleFormat, CallingConv::ID DefaultCC) {\n";

  SmallVector<ExpandedLibrary, 2> Expanded;
  for (const Record *Lib : Libs) {
    ExpandedLibrary EL;
    EL.Lib = Lib;

    // Expand this library's members with a library-local Func2Preds.
    SetTheory Sets;
    DenseMap<const RuntimeLibcallImpl *,
             std::pair<std::vector<const Record *>, const Record *>>
        Func2Preds;
    Sets.addExpander("LibcallImpls", std::make_unique<LibcallPredicateExpander>(
                                         Libcalls, Func2Preds));

    SetTheory::RecSet Elements;
    Sets.evaluate(Lib->getValueInit("Impls"), Elements, Lib->getLoc());

    EL.PredicateSorter.insert(
        PredicateWithCC()); // No predicate or CC override first.

    for (const Record *Elt : Elements) {
      const RuntimeLibcallImpl *LibCallImpl =
          Libcalls.getRuntimeLibcallImpl(Elt);
      if (!LibCallImpl) {
        PrintError(Lib, "entry for LibcallLibrary is not a RuntimeLibcallImpl");
        PrintNote(Elt->getLoc(), "invalid entry `" + Elt->getName() + "`");
        continue;
      }

      auto It = Func2Preds.find(LibCallImpl);
      if (It == Func2Preds.end()) {
        EL.Pred2Funcs[PredicateWithCC()].LibcallImpls.push_back(LibCallImpl);
        EL.Unconditional.insert(LibCallImpl);
        continue;
      }

      for (const Record *Pred : It->second.first) {
        const Record *CC = It->second.second;
        PredicateWithCC Key(Pred, CC);
        auto &Entry = EL.Pred2Funcs[Key];
        Entry.LibcallImpls.push_back(LibCallImpl);
        Entry.CallingConv = CC;
        EL.PredicateSorter.insert(Key);
      }
    }

    Expanded.push_back(std::move(EL));
  }

  // Impls unconditional in every variant are emitted once and stripped from
  // each variant, so the shared core is not repeated.
  SetVector<const RuntimeLibcallImpl *> SharedCore;
  if (Expanded.size() > 1) {
    for (const RuntimeLibcallImpl *Impl : Expanded.front().Unconditional) {
      if (all_of(drop_begin(Expanded), [&](const ExpandedLibrary &EL) {
            return EL.Unconditional.contains(Impl);
          }))
        SharedCore.insert(Impl);
    }
  }

  if (!SharedCore.empty()) {
    // Emit the shared core once, then strip it from every variant.
    DenseMap<PredicateWithCC, LibcallsWithCC> CorePred2Funcs;
    SetVector<PredicateWithCC> CoreSorter;
    CoreSorter.insert(PredicateWithCC());
    for (const RuntimeLibcallImpl *Impl : SharedCore)
      CorePred2Funcs[PredicateWithCC()].LibcallImpls.push_back(Impl);
    emitPredicateGroups(OS, Libs.front(), CorePred2Funcs, CoreSorter,
                        /*BaseIndent=*/0);

    for (ExpandedLibrary &EL : Expanded) {
      auto &Funcs = EL.Pred2Funcs[PredicateWithCC()].LibcallImpls;
      llvm::erase_if(Funcs, [&](const RuntimeLibcallImpl *Impl) {
        return SharedCore.contains(Impl);
      });
    }
  }

  // Mark a variant deferred when it re-adds an impl its own consumer excludes
  // (same predicate, via a LibraryExclusion). Such a variant must be emitted
  // after the exclusion so the re-add wins while the exclusion still suppresses
  // every other variant's contribution.
  for (ExpandedLibrary &EL : Expanded) {
    const Record *ELPred = EL.Lib->getValueAsDef("Pred");
    SetVector<const RuntimeLibcallImpl *> Impls;
    for (const auto &[Key, Funcs] : EL.Pred2Funcs)
      Impls.insert(Funcs.LibcallImpls.begin(), Funcs.LibcallImpls.end());

    for (const LibraryExclusion &Excl : Exclusions) {
      if (Excl.TriplePred != ELPred)
        continue;
      if (any_of(Excl.Impls, [&](const RuntimeLibcallImpl *Impl) {
            return Impls.contains(Impl);
          })) {
        EL.Deferred = true;
        break;
      }
    }
  }

  // Emit each non-deferred variant under its own Pred.
  for (ExpandedLibrary &EL : Expanded) {
    if (!EL.Deferred)
      emitLibraryVariant(OS, EL);
  }

  // Emit each LibraryExclusion.
  for (const LibraryExclusion &Excl : Exclusions) {
    OS << '\n' << indent(2);
    AvailabilityPredicate ExcludePred(Excl.TriplePred);
    ExcludePred.emitIf(OS);
    for (const RuntimeLibcallImpl *Impl : Excl.Impls) {
      OS << indent(4) << "setUnavailable(";
      Impl->emitEnumEntry(OS);
      OS << "); // " << Impl->getLibcallFuncName() << '\n';
    }

    OS << indent(2);
    ExcludePred.emitEndIf(OS);
  }

  // Deferred variants: emitted after exclusions so a target's own re-adds
  // override its own LibraryExclusion opt-outs (the exclusion still applied
  // above to every other variant's contributions).
  for (ExpandedLibrary &EL : Expanded) {
    if (EL.Deferred)
      emitLibraryVariant(OS, EL);
  }

  OS << "}\n\n";
}

// The setAvailableLibFuncs_ suffix (and merge key) for a library: its shared
// LibraryName normally, or its own def name if isolated (so it does not merge).
static StringRef libFuncKey(const Record *Lib) {
  return Lib->getValueAsBit("Isolated") ? Lib->getName()
                                        : Lib->getValueAsString("LibraryName");
}

MapVector<StringRef, std::vector<const Record *>>
RuntimeLibcallEmitter::collectLibrariesByName() const {
  MapVector<StringRef, std::vector<const Record *>> LibsByName;
  for (const Record *Lib : Records.getAllDerivedDefinitions("LibcallLibrary"))
    LibsByName[libFuncKey(Lib)].push_back(Lib);
  return LibsByName;
}

std::vector<StringRef> RuntimeLibcallEmitter::collectLibraryNames() const {
  std::vector<StringRef> Names;
  for (const Record *Lib : Records.getAllDerivedDefinitions("LibcallLibrary"))
    Names.push_back(Lib->getValueAsString("LibraryName"));
  llvm::sort(Names);
  Names.erase(llvm::unique(Names), Names.end());
  return Names;
}

void RuntimeLibcallEmitter::emitRuntimeLibcallsInfoMemberDecls(
    raw_ostream &OS) const {
  IfDefEmitter IfDef(OS, "GET_RUNTIME_LIBCALLS_INFO_MEMBER_DECLS");
  for (const auto &[Name, Libs] : collectLibrariesByName()) {
    OS << "void setAvailableLibFuncs_";
    emitLibFuncSuffix(OS, Name);
    OS << "(const llvm::Triple &TT, ExceptionHandling ExceptionModel, "
          "FloatABI::ABIType FloatABI, StringRef ABIName, "
          "LongDoubleFormat LongDoubleFormat, CallingConv::ID DefaultCC);\n";
  }

  OS << "bool setAvailableLibraryLibcalls(RTLIB::RuntimeLibrary Library, "
        "const llvm::Triple &TT, ExceptionHandling ExceptionModel, "
        "FloatABI::ABIType FloatABI, StringRef ABIName, "
        "LongDoubleFormat LongDoubleFormat);\n"
        "static CallingConv::ID getDefaultLibcallCallingConv("
        "const llvm::Triple &TT, ExceptionHandling ExceptionModel, "
        "FloatABI::ABIType FloatABI, StringRef ABIName, "
        "LongDoubleFormat LongDoubleFormat);\n";
}

std::vector<RuntimeLibcallEmitter::SystemLibraryDispatch>
RuntimeLibcallEmitter::collectSystemLibraryDispatch() const {
  std::vector<StringRef> LibraryNames = collectLibraryNames();

  std::vector<SystemLibraryDispatch> Systems;
  for (const Record *R :
       Records.getAllDerivedDefinitions("SystemRuntimeLibrary")) {
    SystemLibraryDispatch &S = Systems.emplace_back();
    S.System = R;
    if (const Record *DefaultCCClass =
            R->getValueAsDef("DefaultLibcallCallingConv"))
      S.DefaultCC = DefaultCCClass->getValueAsString("CallingConv").trim();

    for (StringRef Name : R->getValueAsListOfStrings("DefaultLibraries")) {
      if (!llvm::binary_search(LibraryNames, Name)) {
        PrintError(R, "SystemRuntimeLibrary default library `" + Name +
                          "` is not the name of a LibcallLibrary");
        continue;
      }

      S.Libs.push_back(Name);
    }

    llvm::sort(S.Libs);
    S.Libs.erase(llvm::unique(S.Libs), S.Libs.end());
  }

  return Systems;
}

void RuntimeLibcallEmitter::emitLibraryFunctions(raw_ostream &OS) const {
  std::vector<StringRef> LibraryNames = collectLibraryNames();

  // Collect each shared library's LibraryExclusions, keyed by library name, so
  // its library function can emit them.
  MapVector<StringRef, std::vector<LibraryExclusion>> ExclusionsByLibName;
  for (const Record *R : Records.getAllDerivedDefinitions("LibraryExclusion")) {
    StringRef LibName = R->getValueAsString("LibraryName");
    if (!llvm::binary_search(LibraryNames, LibName)) {
      PrintError(R, "LibraryExclusion library `" + LibName +
                        "` is not the name of a LibcallLibrary");
      continue;
    }

    LibraryExclusion Excl{R->getValueAsDef("Pred"), {}};
    for (const Record *ExcludeRec : R->getValueAsListOfDefs("Exclude")) {
      if (const RuntimeLibcallImpl *Impl =
              Libcalls.getRuntimeLibcallImpl(ExcludeRec))
        Excl.Impls.push_back(Impl);
    }

    if (!Excl.Impls.empty())
      ExclusionsByLibName[LibName].push_back(std::move(Excl));
  }

  for (const auto &[Name, Libs] : collectLibrariesByName())
    emitLibraryFunction(OS, Name, Libs, ExclusionsByLibName.lookup(Name));
}

void RuntimeLibcallEmitter::emitLibraryByNameSetCalls(
    raw_ostream &OS, ArrayRef<SystemLibraryDispatch> Systems) const {
  constexpr StringLiteral Params =
      "const llvm::Triple &TT, ExceptionHandling ExceptionModel, "
      "FloatABI::ABIType FloatABI, StringRef ABIName, "
      "LongDoubleFormat LongDoubleFormat";

  OS << "CallingConv::ID "
        "llvm::RTLIB::RuntimeLibcallsInfo::getDefaultLibcallCallingConv("
     << Params << ") {\n";
  for (const SystemLibraryDispatch &S : Systems) {
    if (S.DefaultCC.empty())
      continue;

    AvailabilityPredicate TriplePred(S.System->getValueAsDef("TriplePred"));
    OS << indent(2);
    TriplePred.emitIf(OS);
    OS << indent(4) << "return " << S.DefaultCC << ";\n" << indent(2);
    TriplePred.emitEndIf(OS);
  }
  OS << "  return CallingConv::C;\n"
        "}\n\n";

  OS << "ArrayRef<RTLIB::RuntimeLibrary> "
        "llvm::RTLIB::RuntimeLibcallsInfo::getDefaultRuntimeLibraries("
        "const llvm::Triple &TT) {\n";
  for (const SystemLibraryDispatch &S : Systems) {
    if (S.Libs.empty())
      continue;

    AvailabilityPredicate TriplePred(S.System->getValueAsDef("TriplePred"));
    OS << indent(2);
    TriplePred.emitIf(OS);
    OS << indent(4) << "static constexpr RTLIB::RuntimeLibrary Libs[] = {\n";
    for (StringRef Name : S.Libs) {
      OS << indent(6);
      emitRuntimeLibraryEnumerator(OS, Name);
      OS << ",\n";
    }
    OS << indent(4) << "};\n" << indent(4) << "return Libs;\n" << indent(2);
    TriplePred.emitEndIf(OS);
  }
  OS << "  return {};\n"
        "}\n\n";

  MapVector<StringRef, std::vector<const Record *>> IsolatedByName;
  DenseSet<StringRef> MergedNames;
  for (const Record *Lib : Records.getAllDerivedDefinitions("LibcallLibrary")) {
    StringRef Name = Lib->getValueAsString("LibraryName");
    if (!Lib->getValueAsBit("Isolated")) {
      MergedNames.insert(Name);
      continue;
    }

    if (AvailabilityPredicate(Lib->getValueAsDef("Pred")).isAlwaysAvailable())
      PrintError(Lib, "isolated LibcallLibrary must have a predicate");
    IsolatedByName[Name].push_back(Lib);
  }

  for (const auto &[Name, Libs] : IsolatedByName) {
    if (!MergedNames.contains(Name)) {
      PrintError(Libs.front(), "isolated LibcallLibrary has no non-isolated "
                               "library named `" +
                                   Name + "`");
    }
  }

  OS << "bool llvm::RTLIB::RuntimeLibcallsInfo::setAvailableLibraryLibcalls("
        "RTLIB::RuntimeLibrary Library, "
     << Params
     << ") {\n"
        "  const CallingConv::ID DefaultCC = getDefaultLibcallCallingConv(TT, "
        "ExceptionModel, FloatABI, ABIName, LongDoubleFormat);\n"
        "  switch (Library) {\n";

  auto EmitCall = [&OS](unsigned Ind, StringRef FuncSuffix) {
    OS << indent(Ind) << "setAvailableLibFuncs_";
    emitLibFuncSuffix(OS, FuncSuffix);
    OS << "(TT, ExceptionModel, FloatABI, ABIName, LongDoubleFormat, "
          "DefaultCC);\n"
       << indent(Ind) << "return true;\n";
  };

  for (const auto &[Name, Libs] : collectLibrariesByName()) {
    if (Libs.front()->getValueAsBit("Isolated"))
      continue;

    OS << "  case ";
    emitRuntimeLibraryEnumerator(OS, Name);
    OS << ":\n";

    for (const Record *Isolated : IsolatedByName.lookup(Name)) {
      AvailabilityPredicate LibPred(Isolated->getValueAsDef("Pred"));
      OS << indent(4);
      LibPred.emitIf(OS);
      EmitCall(6, Isolated->getName());
      OS << indent(4);
      LibPred.emitEndIf(OS);
    }

    EmitCall(4, Name);
  }

  OS << "  default:\n"
        "    return false;\n"
        "  }\n"
        "}\n\n";
}

// Scalar FP type suffixes in the argument order of RTLIB::getFPLibCall, paired
// with the llvm::Type predicate used by the IR-level mapping.
static constexpr std::pair<StringRef, StringRef> ScalarFPSuffixes[] = {
    {"F32", "isFloatTy()"},         {"F64", "isDoubleTy()"},
    {"F80", "isX86_FP80Ty()"},      {"F128", "isFP128Ty()"},
    {"PPCF128", "isPPC_FP128Ty()"},
};

static std::vector<FPLibcallFamily>
collectFPLibcallFamilies(const RecordKeeper &Records) {
  std::vector<FPLibcallFamily> Families;
  for (const Record *R :
       Records.getAllDerivedDefinitions("RuntimeLibcallFamily"))
    Families.emplace_back(R);
  llvm::sort(Families, [](const FPLibcallFamily &A, const FPLibcallFamily &B) {
    return A.Base < B.Base;
  });
  return Families;
}

DenseSet<StringRef> RuntimeLibcallEmitter::collectLibcallNames() const {
  DenseSet<StringRef> LibcallNames;
  for (const RuntimeLibcall &LC : Libcalls.getRuntimeLibcallDefList())
    LibcallNames.insert(LC.getName());
  return LibcallNames;
}

void RuntimeLibcallEmitter::checkFPLibcallFamilies(
    ArrayRef<FPLibcallFamily> Families,
    const DenseSet<StringRef> &LibcallNames) const {
  std::vector<std::pair<StringRef, StringRef>> IntrinsicToBase;
  for (const FPLibcallFamily &Family : Families)
    for (StringRef Intrinsic : Family.Intrinsics)
      IntrinsicToBase.emplace_back(Intrinsic, Family.Base);
  llvm::sort(IntrinsicToBase);

  for (size_t I = 1, E = IntrinsicToBase.size(); I < E; ++I) {
    if (IntrinsicToBase[I].first == IntrinsicToBase[I - 1].first)
      PrintFatalError(
          "intrinsic '" + IntrinsicToBase[I].first +
          "' is mapped by multiple RuntimeLibcallFamily records ('" +
          IntrinsicToBase[I - 1].second + "' and '" +
          IntrinsicToBase[I].second + "')");
  }

  for (const FPLibcallFamily &Family : Families) {
    bool AnyScalarLibcall = any_of(
        ScalarFPSuffixes, [&](const std::pair<StringRef, StringRef> &Entry) {
          return LibcallNames.contains((Family.Base + "_" + Entry.first).str());
        });
    if (!AnyScalarLibcall)
      PrintFatalError("no runtime libcall found for base name '" + Family.Base +
                      "'");
  }
}

/// Generate the declarations for the RTLIB::get<base>(EVT) selectors.
void RuntimeLibcallEmitter::emitFPLibcallSelectorDecls(
    raw_ostream &OS, ArrayRef<FPLibcallFamily> Families) const {
  IfDefEmitter IfDef(OS, "GET_RUNTIME_LIBCALL_FP_SELECTOR_DECLS");
  for (const FPLibcallFamily &Family : Families)
    OS << "LLVM_ABI Libcall get" << Family.Base << "(EVT VT);\n";
}

/// Generate the backend RTLIB::get<base>(EVT) selectors from the floating-point
/// libcall families.
void RuntimeLibcallEmitter::emitFPLibcallSelectors(
    raw_ostream &OS, ArrayRef<FPLibcallFamily> Families,
    const DenseSet<StringRef> &LibcallNames) const {
  IfDefEmitter IfDef(OS, "GET_RUNTIME_LIBCALL_FP_SELECTORS");

  // Only emit a libcall enumerator if it actually exists in the declared set.
  auto scalarEnum = [&](StringRef Base, StringRef Suffix) -> std::string {
    if (LibcallNames.contains((Base + "_" + Suffix).str()))
      return ("RTLIB::" + Base + "_" + Suffix).str();
    return "RTLIB::UNKNOWN_LIBCALL";
  };

  for (const FPLibcallFamily &Family : Families) {
    StringRef Base = Family.Base;
    OS << "RTLIB::Libcall llvm::RTLIB::get" << Base << "(EVT VT) {\n";

    if (!Family.VectorSuffixes.empty()) {
      OS << "  if (VT.isVector()) {\n"
            "    if (!VT.isSimple())\n"
            "      return RTLIB::UNKNOWN_LIBCALL;\n"
            "    switch (VT.getSimpleVT().SimpleTy) {\n";
      for (StringRef Suffix : Family.VectorSuffixes) {
        OS << "    case MVT::" << Suffix.lower()
           << ":\n      return RTLIB::" << Base << "_" << Suffix << ";\n";
      }
      OS << "    default:\n"
            "      return RTLIB::UNKNOWN_LIBCALL;\n"
            "    }\n"
            "  }\n";
    }

    OS << "  return getFPLibCall(VT";
    for (auto [Suffix, Pred] : ScalarFPSuffixes)
      OS << ", " << scalarEnum(Base, Suffix);
    OS << ");\n}\n\n";
  }
}

/// Emit the mapping from floating-point math intrinsics to the runtime libcall
/// they may lower to, keyed by intrinsic ID and floating-point type. This is
/// the IR-level counterpart to the backend's RTLIB::getXXX(EVT) selectors.
void RuntimeLibcallEmitter::emitGetLibcallForIntrinsic(
    raw_ostream &OS, ArrayRef<FPLibcallFamily> Families,
    const DenseSet<StringRef> &LibcallNames) const {
  IfDefEmitter IfDef(OS, "GET_RUNTIME_LIBCALL_INTRINSIC_TO_LIBCALL");

  std::vector<std::pair<StringRef, StringRef>> IntrinsicToBase;
  for (const FPLibcallFamily &Family : Families)
    for (StringRef Intrinsic : Family.Intrinsics)
      IntrinsicToBase.emplace_back(Intrinsic, Family.Base);
  llvm::sort(IntrinsicToBase);

  MapVector<StringRef, SmallVector<StringRef, 2>> BaseToIntrinsics;
  for (auto [Intrinsic, Base] : IntrinsicToBase)
    BaseToIntrinsics[Base].push_back(Intrinsic);

  OS << "RTLIB::Libcall "
        "llvm::RTLIB::RuntimeLibcallsInfo::getLibcallForIntrinsic("
        "Intrinsic::ID ID, FunctionType *FTy) {\n"
        "  Type *Ty = FTy->getReturnType();\n"
        "  if (!Ty->isFloatingPointTy()) {\n"
        "    for (Type *ParamTy : FTy->params()) {\n"
        "      if (ParamTy->isFloatingPointTy()) {\n"
        "        Ty = ParamTy;\n"
        "        break;\n"
        "      }\n"
        "    }\n"
        "  }\n"
        "  if (!Ty->isFloatingPointTy())\n"
        "    return RTLIB::UNKNOWN_LIBCALL;\n"
        "  switch (ID) {\n";

  for (const auto &[Base, Intrinsics] : BaseToIntrinsics) {
    SmallVector<std::pair<StringRef, StringRef>, 5> Arms;
    for (auto [Suffix, Pred] : ScalarFPSuffixes)
      if (LibcallNames.contains((Base + "_" + Suffix).str()))
        Arms.emplace_back(Suffix, Pred);

    for (StringRef Intrinsic : Intrinsics)
      OS << "  case Intrinsic::" << Intrinsic << ":\n";
    for (auto [Suffix, Pred] : Arms)
      OS << "    if (Ty->" << Pred << ")\n      return RTLIB::" << Base << "_"
         << Suffix << ";\n";
    OS << "    return RTLIB::UNKNOWN_LIBCALL;\n";
  }

  OS << "  default:\n"
        "    return RTLIB::UNKNOWN_LIBCALL;\n"
        "  }\n"
        "}\n";
}

// Emit the TLI mappings from the same ABI exports used by runtime libcalls.
static void emitMathvecMappings(const RecordKeeper &Records, raw_ostream &OS) {
  if (!Records.getClass("MathvecExport"))
    return;

  StringMap<std::vector<StringRef>> Aliases;
  for (const Record *Lowering :
       Records.getAllDerivedDefinitions("MathvecLowering"))
    Aliases.try_emplace(Lowering->getValueAsString("Scalar"),
                        Lowering->getValueAsListOfStrings("Aliases"));

  const auto Exports = Records.getAllDerivedDefinitions("MathvecExport");
  for (const Record *ABI : Records.getAllDerivedDefinitions("MathvecABI")) {
    IfDefEmitter IfDef(OS, ("GET_MATHVEC_" + ABI->getName()).str());
    int64_t Lanes = ABI->getValueAsInt("Lanes");
    StringRef CC = ABI->getValueAsBit("AArch64VectorPCS")
                       ? "CallingConv::AArch64_VectorCall"
                       : "std::nullopt";
    for (const Record *Export : Exports) {
      if (Export->getValueAsDef("ABI") != ABI)
        continue;

      auto EmitMapping = [&](StringRef Scalar) {
        OS << "  {{\"" << Scalar << "\", \""
           << Export->getValueAsString("Symbol") << "\", \"_ZGV_LLVM_N" << Lanes
           << ABI->getValueAsString("Arguments")
           << "\"}, {ElementCount::getFixed(" << Lanes << "), false, " << CC
           << "}},\n";
      };
      StringRef Scalar = Export->getValueAsString("Scalar");
      EmitMapping(Scalar);
      auto It = Aliases.find(Scalar);
      if (It != Aliases.end())
        for (StringRef Alias : It->second)
          EmitMapping(Alias);
    }
  }
}

void RuntimeLibcallEmitter::run(raw_ostream &OS) {
  emitSourceFileHeader("Runtime LibCalls Source Fragment", OS, Records);
  emitGetRuntimeLibcallEnum(OS);
  emitRuntimeSymbols(OS);

  emitGetInitRuntimeLibcallNames(OS);
  emitGetInitRuntimeLibcallSignatures(OS);
  emitRuntimeLibcallAttributes(OS);
  emitMaskedVectorLibcallMapping(OS);
  emitMathvecMappings(Records, OS);

  emitRuntimeLibcallsInfoMemberDecls(OS);

  {
    IfDefEmitter IfDef(OS, "GET_RUNTIME_LIBCALLS_INFO");
    std::vector<SystemLibraryDispatch> Systems = collectSystemLibraryDispatch();
    emitLibraryFunctions(OS);
    emitLibraryByNameSetCalls(OS, Systems);
  }

  std::vector<FPLibcallFamily> FPFamilies = collectFPLibcallFamilies(Records);
  DenseSet<StringRef> LibcallNames = collectLibcallNames();
  checkFPLibcallFamilies(FPFamilies, LibcallNames);
  emitFPLibcallSelectorDecls(OS, FPFamilies);
  emitFPLibcallSelectors(OS, FPFamilies, LibcallNames);
  emitGetLibcallForIntrinsic(OS, FPFamilies, LibcallNames);
}

static TableGen::Emitter::OptClass<RuntimeLibcallEmitter>
    X("gen-runtime-libcalls", "Generate RuntimeLibcalls");
