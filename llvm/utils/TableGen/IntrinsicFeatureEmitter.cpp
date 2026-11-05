//===- IntrinsicFeatureEmitter.cpp - Intrinsic feature table --------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Basic/SequenceToOffsetTable.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/UniqueVector.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/TableGen/Error.h"
#include "llvm/TableGen/FeatureGuardParser.h"
#include "llvm/TableGen/GuardedIntrinsic.h"
#include "llvm/TableGen/Record.h"
#include "llvm/TableGen/StringToOffsetTable.h"
#include "llvm/TableGen/TableGenBackend.h"
#include <map>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

using namespace llvm;

namespace {

static cl::opt<std::string> IntrinsicFeaturePrefix(
    "intrinsic-feature-prefix",
    cl::desc("TargetPrefix of intrinsics whose feature checks are generated"),
    cl::value_desc("target prefix"));
static cl::opt<std::string> IntrinsicFeatureNamespace(
    "intrinsic-feature-namespace",
    cl::desc("C++ feature namespace and prefix for generated symbols"),
    cl::value_desc("namespace"));

template <typename Sequence, typename PrintElement>
static void
emitSequenceTable(raw_ostream &OS, StringRef Type, const Twine &Name,
                  SequenceToOffsetTable<Sequence> &Table, PrintElement Print) {
  Table.layout();
  OS << "static constexpr " << Type << ' ' << Name << "[] = {\n";
  Table.emit(OS, Print);
  OS << "};\n\n";
}

// Translate guard spellings such as "sve" to SubtargetFeature record names
// such as "FeatureSVE", which the generated code uses as target enum values.
static FeatureGuardAlternatives parseGuard(StringRef FeatureString,
                                           const StringMap<StringRef> &Features,
                                           const Record *Owner,
                                           StringRef TargetPrefix) {
  auto ErrorHandler = [&Owner](const Twine &Message) {
    PrintFatalError(Owner, Message);
  };

  FeatureGuardAlternatives Result;
  for (const RequiredFeatureSet &Names :
       FeatureGuardParser(FeatureString, ErrorHandler).parse()) {
    RequiredFeatureSet FeaturesInClause;
    for (const std::string &Name : Names) {
      auto It = Features.find(Name);
      if (It == Features.end())
        PrintFatalError(Owner, "unknown " + TargetPrefix +
                                   " feature in target guard: " + Name);
      FeaturesInClause.insert(It->second.str());
    }
    Result.insert(std::move(FeaturesInClause));
  }
  return Result;
}

static RequiredFeatureSet
parseImpliedFeatures(StringRef FeatureString,
                     const StringMap<StringRef> &Features, const Record *Owner,
                     StringRef TargetPrefix) {
  if (FeatureString.contains('|'))
    PrintFatalError(Owner, "implied features may not use '|'");
  FeatureGuardAlternatives Parsed =
      parseGuard(FeatureString, Features, Owner, TargetPrefix);
  assert(Parsed.size() <= 1 && "implied features must be a conjunction");
  return Parsed.empty() ? RequiredFeatureSet{} : *Parsed.begin();
}

struct GuardEntry {
  FeatureGuardAlternatives Clauses;
  unsigned CheckIndex;
  unsigned ExpressionOffset;
  unsigned NameOffset;
};

using GuardKey = std::tuple<StringRef, StringRef, StringRef, StringRef>;
using GuardCheck = std::pair<StringRef, RequiredFeatureSet>;

// One TargetGuard variant of an intrinsic.
struct VariantEntry {
  // Overload types in intrinsic signature order; empty when the guard applies
  // to every signature or the intrinsic is not overloaded.
  std::vector<unsigned char> TypeEncoding;
  // Indices of unique guards, in TargetGuard order.
  std::vector<unsigned> GuardIndices;
};

using VariantRow = std::tuple<unsigned, unsigned, unsigned, unsigned>;

struct IntrinsicEntry {
  std::vector<VariantEntry> Variants;
  std::vector<VariantRow> Rows;
};

static std::vector<unsigned char>
getTypeEncoding(const Record *Intrinsic, const GuardedIntrinsicVariant &V) {
  if (!V.OverloadTypes)
    return {};

  auto Types = getGuardedOverloadTypes(V.OverloadTypes);
  unsigned Expected = Intrinsic->getValueAsDef("TypeInfo")
                          ->getValueAsListOfDefs("OverloadTypes")
                          .size();
  if (Types.size() != Expected)
    PrintFatalError(V.Guard, "wrong number of intrinsic overload types for " +
                                 Intrinsic->getName());

  std::vector<unsigned char> Encoding;
  for (const Record *T : Types) {
    auto Sig = T->getValueAsListOfInts("Sig");
    if (T->isSubClassOf("LLVMAnyType") ||
        T->isSubClassOf("LLVMDependentType") || Sig.empty())
      PrintFatalError(V.Guard, "intrinsic overload type must be concrete");
    for (int64_t Byte : Sig) {
      if (Byte < 0 || Byte > 255)
        PrintFatalError(T, "intrinsic overload type has invalid IIT encoding");
      Encoding.push_back(Byte);
    }
  }
  return Encoding;
}

static void emitIntrinsicFeatureChecks(const RecordKeeper &Records,
                                       raw_ostream &OS) {
  StringRef Prefix = IntrinsicFeaturePrefix;
  StringRef Namespace = IntrinsicFeatureNamespace;

  if (Prefix.empty() || Namespace.empty())
    PrintFatalError(
        "-gen-intrinsic-feature-checks requires "
        "-intrinsic-feature-prefix and -intrinsic-feature-namespace");

  StringMap<StringRef> Features;
  for (const Record *R : Records.getAllDerivedDefinitions("SubtargetFeature")) {
    StringRef Name = R->getValueAsString("Name");
    if (Name.empty())
      PrintFatalError(R, "Empty feature name for SubtargetFeature");
    if (!Features.try_emplace(Name, R->getName()).second)
      PrintFatalError(R, "duplicate subtarget feature: " + Name);
  }

  SequenceToOffsetTable<FeatureGuardAlternatives> ClauseTable(std::nullopt);
  SequenceToOffsetTable<std::vector<unsigned char>> TypeTable(std::nullopt);
  SequenceToOffsetTable<std::vector<unsigned>> GuardIndexTable(std::nullopt);
  StringToOffsetTable GuardStrings;
  UniqueVector<GuardCheck> Checks;
  std::map<GuardKey, unsigned> GuardIndices;
  std::vector<GuardEntry> Guards;
  auto GetGuardIndex = [&](const Record *Guard) {
    StringRef Name = Guard->getValueAsString("Name");
    StringRef Expression = Guard->getValueAsString("Features");
    StringRef Predicate = Guard->getValueAsString("Predicate");
    StringRef Implied = Guard->getValueAsString("ImpliedFeatures");
    auto [It, Inserted] = GuardIndices.try_emplace(
        GuardKey(Name, Expression, Predicate, Implied), Guards.size());
    if (Inserted) {
      auto Clauses = parseGuard(Expression, Features, Guard, Prefix);
      ClauseTable.add(Clauses);
      auto ImpliedFeatures =
          parseImpliedFeatures(Implied, Features, Guard, Prefix);
      // The predicate switch and the implied-feature table share this index.
      unsigned CheckIndex =
          Checks.insert({Predicate, std::move(ImpliedFeatures)}) - 1;
      Guards.push_back({std::move(Clauses), CheckIndex,
                        GuardStrings.GetOrAddStringOffset(Expression),
                        GuardStrings.GetOrAddStringOffset(Name)});
    }
    return It->second;
  };

  std::map<StringRef, IntrinsicEntry> Intrinsics;
  for (const Record *Intrinsic :
       Records.getAllDerivedDefinitions("GuardedIntrinsic")) {
    if (Intrinsic->getValueAsString("TargetPrefix") != Prefix)
      continue;
    if (!Intrinsic->getValueAsString("TargetFeatures").empty())
      PrintFatalError(Intrinsic,
                      "GuardedIntrinsic must not specify TargetFeatures; "
                      "use TargetGuards instead");
    auto TargetGuards = Intrinsic->getValueAsListOfDefs("TargetGuards");
    if (TargetGuards.empty())
      PrintFatalError(Intrinsic,
                      "intrinsic " + Intrinsic->getName() +
                          " must have at least one TargetGuard variant");
    auto &Entry = Intrinsics[Intrinsic->getName()];
    for (const GuardedIntrinsicVariant &V :
         collectGuardedIntrinsicVariants(Intrinsic)) {
      if (!V.OverloadTypes && TargetGuards.size() != 1)
        PrintFatalError(Intrinsic, "type-independent TargetGuard must be the "
                                   "intrinsic's only TargetGuard variant");
      auto GuardRecords = V.Guard->getValueAsListOfDefs("Guards");
      if (GuardRecords.empty())
        PrintFatalError(V.Guard,
                        "intrinsic variant must have at least one guard");
      auto &Variant = Entry.Variants.emplace_back();
      for (const Record *Guard : GuardRecords)
        Variant.GuardIndices.push_back(GetGuardIndex(Guard));
      Variant.TypeEncoding = getTypeEncoding(Intrinsic, V);
      GuardIndexTable.add(Variant.GuardIndices);
      TypeTable.add(Variant.TypeEncoding);
    }
  }

  OS << "// Generated by -gen-intrinsic-feature-checks.\n";
  OS << "namespace llvm {\n\n";
  auto PrintFeatureSet = [&](raw_ostream &OS, const RequiredFeatureSet &Set) {
    OS << '{';
    interleaveComma(Set, OS, [&](const std::string &Feature) {
      OS << Namespace << "::" << Feature;
    });
    OS << '}';
  };
  auto PrintUnsigned = [](raw_ostream &OS, unsigned Value) { OS << Value; };

  emitSequenceTable(OS, "FeatureBitset", Namespace + "IntrinsicFeatureClauses",
                    ClauseTable, PrintFeatureSet);
  emitSequenceTable(OS, "unsigned char",
                    Namespace + "IntrinsicOverloadTypeEncodings", TypeTable,
                    PrintUnsigned);
  emitSequenceTable(OS, "unsigned", Namespace + "IntrinsicGuardIndices",
                    GuardIndexTable, PrintUnsigned);

  OS << "static constexpr FeatureBitset " << Namespace
     << "IntrinsicImpliedFeatureBits[] = {\n";
  for (const GuardCheck &Check : Checks) {
    OS << "  ";
    PrintFeatureSet(OS, Check.second);
    OS << ",\n";
  }
  if (Checks.empty())
    OS << "  {},\n";
  OS << "};\n";

  GuardStrings.EmitStringTableDef(OS, Namespace + "IntrinsicGuardStrings");

  OS << "\nstatic constexpr IntrinsicFeatureGuard " << Namespace
     << "IntrinsicFeatureGuards[] = {\n";
  for (const GuardEntry &Guard : Guards)
    OS << "  {" << ClauseTable.get(Guard.Clauses) << ", "
       << Guard.Clauses.size() << ", " << Guard.ExpressionOffset << ", "
       << Guard.CheckIndex << ", " << Guard.NameOffset << "},\n";
  OS << "};\n\n";

  SequenceToOffsetTable<std::vector<VariantRow>> VariantTable(std::nullopt);
  for (auto &[Name, Entry] : Intrinsics) {
    for (const VariantEntry &V : Entry.Variants)
      Entry.Rows.emplace_back(
          TypeTable.get(V.TypeEncoding), V.TypeEncoding.size(),
          GuardIndexTable.get(V.GuardIndices), V.GuardIndices.size());
    VariantTable.add(Entry.Rows);
  }
  emitSequenceTable(
      OS, "IntrinsicFeatureVariant", Namespace + "IntrinsicVariants",
      VariantTable, [](raw_ostream &OS, const VariantRow &Entry) {
        auto [FirstTypeByte, NumTypeBytes, FirstGuard, NumGuards] = Entry;
        OS << '{' << FirstTypeByte << ", " << NumTypeBytes << ", " << FirstGuard
           << ", " << NumGuards << '}';
      });

  OS << "static constexpr GuardedIntrinsicEntry " << Namespace
     << "IntrinsicEntries[] = {\n";
  for (const auto &[Name, Entry] : Intrinsics) {
    if (!Name.starts_with("int_"))
      PrintFatalError("unexpected intrinsic record name: " + Name);
    OS << "  {Intrinsic::" << Name.drop_front(4) << ", "
       << VariantTable.get(Entry.Rows) << ", " << Entry.Rows.size() << "},\n";
  }
  OS << formatv(R"(};

class {0}GuardedIntrinsicInfo : public GuardedIntrinsicInfo {{
protected:
  bool checkGuardPredicate(
      const IntrinsicFeatureGuard &Guard,
      const TargetSubtargetInfo &STI) const override {{
    const {0}Subtarget &ST =
        static_cast<const {0}Subtarget &>(STI);
    switch (Guard.Index) {{
)",
                Namespace);
  for (auto [I, Check] : enumerate(Checks))
    OS << "    case " << I << ":\n"
       << "      return (" << Check.first << ");\n";
  OS << formatv(R"(    default: return false;
    }
  }
public:
  {0}GuardedIntrinsicInfo()
      : GuardedIntrinsicInfo(
            {0}IntrinsicFeatureClauses,
            {0}IntrinsicImpliedFeatureBits,
            {0}IntrinsicOverloadTypeEncodings,
            {0}IntrinsicGuardIndices,
            {0}IntrinsicFeatureGuards,
            {0}IntrinsicVariants,
            {0}IntrinsicEntries,
            {0}IntrinsicGuardStrings) {{}
};

} // namespace llvm
)",
                Namespace);
}

static TableGen::Emitter::Opt
    X("gen-intrinsic-feature-checks", emitIntrinsicFeatureChecks,
      "Generate intrinsic feature checks from TargetGuards");

} // namespace
