//===- IntrinsicEmitter.cpp - Generate intrinsic information --------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This tablegen backend emits information about intrinsic functions.
//
//===----------------------------------------------------------------------===//

#include "AttributeTableEmitter.h"
#include "CodeGenIntrinsics.h"
#include "SequenceToOffsetTable.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/ModRef.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/TableGen/CodeGenHelpers.h"
#include "llvm/TableGen/Error.h"
#include "llvm/TableGen/Record.h"
#include "llvm/TableGen/StringToOffsetTable.h"
#include "llvm/TableGen/TableGenBackend.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>
using namespace llvm;

static cl::OptionCategory GenIntrinsicCat("Options for -gen-intrinsic-enums");
static cl::opt<std::string>
    IntrinsicPrefix("intrinsic-prefix",
                    cl::desc("Generate intrinsics with this target prefix"),
                    cl::value_desc("target prefix"), cl::cat(GenIntrinsicCat));

namespace {
class IntrinsicEmitter {
  const RecordKeeper &Records;

public:
  IntrinsicEmitter(const RecordKeeper &R) : Records(R) {}

  void run(raw_ostream &OS, bool Enums);

  void EmitEnumInfo(const CodeGenIntrinsicTable &Ints, raw_ostream &OS);
  void EmitAnyKindEnums(raw_ostream &OS);
  void EmitIITInfo(raw_ostream &OS);
  void EmitTargetInfo(const CodeGenIntrinsicTable &Ints, raw_ostream &OS);
  void EmitIntrinsicToNameTable(const CodeGenIntrinsicTable &Ints,
                                raw_ostream &OS);
  void EmitIntrinsicToTargetFeaturesTable(const CodeGenIntrinsicTable &Ints,
                                          raw_ostream &OS);
  void EmitIntrinsicToOverloadTable(const CodeGenIntrinsicTable &Ints,
                                    raw_ostream &OS);
  void EmitIntrinsicToScalarizableTable(const CodeGenIntrinsicTable &Ints,
                                        raw_ostream &OS);
  void EmitIntrinsicToPrettyPrintTable(const CodeGenIntrinsicTable &Ints,
                                       raw_ostream &OS);
  void EmitIntrinsicBitTable(
      const CodeGenIntrinsicTable &Ints, raw_ostream &OS, StringRef Guard,
      StringRef TableName, StringRef Comment,
      function_ref<bool(const CodeGenIntrinsic &Int)> GetProperty);
  void EmitGenerator(const CodeGenIntrinsicTable &Ints, raw_ostream &OS);
  void EmitAttributes(const CodeGenIntrinsicTable &Ints, raw_ostream &OS);
  void EmitImmArgRangeSetChecks(const CodeGenIntrinsicTable &Ints,
                                raw_ostream &OS);
  void EmitPrettyPrintArguments(const CodeGenIntrinsicTable &Ints,
                                raw_ostream &OS);
  void EmitDefaultArgValuesTable(const CodeGenIntrinsicTable &Ints,
                                 raw_ostream &OS);
  void EmitIntrinsicToBuiltinMap(const CodeGenIntrinsicTable &Ints,
                                 bool IsClang, raw_ostream &OS);
};

// Helper class to use with `TableGen::Emitter::OptClass`.
template <bool Enums> class IntrinsicEmitterOpt : public IntrinsicEmitter {
public:
  IntrinsicEmitterOpt(const RecordKeeper &R) : IntrinsicEmitter(R) {}
  void run(raw_ostream &OS) { IntrinsicEmitter::run(OS, Enums); }
};

} // End anonymous namespace

//===----------------------------------------------------------------------===//
// IntrinsicEmitter Implementation
//===----------------------------------------------------------------------===//

void IntrinsicEmitter::run(raw_ostream &OS, bool Enums) {
  emitSourceFileHeader("Intrinsic Function Source Fragment", OS);

  CodeGenIntrinsicTable Ints(Records);

  if (Enums) {
    // Emit the enum information.
    EmitEnumInfo(Ints, OS);

    // Emit AnyKind enums for Intrinsics.h.
    EmitAnyKindEnums(OS);
  } else {
    // Emit IIT_Info constants.
    EmitIITInfo(OS);

    // Emit the target metadata.
    EmitTargetInfo(Ints, OS);

    // Emit the intrinsic ID -> name table.
    EmitIntrinsicToNameTable(Ints, OS);

    // Emit the intrinsic ID -> required target features table.
    EmitIntrinsicToTargetFeaturesTable(Ints, OS);

    // Emit the intrinsic ID -> overload table.
    EmitIntrinsicToOverloadTable(Ints, OS);

    // Emit the intrinsic ID -> trivially scalarizable table.
    EmitIntrinsicToScalarizableTable(Ints, OS);

    // Emit the intrinsic declaration generator.
    EmitGenerator(Ints, OS);

    // Emit the intrinsic parameter attributes.
    EmitAttributes(Ints, OS);

    // Emit immediate argument range-set checks.
    EmitImmArgRangeSetChecks(Ints, OS);

    // Emit the intrinsic ID -> pretty print table.
    EmitIntrinsicToPrettyPrintTable(Ints, OS);

    // Emit Pretty Print attribute.
    EmitPrettyPrintArguments(Ints, OS);

    // Emit the default-argument values table and lookup function.
    EmitDefaultArgValuesTable(Ints, OS);

    // Emit code to translate Clang builtins into LLVM intrinsics.
    EmitIntrinsicToBuiltinMap(Ints, true, OS);

    // Emit code to translate MS builtins into LLVM intrinsics.
    EmitIntrinsicToBuiltinMap(Ints, false, OS);
  }
}

void IntrinsicEmitter::EmitEnumInfo(const CodeGenIntrinsicTable &Ints,
                                    raw_ostream &OS) {
  // Find the TargetSet for which to generate enums. There will be an initial
  // set with an empty target prefix which will include target independent
  // intrinsics like dbg.value.
  using TargetSet = CodeGenIntrinsicTable::TargetSet;
  const TargetSet *Set = nullptr;
  for (const auto &Target : Ints.getTargets()) {
    if (Target.Name == IntrinsicPrefix) {
      Set = &Target;
      break;
    }
  }
  if (!Set) {
    // The first entry is for target independent intrinsics, so drop it.
    auto KnowTargets = Ints.getTargets().drop_front();
    PrintFatalError([KnowTargets](raw_ostream &OS) {
      OS << "tried to generate intrinsics for unknown target "
         << IntrinsicPrefix << "\nKnown targets are: ";
      interleaveComma(KnowTargets, OS,
                      [&OS](const TargetSet &Target) { OS << Target.Name; });
      OS << '\n';
    });
  }

  // Generate a complete header for target specific intrinsics.
  std::optional<IfDefEmitter> IfDef;
  std::optional<IncludeGuardEmitter> IncGuard;
  std::optional<NamespaceEmitter> NS;

  if (IntrinsicPrefix.empty()) {
    IfDef.emplace(OS, "GET_INTRINSIC_ENUM_VALUES");
  } else {
    std::string UpperPrefix = StringRef(IntrinsicPrefix).upper();
    IncGuard.emplace(
        OS, formatv("LLVM_IR_INTRINSIC_{}_ENUMS_H", UpperPrefix).str());
    NS.emplace(OS, "llvm::Intrinsic");
    OS << formatv("enum {}Intrinsics : unsigned {{\n", UpperPrefix);
  }

  OS << "// Enum values for intrinsics.\n";
  bool First = true;
  for (const CodeGenIntrinsic &Int : Ints[*Set]) {
    OS << "    " << Int.EnumName;

    // Assign a value to the first intrinsic in this target set so that all
    // intrinsic ids are distinct.
    if (First) {
      OS << " = " << Set->Offset + 1;
      First = false;
    }

    OS << ", ";
    if (Int.EnumName.size() < 40)
      OS.indent(40 - Int.EnumName.size());
    OS << formatv(
        " // {} ({})\n", Int.Name,
        SrcMgr.getFormattedLocationNoOffset(Int.TheDef->getLoc().front()));
  }

  // Emit num_intrinsics into the target neutral enum.
  if (IntrinsicPrefix.empty())
    OS << formatv("    num_intrinsics = {}\n", Ints.size() + 1);
  else
    OS << "}; // enum\n";
}

void IntrinsicEmitter::EmitAnyKindEnums(raw_ostream &OS) {
  if (!IntrinsicPrefix.empty())
    return;
  IfDefEmitter IfDef(OS, "GET_INTRINSIC_ANYKIND_ENUMS");

  auto GenerateAnyKindEnums = [&OS, this](StringRef EnumName,
                                          StringRef Prefix) {
    OS << "// llvm::Intrinsic::IITDescriptor::" << EnumName << "\n";
    if (const Record *EnumDef = Records.getDef(EnumName)) {
      OS << "enum " << EnumName << " {\n";
      for (const RecordVal *RV : EnumDef->getAllValues())
        OS << "  " << Prefix << RV->getName() << " = " << *RV->getValue()
           << ",\n";
      OS << "}; // " << EnumName << "\n\n";
    } else {
      OS << "#error \"" << EnumName << " is not defined\"\n";
    }
  };
  GenerateAnyKindEnums("AnyKindVectorConstraint", "VC_");
  GenerateAnyKindEnums("AnyKindElementConstraint", "EC_");
}

void IntrinsicEmitter::EmitIITInfo(raw_ostream &OS) {
  IfDefEmitter IfDef(OS, "GET_INTRINSIC_IITINFO");
  std::array<StringRef, 256> RecsByNumber;
  auto IIT_Base = Records.getAllDerivedDefinitionsIfDefined("IIT_Base");
  for (const Record *Rec : IIT_Base) {
    auto Number = Rec->getValueAsInt("Number");
    assert(0 <= Number && Number < (int)RecsByNumber.size() &&
           "IIT_Info.Number should be uint8_t");
    assert(RecsByNumber[Number].empty() && "Duplicate IIT_Info.Number");
    RecsByNumber[Number] = Rec->getName();
  }
  if (IIT_Base.size() > 0) {
    if (RecsByNumber[0] != "IIT_Done")
      PrintFatalError("IIT_Done expected to have value 0");
    for (unsigned I = 0, E = RecsByNumber.size(); I < E; ++I)
      if (!RecsByNumber[I].empty())
        OS << "  " << RecsByNumber[I] << " = " << I << ",\n";
  } else {
    OS << "#error \"class IIT_Base is not defined\"\n";
  }
}

void IntrinsicEmitter::EmitTargetInfo(const CodeGenIntrinsicTable &Ints,
                                      raw_ostream &OS) {
  IfDefEmitter IfDef(OS, "GET_INTRINSIC_TARGET_DATA");
  OS << R"(// Target mapping.
struct IntrinsicTargetInfo {
  StringLiteral Name;
  size_t Offset;
  size_t Count;
};
static constexpr IntrinsicTargetInfo TargetInfos[] = {
)";
  for (const auto [Name, Offset, Count] : Ints.getTargets())
    OS << formatv("  {{\"{}\", {}, {}},\n", Name, Offset, Count);
  OS << "};\n";
}

/// Helper function to emit a bit table for intrinsic properties.
/// This is used for both overload and pretty print bit tables.
void IntrinsicEmitter::EmitIntrinsicBitTable(
    const CodeGenIntrinsicTable &Ints, raw_ostream &OS, StringRef Guard,
    StringRef TableName, StringRef Comment,
    function_ref<bool(const CodeGenIntrinsic &Int)> GetProperty) {
  IfDefEmitter IfDef(OS, Guard);
  OS << formatv("// {}\n", Comment);
  OS << formatv("static constexpr uint8_t {}[] = {{\n", TableName);
  OS << "  0\n  ";
  for (auto [I, Int] : enumerate(Ints)) {
    // Add one to the index so we emit a null bit for the invalid #0 intrinsic.
    size_t Idx = I + 1;
    if (Idx % 8 == 0)
      OS << ",\n  0";
    if (GetProperty(Int))
      OS << " | (1<<" << Idx % 8 << ')';
  }
  OS << "\n};\n\n";
  OS << formatv("return ({}[id/8] & (1 << (id%8))) != 0;\n", TableName);
}

void IntrinsicEmitter::EmitIntrinsicToNameTable(
    const CodeGenIntrinsicTable &Ints, raw_ostream &OS) {
  // Built up a table of the intrinsic names.
  constexpr StringLiteral NotIntrinsic = "not_intrinsic";
  StringToOffsetTable Table;
  Table.GetOrAddStringOffset(NotIntrinsic);
  for (const auto &Int : Ints)
    Table.GetOrAddStringOffset(Int.Name);

  IfDefEmitter IfDef(OS, "GET_INTRINSIC_NAME_TABLE");
  OS << R"(// Intrinsic ID to name table.
// Note that entry #0 is the invalid intrinsic!

)";

  Table.EmitStringTableDef(OS, "IntrinsicNameTable");

  OS << R"(
static constexpr unsigned IntrinsicNameOffsetTable[] = {
)";

  OS << formatv("  {}, // {}\n", Table.GetStringOffset(NotIntrinsic),
                NotIntrinsic);
  for (const auto &Int : Ints)
    OS << formatv("  {}, // {}\n", Table.GetStringOffset(Int.Name), Int.Name);

  OS << "\n}; // IntrinsicNameOffsetTable\n";
}

void IntrinsicEmitter::EmitIntrinsicToTargetFeaturesTable(
    const CodeGenIntrinsicTable &Ints, raw_ostream &OS) {
  StringToOffsetTable Table;
  for (const CodeGenIntrinsic &Int : Ints)
    Table.GetOrAddStringOffset(Int.TargetFeatures);

  IfDefEmitter IfDef(OS, "GET_INTRINSIC_TARGET_FEATURES_TABLE");
  OS << R"(// Intrinsic ID to required target features table.
// Note that entry #0 is the invalid intrinsic!

)";

  Table.EmitStringTableDef(OS, "IntrinsicTargetFeaturesTable");

  OS << R"(
static constexpr unsigned IntrinsicTargetFeaturesOffsetTable[] = {
)";

  OS << "  0, // not_intrinsic\n";
  for (const CodeGenIntrinsic &Int : Ints) {
    OS << formatv("  {}, // {}\n", *Table.GetStringOffset(Int.TargetFeatures),
                  Int.Name);
  }

  OS << "\n}; // IntrinsicTargetFeaturesOffsetTable\n";
}

void IntrinsicEmitter::EmitIntrinsicToOverloadTable(
    const CodeGenIntrinsicTable &Ints, raw_ostream &OS) {
  EmitIntrinsicBitTable(
      Ints, OS, "GET_INTRINSIC_OVERLOAD_TABLE", "OTable",
      "Intrinsic ID to overload bitset.",
      [](const CodeGenIntrinsic &Int) { return Int.isOverloaded; });
}

void IntrinsicEmitter::EmitIntrinsicToScalarizableTable(
    const CodeGenIntrinsicTable &Ints, raw_ostream &OS) {
  EmitIntrinsicBitTable(
      Ints, OS, "GET_INTRINSIC_SCALARIZABLE_TABLE", "STable",
      "Intrinsic ID to trivially scalarizable bitset.",
      [](const CodeGenIntrinsic &Int) { return Int.isTriviallyScalarizable; });
}

using TypeSigTy = SmallVector<unsigned char>;

/// Computes type signature of the intrinsic \p Int.
static TypeSigTy ComputeTypeSignature(const CodeGenIntrinsic &Int) {
  TypeSigTy TypeSig;
  const Record *TypeInfo = Int.TheDef->getValueAsDef("TypeInfo");
  const ListInit *TypeList = TypeInfo->getValueAsListInit("TypeSig");

  for (const auto *TypeListEntry : TypeList->getElements()) {
    int64_t Value = cast<IntInit>(TypeListEntry)->getValue();
    if (Value < 0 || Value > 255)
      PrintFatalError(Int.TheDef, "Unresolved type signature");
    TypeSig.emplace_back(Value);
  }
  return TypeSig;
}

// Note: the code below can be switched to use 32-bit fixed encoding by
// flipping the flag below.
constexpr bool Use16BitFixedEncoding = true;
using FixedEncodingTy =
    std::conditional_t<Use16BitFixedEncoding, uint16_t, uint32_t>;

// Pack the type signature into 16/32-bit fixed encoding word, where each byte
// in the type signature is packed into a nibble (4 bits) if possible.
static std::optional<FixedEncodingTy> encodePacked(const TypeSigTy &TypeSig) {
  constexpr size_t NUM_NIBBLES = sizeof(FixedEncodingTy) * 2;
  if (TypeSig.size() > NUM_NIBBLES)
    return std::nullopt;

  FixedEncodingTy Result = 0;
  for (unsigned char C : reverse(TypeSig)) {
    if (C > 15)
      return std::nullopt;
    Result = (Result << 4) | C;
  }
  return Result;
}

void IntrinsicEmitter::EmitGenerator(const CodeGenIntrinsicTable &Ints,
                                     raw_ostream &OS) {
  constexpr unsigned FixedEncodingBits = sizeof(FixedEncodingTy) * CHAR_BIT;
  constexpr unsigned MSBPosition = FixedEncodingBits - 1;
  // Mask with all bits 1 except the most significant bit.
  constexpr FixedEncodingTy Mask = (1U << MSBPosition) - 1;
  StringRef FixedEncodingTypeName =
      Use16BitFixedEncoding ? "uint16_t" : "uint32_t";

  // If we can compute a 16/32-bit fixed encoding for this intrinsic, do so and
  // capture it in this vector, otherwise store a ~0U.
  std::vector<FixedEncodingTy> FixedEncodings;

  // Each IIT encoding sequence in the long encoding table is terminated by
  // IIT_Done(=0) token.
  constexpr unsigned char IIT_Done = 0;
  SequenceToOffsetTable<TypeSigTy> LongEncodingTable(IIT_Done);

  FixedEncodings.reserve(Ints.size());

  // Compute the unique argument type info.
  for (const CodeGenIntrinsic &Int : Ints) {
    // Get the signature for the intrinsic.
    TypeSigTy TypeSig = ComputeTypeSignature(Int);

    // Check to see if we can encode it into a 16/32 bit word.
    std::optional<FixedEncodingTy> Result = encodePacked(TypeSig);
    if (Result && (*Result & Mask) == *Result) {
      FixedEncodings.push_back(*Result);
      continue;
    }

    LongEncodingTable.add(TypeSig);

    // This is a placehold that we'll replace after the table is laid out.
    FixedEncodings.push_back(static_cast<FixedEncodingTy>(~0U));
  }

  LongEncodingTable.layout();

  IfDefEmitter IfDef(OS, "GET_INTRINSIC_GENERATOR_GLOBAL");
  OS << formatv(R"(// Global intrinsic function declaration type table.
using FixedEncodingTy = {};
static constexpr FixedEncodingTy IIT_Table[] = {{
  )",
                FixedEncodingTypeName);

  unsigned MaxOffset = 0;
  for (auto [Idx, FixedEncoding, Int] : enumerate(FixedEncodings, Ints)) {
    if ((Idx & 7) == 7)
      OS << "\n  ";

    // If the entry fit in the table, just emit it.
    if ((FixedEncoding & Mask) == FixedEncoding) {
      OS << "0x" << Twine::utohexstr(FixedEncoding) << ", ";
      continue;
    }

    TypeSigTy TypeSig = ComputeTypeSignature(Int);
    unsigned Offset = LongEncodingTable.get(TypeSig);
    MaxOffset = std::max(MaxOffset, Offset);

    // Otherwise, emit the offset into the long encoding table.  We emit it this
    // way so that it is easier to read the offset in the .def file.
    OS << formatv("(1U<<{}) | {}, ", MSBPosition, Offset);
  }

  OS << "0\n};\n\n";

  // verify that all offsets will fit in 16/32 bits.
  if ((MaxOffset & Mask) != MaxOffset)
    PrintFatalError("Offset of long encoding table exceeds encoding bits");

  // Emit the shared table of register lists.
  OS << "static constexpr unsigned char IIT_LongEncodingTable[] = {\n";
  if (!LongEncodingTable.empty())
    LongEncodingTable.emit(
        OS, [](raw_ostream &OS, unsigned char C) { OS << (unsigned)C; });
  OS << "  255\n};\n";
}

/// Returns the effective MemoryEffects for intrinsic \p Int.
static MemoryEffects getEffectiveME(const CodeGenIntrinsic &Int) {
  MemoryEffects ME = Int.ME;
  // TODO: IntrHasSideEffects should affect not only readnone intrinsics.
  if (ME.doesNotAccessMemory() && Int.hasSideEffects)
    ME = MemoryEffects::unknown();
  return ME;
}

/// Returns true if \p Int has a non-empty set of function attributes.
static bool hasFnAttributes(const CodeGenIntrinsic &Int) {
  return !Int.FnAttributes.empty() ||
         getEffectiveME(Int) != MemoryEffects::unknown();
}

using ArgAttrSet = SmallVector<CodeGenIntrinsic::ArgAttribute, 0>;

namespace {
/// The function attributes and effective memory effects of an intrinsic.
struct FnAttrSet {
  SmallVector<const Record *, 8> Attrs;
  MemoryEffects ME;

  explicit FnAttrSet(const CodeGenIntrinsic &Int)
      : Attrs(Int.FnAttributes), ME(getEffectiveME(Int)) {}

  bool operator<(const FnAttrSet &RHS) const {
    if (Attrs != RHS.Attrs) {
      return std::lexicographical_compare(Attrs.begin(), Attrs.end(),
                                          RHS.Attrs.begin(), RHS.Attrs.end(),
                                          LessRecordByID());
    }

    return ME.toIntValue() < RHS.ME.toIntValue();
  }

  bool empty() const { return Attrs.empty() && ME == MemoryEffects::unknown(); }
};
} // namespace

static void printArgAttributes(raw_ostream &OS, const ArgAttrSet &Attrs) {
  assert(is_sorted(Attrs) && "Argument attributes are not sorted");
  for (const CodeGenIntrinsic::ArgAttribute &Attr : Attrs) {
    StringRef AttrName = Attr.Attr->getName();
    if (Attr.Attr->isSubClassOf("IntAttr")) {
      OS.indent(6) << formatv(
          "Attribute::get(C, Attribute::{}, uint64_t({})),\n", AttrName,
          Attr.Value);
    } else if (Attr.Attr->isSubClassOf("ConstantRangeAttr")) {
      // This allows implicitTrunc because the range may only fit the
      // type based on rules implemented in the IR verifier. E.g. the
      // [-1, 1] range for ucmp/scmp intrinsics requires a minimum i2 type.
      // Give the verifier a chance to diagnose this instead of asserting
      // here.
      OS.indent(6) << formatv(
          "Attribute::get(C, Attribute::{}, "
          "ConstantRange(APInt(BitWidth, {}, /*isSigned=*/true, "
          "/*implicitTrunc=*/true), APInt(BitWidth, {}, "
          "/*isSigned=*/true, /*implicitTrunc=*/true))),\n",
          AttrName, (int64_t)Attr.Value, (int64_t)Attr.Value2);
    } else {
      OS.indent(6) << formatv("Attribute::get(C, Attribute::{}),\n", AttrName);
    }
  }
}

static void printFnAttributes(raw_ostream &OS, const FnAttrSet &FnAttrs) {
  for (const Record *Attr : FnAttrs.Attrs) {
    OS.indent(6) << formatv("Attribute::get(C, Attribute::{}),\n",
                            Attr->getName());
  }

  if (FnAttrs.ME != MemoryEffects::unknown()) {
    OS.indent(6) << formatv("// {}\n", FnAttrs.ME);
    OS.indent(6) << formatv("Attribute::getWithMemoryEffects(C, "
                            "MemoryEffects::createFromIntValue({})),\n",
                            FnAttrs.ME.toIntValue());
  }
}

/// EmitAttributes - This emits the Intrinsic::getAttributes method.
void IntrinsicEmitter::EmitAttributes(const CodeGenIntrinsicTable &Ints,
                                      raw_ostream &OS) {
  IfDefEmitter IfDef(OS, "GET_INTRINSIC_ATTRIBUTES");

  // Compute unique argument attribute sets, function attribute sets, and the
  // argument attribute sequence of each intrinsic.
  //
  // For a given intrinsic, its attributes are constructed by populating the
  // local array `AS` below with its non-empty argument attributes followed by
  // function attributes if any. Each argument attribute is constructed as:
  //
  //   getIntrinsicArgAttributeSet(C, ArgAttrID, FT->getContainedType(ArgNo));
  //
  // The sequences for all intrinsics are concatenated into one large table,
  // and for each intrinsic we remember the starting index and number of
  // entries of its slice, so that we can build the attribute list for an
  // intrinsic without using a switch-case.
  using ArgNoAttrIDPair = std::pair<uint16_t, uint16_t>;
  AttributeSetTable<ArgAttrSet> ArgAttrSets;
  AttributeSetTable<FnAttrSet> FnAttrSets;
  std::vector<StringRef> FnAttrSetNames;
  AttributeSequenceTable<ArgNoAttrIDPair> ArgAttrSeqs;
  std::vector<std::pair<unsigned, unsigned>> IntrinsicAttrIDs;

  // Find the max number of attributes to create the local array.
  unsigned MaxNumAttrs = 0;
  for (const CodeGenIntrinsic &Int : Ints) {
    AttributeSequenceTable<ArgNoAttrIDPair>::Sequence Seq;
    for (const auto &[ArgNo, Attrs] : enumerate(Int.ArgumentAttributes)) {
      if (Attrs.empty())
        continue;

      uint16_t ArgAttrID = ArgAttrSets.add(ArgAttrSet(Attrs));
      Seq.emplace_back((uint16_t)ArgNo, ArgAttrID);
    }

    unsigned NumAttrs = Seq.size() + hasFnAttributes(Int);
    MaxNumAttrs = std::max(MaxNumAttrs, NumAttrs);
    unsigned SeqID = ArgAttrSeqs.add(std::move(Seq));
    unsigned FnAttrID = ~0U;
    if (hasFnAttributes(Int)) {
      FnAttrID = FnAttrSets.add(FnAttrSet(Int));
      if (FnAttrID == FnAttrSetNames.size())
        FnAttrSetNames.push_back(Int.Name);
    }

    IntrinsicAttrIDs.emplace_back(FnAttrID, SeqID);
  }

  ArgAttrSeqs.layout();

  if (ArgAttrSeqs.size() >= std::numeric_limits<uint16_t>::max())
    PrintFatalError("Size of ArgAttrIdTable exceeds supported limit");

  OS << R"(// Add parameter attributes that are not common to all intrinsics.
static AttributeSet getIntrinsicArgAttributeSet(LLVMContext &C, unsigned ID,
                                                Type *ArgType) {
  unsigned BitWidth = ArgType->getScalarSizeInBits();
  switch (ID) {
  default: llvm_unreachable("Invalid attribute set number");)";
  ArgAttrSets.emitCases(OS, printArgAttributes);
  OS << R"(
  }
} // getIntrinsicArgAttributeSet
)";

  OS << R"(
static AttributeSet getIntrinsicFnAttributeSet(LLVMContext &C, unsigned ID) {
  switch (ID) {
    default: llvm_unreachable("Invalid attribute set number");)";
  FnAttrSets.emitCases(
      OS, printFnAttributes,
      [&](raw_ostream &OS, unsigned ID) { OS << FnAttrSetNames[ID]; });
  OS << R"(
  }
} // getIntrinsicFnAttributeSet)";

  const uint8_t UniqAttributesBitSize =
      Log2_32_Ceil(ArgAttrSeqs.numSequences());
  // Note, max value is used to indicate no function attributes.
  const uint8_t UniqFnAttributesBitSize = Log2_32_Ceil(FnAttrSets.size() + 1);
  const uint32_t NoFunctionAttrsID =
      maskTrailingOnes<uint32_t>(UniqFnAttributesBitSize);
  uint8_t AttributesMapDataBitSize =
      PowerOf2Ceil(UniqAttributesBitSize + UniqFnAttributesBitSize);
  if (AttributesMapDataBitSize < 8)
    AttributesMapDataBitSize = 8;
  else if (AttributesMapDataBitSize > 64)
    PrintFatalError("Packed ID of IntrinsicsToAttributesMap exceeds 64b!");

  // Assign a packed ID for each intrinsic. The lower bits will be its
  // argument attribute sequence ID and the upper bits its function attribute
  // set ID.
  OS << formatv("\nstatic constexpr uint{}_t IntrinsicsToAttributesMap[] = {{",
                AttributesMapDataBitSize);
  for (const auto &[Int, IDs] : zip_equal(Ints, IntrinsicAttrIDs)) {
    auto [FnAttrID, SeqID] = IDs;
    uint32_t FnAttrIndex = FnAttrID == ~0U ? NoFunctionAttrsID : FnAttrID;
    OS << formatv("\n    {} << {} | {}, // {}", FnAttrIndex,
                  UniqAttributesBitSize, SeqID, Int.Name);
  }

  OS << R"(
}; // IntrinsicsToAttributesMap
)";

  // Emit the 2 tables (flattened ArgNo, ArgAttrID) and ArgAttributesInfoTable.
  OS << formatv(R"(
namespace {{
struct ArgNoAttrIDPair {{
  uint16_t ArgNo, ArgAttrID;
};
} // namespace

// Number of entries: {}
static constexpr ArgNoAttrIDPair ArgAttrIdTable[] = {{
)",
                ArgAttrSeqs.size());

  ArgAttrSeqs.emitEntries(OS, [](raw_ostream &OS, ArgNoAttrIDPair Elem) {
    OS << formatv("{{{}, {}}", Elem.first, Elem.second);
  });

  OS << formatv(R"(}; // ArgAttrIdTable

namespace {{
struct ArgAttributesInfo {{
  uint16_t StartIndex;
  uint16_t NumAttrs;
};
} // namespace

// Number of entries: {}
static constexpr ArgAttributesInfo ArgAttributesInfoTable[] = {{
)",
                ArgAttrSeqs.numSequences());

  ArgAttrSeqs.emitInfo(OS);
  OS << "}; // ArgAttributesInfoTable\n";

  // Now emit the Intrinsic::getAttributes function. This will first map
  // from intrinsic ID -> argument attribute sequence ID and function attribute
  // set ID (using the IntrinsicsToAttributesMap table). Then it will use the
  // sequence ID to construct all the argument attributes (using the
  // ArgAttributesInfoTable and ArgAttrIdTable) and then add on the function
  // attributes if any.
  OS << formatv(R"(

template <typename IDTy>
inline std::pair<uint32_t, uint32_t> unpackID(const IDTy PackedID) {{
  constexpr uint8_t UniqAttributesBitSize = {};
  const uint32_t FnAttrID = PackedID >> UniqAttributesBitSize;
  const uint32_t ArgAttrID = PackedID &
    maskTrailingOnes<uint32_t>(UniqAttributesBitSize);
  return {{FnAttrID, ArgAttrID};
}

AttributeList Intrinsic::getAttributes(LLVMContext &C, ID id,
                                       FunctionType *FT) {{
  if (id == 0)
    return AttributeList();
  auto [FnAttrID, ArgAttrID] = unpackID(IntrinsicsToAttributesMap[id - 1]);
  using PairTy = std::pair<unsigned, AttributeSet>;
  alignas(PairTy) char ASStorage[sizeof(PairTy) * {}];
  PairTy *AS = reinterpret_cast<PairTy *>(ASStorage);

  // Construct an ArrayRef for easier range checking.
  ArrayRef<ArgAttributesInfo> ArgAttributesInfoTableAR(ArgAttributesInfoTable);
  if (ArgAttrID >= ArgAttributesInfoTableAR.size())
    llvm_unreachable("Invalid arguments attribute ID");

  auto [StartIndex, NumAttrs] = ArgAttributesInfoTableAR[ArgAttrID];
  for (unsigned Idx = 0; Idx < NumAttrs; ++Idx) {{
    auto [ArgNo, ArgAttrID] = ArgAttrIdTable[StartIndex + Idx];
    AS[Idx] = {{ArgNo,
        getIntrinsicArgAttributeSet(C, ArgAttrID, FT->getContainedType(ArgNo))};
  }
  if (FnAttrID != {}) {
    AS[NumAttrs++] = {{AttributeList::FunctionIndex,
                      getIntrinsicFnAttributeSet(C, FnAttrID)};
  }
  return AttributeList::get(C, ArrayRef(AS, NumAttrs));
}

AttributeSet Intrinsic::getFnAttributes(LLVMContext &C, ID id) {{
  if (id == 0)
    return AttributeSet();
  auto [FnAttrID, _] = unpackID(IntrinsicsToAttributesMap[id - 1]);
  if (FnAttrID == {})
    return AttributeSet();
  return getIntrinsicFnAttributeSet(C, FnAttrID);
}
)",
                UniqAttributesBitSize, MaxNumAttrs, NoFunctionAttrsID,
                NoFunctionAttrsID);
}

void IntrinsicEmitter::EmitImmArgRangeSetChecks(
    const CodeGenIntrinsicTable &Ints, raw_ostream &OS) {
  using ImmArgRangeSet = CodeGenIntrinsic::ImmArgRangeSet;
  struct RangeSetInfo {
    uint32_t ArgNo;
    uint32_t RangesStart;
    uint32_t NumRanges;
  };
  struct RangeSetListInfo {
    uint32_t RangeSetsStart;
    uint32_t NumRangeSets;
  };

  SequenceToOffsetTable<ImmArgRangeSet::RangeList> RangeTable(
      /*Terminator=*/std::nullopt);

  for (const CodeGenIntrinsic &Int : Ints) {
    for (const ImmArgRangeSet &RangeSet : Int.ImmArgRangeSets)
      RangeTable.add(RangeSet.Ranges);
  }

  IfDefEmitter IfDef(OS, "GET_INTRINSIC_IMMARG_RANGE_SET_CHECKS");
  if (RangeTable.empty()) {
    OS << R"(
bool Intrinsic::isImmArgValueInRangeSet(ID IID, unsigned ArgIdx,
                                        const APInt &Value) {
  return true;
}
)";
    return;
  }

  RangeTable.layout();

  std::vector<RangeSetInfo> RangeSetInfos;
  std::vector<RangeSetListInfo> PerIntrinsicRangeSetInfos;
  PerIntrinsicRangeSetInfos.reserve(Ints.size() + 1);
  PerIntrinsicRangeSetInfos.push_back({0, 0}); // not_intrinsic

  for (const CodeGenIntrinsic &Int : Ints) {
    uint32_t Start = static_cast<uint32_t>(RangeSetInfos.size());
    for (const ImmArgRangeSet &RangeSet : Int.ImmArgRangeSets)
      RangeSetInfos.push_back({RangeSet.ArgNo, RangeTable.get(RangeSet.Ranges),
                               static_cast<uint32_t>(RangeSet.Ranges.size())});
    PerIntrinsicRangeSetInfos.push_back(
        {Start, static_cast<uint32_t>(Int.ImmArgRangeSets.size())});
  }

  OS << R"(
namespace {
struct ImmArgRange {
  int64_t Lower, Upper;
};

struct ImmArgRangeSet {
  uint32_t ArgIdx;
  uint32_t RangesStart;
  uint32_t NumRanges;
};

struct ImmArgRangeSetList {
  uint32_t RangeSetsStart;
  uint32_t NumRangeSets;
};
} // namespace

static constexpr ImmArgRange ImmArgRangeTable[] = {
)";
  RangeTable.emit(OS, [](raw_ostream &OS, ImmArgRangeSet::Range Elem) {
    OS << "{" << Elem.first << ", " << Elem.second << "}";
  });
  OS << R"(}; // ImmArgRangeTable

static constexpr ImmArgRangeSet ImmArgRangeSetTable[] = {
)";
  for (const RangeSetInfo &Info : RangeSetInfos)
    OS << "  {" << Info.ArgNo << ", " << Info.RangesStart << ", "
       << Info.NumRanges << "},\n";
  OS << R"(}; // ImmArgRangeSetTable

static constexpr ImmArgRangeSetList ImmArgRangeSetListTable[] = {
)";
  for (const auto &[Idx, Infos] : enumerate(PerIntrinsicRangeSetInfos)) {
    OS << "  {" << Infos.RangeSetsStart << ", " << Infos.NumRangeSets << "},";
    if (Idx == 0)
      OS << " // not_intrinsic\n";
    else
      OS << " // " << Ints[Idx - 1].Name << "\n";
  }
  OS << R"(}; // ImmArgRangeSetListTable

static bool isValueInImmArgRange(const ImmArgRange &Range,
                                 const APInt &Value) {
  unsigned BitWidth = Value.getBitWidth();
  return ConstantRange(
             APInt(BitWidth, Range.Lower, /*isSigned=*/true,
                   /*implicitTrunc=*/true),
             APInt(BitWidth, Range.Upper, /*isSigned=*/true,
                   /*implicitTrunc=*/true))
      .contains(Value);
}

bool Intrinsic::isImmArgValueInRangeSet(ID IID, unsigned ArgIdx,
                                        const APInt &Value) {
  if (IID >= Intrinsic::num_intrinsics)
    return true;

  const ImmArgRangeSetList &List = ImmArgRangeSetListTable[IID];
  ArrayRef<ImmArgRangeSet> RangeSets(
      ImmArgRangeSetTable + List.RangeSetsStart, List.NumRangeSets);
  for (const ImmArgRangeSet &RangeSet : RangeSets) {
    if (RangeSet.ArgIdx != ArgIdx)
      continue;

    ArrayRef<ImmArgRange> Ranges(ImmArgRangeTable + RangeSet.RangesStart,
                                 RangeSet.NumRanges);
    for (const ImmArgRange &Range : Ranges) {
      if (isValueInImmArgRange(Range, Value))
        return true;
    }
    return false;
  }
  return true;
}
)";
}

void IntrinsicEmitter::EmitIntrinsicToPrettyPrintTable(
    const CodeGenIntrinsicTable &Ints, raw_ostream &OS) {
  EmitIntrinsicBitTable(Ints, OS, "GET_INTRINSIC_PRETTY_PRINT_TABLE", "PPTable",
                        "Intrinsic ID to pretty print bitset.",
                        [](const CodeGenIntrinsic &Int) {
                          return !Int.PrettyPrintFunctions.empty();
                        });
}

void IntrinsicEmitter::EmitPrettyPrintArguments(
    const CodeGenIntrinsicTable &Ints, raw_ostream &OS) {
  IfDefEmitter IfDef(OS, "GET_INTRINSIC_PRETTY_PRINT_ARGUMENTS");
  OS << R"(
void Intrinsic::printImmArg(ID IID, unsigned ArgIdx, raw_ostream &OS, const Constant *ImmArgVal) {
  using namespace Intrinsic;
  switch (IID) {
)";

  for (const CodeGenIntrinsic &Int : Ints) {
    if (Int.PrettyPrintFunctions.empty())
      continue;

    OS << "  case " << Int.EnumName << ":\n";
    OS << "    switch (ArgIdx) {\n";
    for (const auto [ArgIdx, ArgName, FuncName] : Int.PrettyPrintFunctions) {
      OS << "    case " << ArgIdx << ":\n";
      if (!ArgName.empty())
        OS << "      OS << \"" << ArgName << "=\";\n";
      if (!FuncName.empty()) {
        OS << "      ";
        if (!Int.TargetPrefix.empty())
          OS << Int.TargetPrefix << "::";
        OS << FuncName << "(OS, ImmArgVal);\n";
      }
      OS << "      return;\n";
    }
    OS << "    }\n";
    OS << "    break;\n";
  }
  OS << R"(  default:
    break;
  }
})";
}

void IntrinsicEmitter::EmitDefaultArgValuesTable(
    const CodeGenIntrinsicTable &Ints, raw_ostream &OS) {
  // Sequences are [NumDefaults << 32 | FirstDefault, values...].
  using Sequence = SmallVector<uint64_t, 8>;

  SequenceToOffsetTable<Sequence> Table;
  SmallVector<Sequence> PerIntrinsic;
  PerIntrinsic.reserve(Ints.size());

  for (const CodeGenIntrinsic &Int : Ints) {
    if (Int.ParamDefaultValues.empty()) {
      PerIntrinsic.push_back({});
      continue;
    }

    unsigned FirstDefault = 0;
    for (size_t j = 0U, N = Int.ParamDefaultValues.size(); j < N; ++j) {
      if (Int.ParamDefaultValues[j].has_value()) {
        FirstDefault = j;
        break;
      }
    }
    unsigned NumDefaults =
        static_cast<unsigned>(Int.ParamDefaultValues.size()) - FirstDefault;

    Sequence Seq;
    Seq.push_back((static_cast<uint64_t>(NumDefaults) << 32) | FirstDefault);
    for (size_t j = FirstDefault, N = Int.ParamDefaultValues.size(); j < N;
         ++j) {
      assert(Int.ParamDefaultValues[j].has_value() &&
             "Default block must be contiguous");
      Seq.push_back(*Int.ParamDefaultValues[j]);
    }
    Table.add(Seq);
    PerIntrinsic.push_back(std::move(Seq));
  }

  Table.layout();

  IfDefEmitter IfDef(OS, "GET_INTRINSIC_DEFAULT_ARG_VALUES");

  OS << "static constexpr uint64_t DefaultArgValuesTable[] = {\n";
  OS << "  0, // offset 0: sentinel for intrinsics without defaults\n";
  Table.emit(OS, [](raw_ostream &OS, uint64_t Val) { OS << "  " << Val; });
  OS << "};\n\n";

  OS << "static constexpr uint32_t DefaultArgValuesTableOffset[] = {\n";
  OS << "  0, // not_intrinsic\n";
  for (const Sequence &Seq : PerIntrinsic) {
    if (!Seq.empty())
      OS << "  " << (Table.get(Seq) + 1) << ",\n";
    else
      OS << "  0,\n";
  }
  OS << "};\n\n";

  OS << R"(
std::pair<unsigned, ArrayRef<uint64_t>>
Intrinsic::getAllDefaultArgValues(ID IID) {
  uint32_t Offset = DefaultArgValuesTableOffset[IID];
  uint64_t Header = DefaultArgValuesTable[Offset];
  uint32_t FirstDefault = Header & 0xFFFFFFFFu;
  uint32_t NumDefaults = (Header >> 32) & 0xFFFFFFFFu;
  if (NumDefaults == 0)
    return {0, {}};
  return {FirstDefault,
          ArrayRef(&DefaultArgValuesTable[Offset + 1], NumDefaults)};
}
)";
}

void IntrinsicEmitter::EmitIntrinsicToBuiltinMap(
    const CodeGenIntrinsicTable &Ints, bool IsClang, raw_ostream &OS) {
  StringRef CompilerName = IsClang ? "Clang" : "MS";
  StringRef UpperCompilerName = IsClang ? "CLANG" : "MS";

  // map<TargetPrefix, pair<map<BuiltinName, EnumName>, CommonPrefix>.
  // Note that we iterate over both the maps in the code below and both
  // iterations need to iterate in sorted key order. For the inner map, entries
  // need to be emitted in the sorted order of `BuiltinName` with `CommonPrefix`
  // rempved, because we use std::lower_bound to search these entries. For the
  // outer map as well, entries need to be emitted in sorter order of
  // `TargetPrefix` as we use std::lower_bound to search these entries.
  using BIMEntryTy =
      std::pair<std::map<StringRef, StringRef>, std::optional<StringRef>>;
  std::map<StringRef, BIMEntryTy> BuiltinMap;
  // EmitEnum assigns IDs in CodeGenIntrinsicTable order, so the last builtin
  // encountered has the greatest intrinsic enum value among all builtins.
  StringRef MaxBuiltinIntrinsicEnumName;

  for (const CodeGenIntrinsic &Int : Ints) {
    StringRef BuiltinName = IsClang ? Int.ClangBuiltinName : Int.MSBuiltinName;
    if (BuiltinName.empty())
      continue;
    MaxBuiltinIntrinsicEnumName = Int.EnumName;
    // Get the map for this target prefix.
    auto &[Map, CommonPrefix] = BuiltinMap[Int.TargetPrefix];

    if (!Map.try_emplace(BuiltinName, Int.EnumName).second)
      PrintFatalError(Int.TheDef->getLoc(),
                      "Intrinsic '" + Int.TheDef->getName() + "': duplicate " +
                          CompilerName + " builtin name!");

    // Update common prefix.
    if (!CommonPrefix) {
      // For the first builtin for this target, initialize the common prefix.
      CommonPrefix = BuiltinName;
      continue;
    }

    // Update the common prefix. Note that this assumes that `take_front` will
    // never set the `Data` pointer in CommonPrefix to nullptr.
    const char *Mismatch = mismatch(*CommonPrefix, BuiltinName).first;
    *CommonPrefix = CommonPrefix->take_front(Mismatch - CommonPrefix->begin());
  }

  // Populate the string table with target prefixes, common builtin prefixes,
  // and builtin name suffixes.
  StringToOffsetTable Table;
  for (const auto &[TargetPrefix, Entry] : BuiltinMap) {
    auto &[Map, CommonPrefix] = Entry;
    if (!TargetPrefix.empty()) {
      Table.GetOrAddStringOffset(TargetPrefix);
      Table.GetOrAddStringOffset(*CommonPrefix);
    }
    for (auto &[BuiltinName, EnumName] : Map) {
      StringRef Suffix = BuiltinName.substr(CommonPrefix->size());
      Table.GetOrAddStringOffset(Suffix);
    }
  }

  IfDefEmitter IfDef(
      OS,
      formatv("GET_LLVM_INTRINSIC_FOR_{}_BUILTIN", UpperCompilerName).str());
  OS << formatv(R"(
// Get the LLVM intrinsic that corresponds to a builtin. This is used by the
// C front-end. The builtin name is passed in as BuiltinName, and a target
// prefix (e.g. 'ppc') is passed in as TargetPrefix.
Intrinsic::ID
Intrinsic::getIntrinsicFor{}Builtin(StringRef TargetPrefix,
                                      StringRef BuiltinName) {{
  using namespace Intrinsic;
)",
                CompilerName);

  if (BuiltinMap.empty()) {
    OS << "return not_intrinsic;\n";
    return;
  }

  if (!Table.empty()) {
    Table.EmitStringTableDef(OS, "BuiltinNames");

    OS << R"(
  struct BuiltinNameEntry {
    uint32_t StrTabOffset;

    const char *getName() const { return BuiltinNames[StrTabOffset].data(); }
    bool operator<(StringRef RHS) const {
      return strncmp(getName(), RHS.data(), RHS.size()) < 0;
    }
  };
  static_assert(sizeof(BuiltinNameEntry) == sizeof(uint32_t),
                "BuiltinNameEntry must remain packed");
  static_assert(sizeof(BuiltinNamesStorage) <=
                    uint64_t(uint32_t(-1)) + 1,
                "builtin name offsets do not fit in uint32_t");
)";
  }

  // Emit builtin name offsets for all targets in map order.
  bool HasTargetIndependentBuiltins = false;
  StringRef TargetIndepndentCommonPrefix;
  size_t TargetIndependentIntrinsicIDOffset = 0;
  size_t TargetIndependentBuiltinCount = 0;
  size_t IntrinsicIDOffset = 0;
  size_t MaxTargetBuiltinCount = 0;
  OS << "  static constexpr BuiltinNameEntry BuiltinNameEntries[] = {\n";
  for (const auto &[TargetPrefix, Entry] : BuiltinMap) {
    const auto &[Map, CommonPrefix] = Entry;
    if (!TargetPrefix.empty()) {
      OS << formatv("  // Builtins for {0}.\n", TargetPrefix);
    } else {
      OS << "  // Target independent builtins.\n";
      HasTargetIndependentBuiltins = true;
      TargetIndepndentCommonPrefix = *CommonPrefix;
      TargetIndependentIntrinsicIDOffset = IntrinsicIDOffset;
      TargetIndependentBuiltinCount = Map.size();
    }

    for (const auto &[BuiltinName, EnumName] : Map) {
      StringRef Suffix = BuiltinName.substr(CommonPrefix->size());
      OS << "    {" << *Table.GetStringOffset(Suffix) << "}, // " << BuiltinName
         << "\n";
    }
    if (!TargetPrefix.empty())
      MaxTargetBuiltinCount = std::max(MaxTargetBuiltinCount, Map.size());
    IntrinsicIDOffset += Map.size();
  }
  OS << "  };\n";
  OS << formatv(R"(  static_assert({0} <= uint16_t(-1),
                "target builtin count does not fit in TargetEntry");
)",
                MaxTargetBuiltinCount);

  OS << "  static constexpr uint16_t BuiltinIntrinsicIDs[] = {\n";
  for (const auto &[TargetPrefix, Entry] : BuiltinMap)
    for (const auto &[BuiltinName, EnumName] : Entry.first)
      OS << "    " << EnumName << ", // " << BuiltinName << "\n";
  OS << "  };\n";
  OS << formatv(R"(  static_assert({0} <= uint16_t(-1),
                "builtin intrinsic IDs do not fit in uint16_t");
)",
                MaxBuiltinIntrinsicEnumName);
  OS << R"(  static_assert(std::size(BuiltinNameEntries) ==
                    std::size(BuiltinIntrinsicIDs),
                "builtin name and ID tables must have the same size");
  static_assert(std::size(BuiltinIntrinsicIDs) <=
                    uint32_t(uint16_t(-1)) + 1,
                "builtin ID offsets do not fit in TargetEntry");

)";

  // After emitting the builtin tables for all targets, emit a lookup table for
  // all targets. We will use binary search, similar to the table for builtin
  // names to lookup into this table.
  OS << R"(
  struct TargetEntry {
    uint32_t TargetPrefixOffset;
    uint16_t EntryOffset;
    uint16_t NumEntries;
    uint32_t CommonPrefixOffset;

    StringRef getTargetPrefix() const {
      return BuiltinNames[TargetPrefixOffset];
    }
    StringRef getCommonPrefix() const {
      return BuiltinNames[CommonPrefixOffset];
    }
    bool operator<(StringRef RHS) const {
      return getTargetPrefix() < RHS;
    };
  };
  static_assert(sizeof(TargetEntry) == 3 * sizeof(uint32_t),
                "TargetEntry must remain packed");
  static constexpr TargetEntry TargetTable[] = {
)";
  IntrinsicIDOffset = 0;
  for (const auto &[TargetPrefix, Entry] : BuiltinMap) {
    const auto &[Map, CommonPrefix] = Entry;
    if (TargetPrefix.empty()) {
      IntrinsicIDOffset += Map.size();
      continue;
    }
    OS << "    {" << *Table.GetStringOffset(TargetPrefix) << ", "
       << IntrinsicIDOffset << ", " << Map.size() << ", "
       << *Table.GetStringOffset(*CommonPrefix) << "},\n";
    IntrinsicIDOffset += Map.size();
  }
  OS << "  };\n";

  // Now for the actual lookup, first check the target independent table if
  // we emitted one.
  if (HasTargetIndependentBuiltins) {
    OS << formatv(
        R"(
  // Check if it's a target independent builtin.
  // Copy the builtin name so we can use it in consume_front without clobbering
  // if for the lookup in the target specific table.
  StringRef Suffix = BuiltinName;
  if (Suffix.consume_front("{}")) {{
    ArrayRef<BuiltinNameEntry> Names(BuiltinNameEntries + {}, {});
    auto II = llvm::lower_bound(Names, Suffix);
    if (II != Names.end() && II->getName() == Suffix)
      return static_cast<ID>(BuiltinIntrinsicIDs[{} +
                                                 (II - Names.begin())]);
  }
)",
        TargetIndepndentCommonPrefix, TargetIndependentIntrinsicIDOffset,
        TargetIndependentBuiltinCount, TargetIndependentIntrinsicIDOffset);
  }

  // If a target independent builtin was not found, lookup the target specific.
  OS << R"(
  auto TI = lower_bound(TargetTable, TargetPrefix);
  if (TI == std::end(TargetTable) ||
      TI->getTargetPrefix() != TargetPrefix)
    return not_intrinsic;
  // This is the last use of BuiltinName, so no need to copy before using it in
  // consume_front.
  if (!BuiltinName.consume_front(TI->getCommonPrefix()))
    return not_intrinsic;
  ArrayRef<BuiltinNameEntry> TargetNames(BuiltinNameEntries + TI->EntryOffset,
                                         TI->NumEntries);
  auto II = llvm::lower_bound(TargetNames, BuiltinName);
  if (II == TargetNames.end() || II->getName() != BuiltinName)
    return not_intrinsic;
  return static_cast<ID>(BuiltinIntrinsicIDs[TI->EntryOffset +
                                             (II - TargetNames.begin())]);
}
)";
}

static TableGen::Emitter::OptClass<IntrinsicEmitterOpt</*Enums=*/true>>
    X("gen-intrinsic-enums", "Generate intrinsic enums");

static TableGen::Emitter::OptClass<IntrinsicEmitterOpt</*Enums=*/false>>
    Y("gen-intrinsic-impl", "Generate intrinsic implementation code");
