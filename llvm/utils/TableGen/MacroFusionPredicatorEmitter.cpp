//===------ MacroFusionPredicatorEmitter.cpp - Generator for Fusion ------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===---------------------------------------------------------------------===//
//
// This backend expands FusionFor records into predicates for the MacroFusion
// DAG mutation. The generated header has separate sections for declarations
// and implementations. The implementations call common CodeGen helpers.
// Select the sections with GET_<TargetName>_MACRO_FUSION_PRED_DECL
// or GET_<TargetName>_MACRO_FUSION_PRED_IMPL.
//
// The generated predicator has the following shape. Angle brackets mark
// code expanded from the FusionFor record.
//
//   STATISTIC(Num<Name>PreRA, "Times <Name> Triggered (pre-ra)");
//   STATISTIC(Num<Name>PostRA, "Times <Name> Triggered (post-ra)");
//
//   bool is<Name>(const TargetInstrInfo &TII, const TargetSubtargetInfo &STI,
//                const MachineInstr *FirstMI, const MachineInstr &SecondMI,
//                const SDep *Dep) {
//     if (<stage disabled by RunPreRA or RunPostRA>)
//       return false;
//     if (!<SecondPred matches SecondMI>)
//       return false;
//     if (!FirstMI) // Anchor probe.
//       return true;
//     if (isNonDataDep(Dep)) // Emitted when AllowNonDataDep is false.
//       return false;
//     if (!<FirstPred matches *FirstMI>)
//       return false;
//     auto &MRI = SecondMI.getMF()->getRegInfo();
//     if (!<all Predicates match the pair>)
//       return false;
//     <increment Num<Name>PreRA or Num<Name>PostRA>;
//     return true;
//   }
//
// Each enabled scheduling stage gets a STATISTIC counter. A single-stage
// rule checks NoVRegs in the stage guard. A rule enabled in both stages uses
// NoVRegs to select the counter. The counter records successful pair matches
// before the scheduler attempts to fuse the pair. Anchor probes return before
// the pair checks and the counter increment. In builds with statistics
// enabled, -stats reports these counters.
//
//===---------------------------------------------------------------------===//

#include "Common/CodeGenTarget.h"
#include "Common/PredicateExpander.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/TableGen/CodeGenHelpers.h"
#include "llvm/TableGen/Error.h"
#include "llvm/TableGen/Record.h"
#include "llvm/TableGen/TableGenBackend.h"
#include <limits>
#include <optional>
#include <utility>

using namespace llvm;

namespace {
void emitMCInstPredicate(const Record *Predicate, StringRef MI,
                         PredicateExpander &PE, raw_ostream &OS,
                         unsigned Indent = 2) {
  OS.indent(Indent) << "{\n";
  OS.indent(Indent + 2) << "[[maybe_unused]] const MachineInstr *MI = " << MI
                        << ";\n";
  OS.indent(Indent + 2) << "if (";
  PE.setNegatePredicate(true);
  PE.getIndent() = Indent / 2 + 2;
  PE.expandPredicate(OS, Predicate);
  OS << ")\n";
  OS.indent(Indent + 2) << "  return false;\n";
  OS.indent(Indent) << "}\n";
}

// Return a bound on the possible opcodes. An empty set means the predicate
// cannot match. std::nullopt means there is no known bound.
std::optional<SmallVector<const Record *>>
getMatchingOpcodes(const Record *Predicate) {
  if (Predicate->isSubClassOf("CheckOpcode")) {
    auto Opcodes = Predicate->getValueAsListOfDefs("ValidOpcodes");
    return SmallVector<const Record *>(Opcodes.begin(), Opcodes.end());
  }
  if (Predicate->isSubClassOf("MCFalse"))
    return SmallVector<const Record *>();

  if (Predicate->isSubClassOf("CheckAll")) {
    std::optional<SmallVector<const Record *>> Opcodes;
    for (const Record *Child : Predicate->getValueAsListOfDefs("Predicates")) {
      auto ChildOpcodes = getMatchingOpcodes(Child);
      if (!ChildOpcodes)
        continue;
      if (Opcodes)
        llvm::erase_if(*Opcodes, [&](const Record *Opcode) {
          return !llvm::is_contained(*ChildOpcodes, Opcode);
        });
      else
        Opcodes = std::move(ChildOpcodes);
    }
    return Opcodes;
  }
  if (Predicate->isSubClassOf("CheckAny")) {
    SmallVector<const Record *> Opcodes;
    for (const Record *Child : Predicate->getValueAsListOfDefs("Predicates")) {
      auto ChildOpcodes = getMatchingOpcodes(Child);
      if (!ChildOpcodes)
        return std::nullopt;
      Opcodes.append(*ChildOpcodes);
    }
    return Opcodes;
  }
  return std::nullopt;
}

class FusionPredicateEmitter {
  enum class Side { First, Second };
  struct OperandRef {
    Side InstSide;
    unsigned Index;

    StringRef getInstr() const {
      return InstSide == Side::First ? "*FirstMI" : "SecondMI";
    }
  };

  const CodeGenTarget &Target;
  const Record *Fusion;
  PredicateExpander &PE;
  raw_ostream &OS;

  OperandRef getOperand(const Record *Operand) const;
  void emitOperandRef(OperandRef Operand, std::optional<Side> CommuteSide);
  void emitPredicate(const Record *Predicate, unsigned Indent,
                     std::optional<Side> CommuteSide);
  void emitCommute(const Record *Predicate, unsigned Indent);

public:
  FusionPredicateEmitter(const CodeGenTarget &Target, const Record *Fusion,
                         PredicateExpander &PE, raw_ostream &OS)
      : Target(Target), Fusion(Fusion), PE(PE), OS(OS) {}

  void emitPredicates(ArrayRef<const Record *> Predicates, unsigned Indent = 2,
                      std::optional<Side> CommuteSide = std::nullopt);
};

FusionPredicateEmitter::OperandRef
FusionPredicateEmitter::getOperand(const Record *Operand) const {
  Side InstSide =
      Operand->getValueAsBit("IsFirst") ? Side::First : Side::Second;

  bool HasIndex = !Operand->isValueUnset("Index");
  bool HasName = !Operand->isValueUnset("Name");
  if (HasIndex == HasName)
    PrintFatalError(Operand->getLoc(),
                    "expected one fusion operand index or name");
  if (HasIndex) {
    int64_t Index = Operand->getValueAsInt("Index");
    if (Index < 0 || Index > std::numeric_limits<unsigned>::max())
      PrintFatalError(Operand->getLoc(),
                      "fusion operand index is out of range");
    return {InstSide, static_cast<unsigned>(Index)};
  }

  StringRef Name = Operand->getValueAsString("Name");
  if (Name.empty())
    PrintFatalError(Operand->getLoc(), "empty fusion operand name");
  auto Opcodes = getMatchingOpcodes(Fusion->getValueAsDef(
      InstSide == Side::First ? "FirstPred" : "SecondPred"));
  if (!Opcodes)
    PrintFatalError(Operand->getLoc(),
                    "named fusion operand requires a bounded opcode set");
  if (Opcodes->empty())
    PrintFatalError(Operand->getLoc(),
                    "named fusion operand requires a non-empty opcode set");

  std::optional<unsigned> Index;
  for (const Record *Opcode : *Opcodes) {
    const CGIOperandList &Operands = Target.getInstruction(Opcode).Operands;
    auto OpIdx = Operands.findOperandNamed(Name);
    if (!OpIdx)
      PrintFatalError(Operand->getLoc(), "no fusion operand named '" + Name +
                                             "' in '" + Opcode->getName() +
                                             "'");
    const auto &Op = Operands[*OpIdx];
    if (Op.MINumOperands != 1)
      PrintFatalError(Operand->getLoc(),
                      "fusion operand '" + Name +
                          "' must occupy one machine operand");
    if (Index && *Index != Op.MIOperandNo)
      PrintFatalError(Operand->getLoc(),
                      "fusion operand '" + Name + "' has inconsistent indices");
    Index = Op.MIOperandNo;
  }
  return {InstSide, *Index};
}

void FusionPredicateEmitter::emitOperandRef(OperandRef Operand,
                                            std::optional<Side> CommuteSide) {
  OS << Operand.getInstr() << ", ";
  if (CommuteSide == Operand.InstSide)
    OS << "MacroFusionHelpers::getCommutedOperandIndex(" << Operand.Index
       << ", SrcOpIdx1, SrcOpIdx2)";
  else
    OS << Operand.Index;
}

void FusionPredicateEmitter::emitCommute(const Record *Predicate,
                                         unsigned Indent) {
  OperandRef Operand = getOperand(Predicate->getValueAsDef("Operand"));
  OS.indent(Indent) << "if (!MacroFusionHelpers::matchWithCommute(\n";
  OS.indent(Indent + 4) << "TII, " << Operand.getInstr() << ", "
                        << Operand.Index << ",\n";
  OS.indent(Indent + 4) << "[&]([[maybe_unused]] unsigned SrcOpIdx1,\n";
  OS.indent(Indent + 8) << "[[maybe_unused]] unsigned SrcOpIdx2) {\n";
  emitPredicates(Predicate->getValueAsListOfDefs("Predicates"), Indent + 6,
                 Operand.InstSide);
  OS.indent(Indent + 6) << "return true;\n";
  OS.indent(Indent + 4) << "}))\n";
  OS.indent(Indent + 2) << "return false;\n";
}

void FusionPredicateEmitter::emitPredicate(const Record *Predicate,
                                           unsigned Indent,
                                           std::optional<Side> CommuteSide) {
  bool IsSame = Predicate->isSubClassOf("SameReg");
  if (IsSame || Predicate->isSubClassOf("DifferentReg") ||
      Predicate->isSubClassOf("ImmLE")) {
    OperandRef LHS = getOperand(Predicate->getValueAsDef("LHS"));
    OperandRef RHS = getOperand(Predicate->getValueAsDef("RHS"));
    StringRef Check = IsSame ? "checkSameReg"
                      : Predicate->isSubClassOf("DifferentReg")
                          ? "checkDifferentReg"
                          : "checkImmLE";
    OS.indent(Indent) << "if (!MacroFusionHelpers::" << Check << "(\n";
    OS.indent(Indent + 4);
    emitOperandRef(LHS, CommuteSide);
    OS << ",\n";
    OS.indent(Indent + 4);
    emitOperandRef(RHS, CommuteSide);
    if (IsSame && Predicate->getValueAsBit("SkipVirtualLHS"))
      OS << ", /*SkipVirtualLHS=*/true";
    OS << "))\n";
    OS.indent(Indent + 2) << "return false;\n";
  } else if (Predicate->isSubClassOf("OneUseAt")) {
    OperandRef Operand = getOperand(Predicate->getValueAsDef("Operand"));
    OS.indent(Indent) << "if (!MacroFusionHelpers::checkOneUse(";
    emitOperandRef(Operand, CommuteSide);
    OS << ", MRI))\n";
    OS.indent(Indent + 2) << "return false;\n";
  } else if (Predicate->isSubClassOf("FusionAll")) {
    emitPredicates(Predicate->getValueAsListOfDefs("Predicates"), Indent,
                   CommuteSide);
  } else if (Predicate->isSubClassOf("FusionAny")) {
    OS.indent(Indent) << "if (![&] {\n";
    for (const Record *Child : Predicate->getValueAsListOfDefs("Predicates")) {
      OS.indent(Indent + 2) << "if ([&] {\n";
      emitPredicate(Child, Indent + 4, CommuteSide);
      OS.indent(Indent + 4) << "return true;\n";
      OS.indent(Indent + 2) << "}())\n";
      OS.indent(Indent + 4) << "return true;\n";
    }
    OS.indent(Indent + 2) << "return false;\n";
    OS.indent(Indent) << "}())\n";
    OS.indent(Indent + 2) << "return false;\n";
  } else if (CommuteSide.has_value()) {
    PrintFatalError(Predicate->getLoc(),
                    "expected an operand predicate inside WithCommute");
  } else if (Predicate->isSubClassOf("WithCommute")) {
    emitCommute(Predicate, Indent);
  } else if (Predicate->isSubClassOf("FusionPredicateWithFn")) {
    OS.indent(Indent) << "if (!" << Predicate->getValueAsString("Function")
                      << "(TII, STI, *FirstMI, SecondMI, Dep))\n";
    OS.indent(Indent + 2) << "return false;\n";
  } else if (Predicate->isSubClassOf("FusionInstPredicate")) {
    StringRef MI =
        Predicate->getValueAsBit("IsFirst") ? "FirstMI" : "&SecondMI";
    emitMCInstPredicate(Predicate->getValueAsDef("Predicate"), MI, PE, OS,
                        Indent);
  } else {
    PrintFatalError(Predicate->getLoc(),
                    "unsupported pair fusion predicate: " +
                        Predicate->getType()->getAsString());
  }
}

void FusionPredicateEmitter::emitPredicates(ArrayRef<const Record *> Predicates,
                                            unsigned Indent,
                                            std::optional<Side> CommuteSide) {
  for (const Record *Predicate : Predicates)
    emitPredicate(Predicate, Indent, CommuteSide);
}

class MacroFusionPredicatorEmitter {
  const CodeGenTarget Target;

  void emitMacroFusionDecl(ArrayRef<const Record *> Fusions, raw_ostream &OS);
  void emitMacroFusionImpl(ArrayRef<const Record *> Fusions,
                           PredicateExpander &PE, raw_ostream &OS);

public:
  MacroFusionPredicatorEmitter(const RecordKeeper &R) : Target(R) {}

  void run(raw_ostream &OS);
};
} // End anonymous namespace.

void MacroFusionPredicatorEmitter::emitMacroFusionDecl(
    ArrayRef<const Record *> Fusions, raw_ostream &OS) {
  IfDefEmitter IfDef(
      OS, ("GET_" + Target.getName() + "_MACRO_FUSION_PRED_DECL").str());
  NamespaceEmitter LlvmNS(OS, "llvm");

  for (const Record *Fusion : Fusions)
    OS << "bool is" << CodeGenTarget::getMacroFusionName(Fusion)
       << "(const TargetInstrInfo &, "
       << "const TargetSubtargetInfo &, const MachineInstr *, "
       << "const MachineInstr &, const SDep *);\n";
}

void MacroFusionPredicatorEmitter::emitMacroFusionImpl(
    ArrayRef<const Record *> Fusions, PredicateExpander &PE, raw_ostream &OS) {
  IfDefEmitter IfDef(
      OS, ("GET_" + Target.getName() + "_MACRO_FUSION_PRED_IMPL").str());
  OS << "#include \"llvm/CodeGen/MacroFusionHelpers.h\"\n\n";
  NamespaceEmitter LlvmNS(OS, "llvm");

  for (const Record *Fusion : Fusions) {
    StringRef Name = CodeGenTarget::getMacroFusionName(Fusion);
    bool RunPreRA = Fusion->getValueAsBit("RunPreRA");
    bool RunPostRA = Fusion->getValueAsBit("RunPostRA");

    if (!RunPreRA && !RunPostRA)
      PrintFatalError(Fusion->getLoc(),
                      "Fusion '" + Name +
                          "' must run in at least one of the pre-RA and "
                          "post-RA scheduling stages");

    // Emit the statistics that count how often this fusion is matched. The
    // pre-RA and post-RA schedulers both run MacroFusion, so a fusion that
    // runs in both stages keeps separate counters (distinguished below via the
    // `NoVRegs` property) to avoid conflating the two. A fusion that opts out
    // of a stage only needs the counter for the stage it actually runs in.
    if (RunPreRA)
      OS << "STATISTIC(Num" << Name << "PreRA, \"Times " << Name
         << " Triggered (pre-ra)\");\n";
    if (RunPostRA)
      OS << "STATISTIC(Num" << Name << "PostRA, \"Times " << Name
         << " Triggered (post-ra)\");\n";

    OS << "bool is" << Name << "(\n";
    OS.indent(4) << "const TargetInstrInfo &TII,\n";
    OS.indent(4) << "const TargetSubtargetInfo &STI,\n";
    OS.indent(4) << "const MachineInstr *FirstMI,\n";
    OS.indent(4) << "const MachineInstr &SecondMI, const SDep *Dep) {\n";

    // If the fusion opts out of a scheduling stage, bail out early when we are
    // running in that stage. The pre-RA scheduler still has virtual registers,
    // while the post-RA scheduler runs after they have been allocated.
    if (!RunPreRA) {
      OS.indent(2) << "if (!SecondMI.getMF()->getProperties().hasNoVRegs())\n";
      OS.indent(4) << "return false;\n";
    }
    if (!RunPostRA) {
      OS.indent(2) << "if (SecondMI.getMF()->getProperties().hasNoVRegs())\n";
      OS.indent(4) << "return false;\n";
    }

    emitMCInstPredicate(Fusion->getValueAsDef("SecondPred"), "&SecondMI", PE,
                        OS);
    OS.indent(2) << "if (!FirstMI)\n";
    OS.indent(4) << "return true;\n";
    if (!Fusion->getValueAsBit("AllowNonDataDep")) {
      OS.indent(2) << "if (isNonDataDep(Dep))\n";
      OS.indent(4) << "return false;\n";
    }
    emitMCInstPredicate(Fusion->getValueAsDef("FirstPred"), "FirstMI", PE, OS);
    OS.indent(2)
        << "[[maybe_unused]] auto &MRI = SecondMI.getMF()->getRegInfo();\n";
    FusionPredicateEmitter(Target, Fusion, PE, OS)
        .emitPredicates(Fusion->getValueAsListOfDefs("Predicates"));

    // Bump the statistic for the matched stage. When the fusion runs in both
    // stages we still have to tell them apart at runtime; otherwise the guard
    // above already established the stage, so a single counter suffices.
    if (RunPreRA && RunPostRA) {
      OS.indent(2) << "if (SecondMI.getMF()->getProperties().hasNoVRegs())\n";
      OS.indent(4) << "++Num" << Name << "PostRA;\n";
      OS.indent(2) << "else\n";
      OS.indent(4) << "++Num" << Name << "PreRA;\n";
    } else if (RunPreRA) {
      OS.indent(2) << "++Num" << Name << "PreRA;\n";
    } else {
      OS.indent(2) << "++Num" << Name << "PostRA;\n";
    }

    OS.indent(2) << "return true;\n";
    OS << "}\n";
  }
}

void MacroFusionPredicatorEmitter::run(raw_ostream &OS) {
  // Emit file header.
  emitSourceFileHeader("Macro Fusion Predicators", OS);

  PredicateExpander PE(Target.getName());
  PE.setByRef(false);
  PE.setExpandForMC(false);

  ArrayRef<const Record *> Fusions = Target.getMacroFusions();
  emitMacroFusionDecl(Fusions, OS);
  OS << "\n";
  emitMacroFusionImpl(Fusions, PE, OS);
}

static TableGen::Emitter::OptClass<MacroFusionPredicatorEmitter>
    X("gen-macro-fusion-pred", "Generate macro fusion predicators.");
