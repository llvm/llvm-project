//===- MIR2Vec.cpp - Implementation of MIR2Vec ---------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM
// Exceptions. See the LICENSE file for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file implements the MIR2Vec algorithm for Machine IR embeddings.
///
//===----------------------------------------------------------------------===//

#include "llvm/CodeGen/MIR2Vec.h"
#include "llvm/ADT/DepthFirstIterator.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/Statistic.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/CodeGen/MachinePassManager.h"
#include "llvm/CodeGen/TargetInstrInfo.h"
#include "llvm/IR/Module.h"
#include "llvm/InitializePasses.h"
#include "llvm/Pass.h"
#include "llvm/Support/Errc.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Target/TargetMachine.h"
#include <array>

using namespace llvm;
using namespace mir2vec;

#define DEBUG_TYPE "mir2vec"

STATISTIC(MIRVocabMissCounter,
          "Number of lookups to MIR entities not present in the vocabulary");
STATISTIC(MIRClasslessRegCounter,
          "Number of register operands with no register class");

namespace llvm {
namespace mir2vec {
cl::OptionCategory MIR2VecCategory("MIR2Vec Options");

// FIXME: Use a default vocab when not specified
static cl::opt<std::string>
    VocabFile("mir2vec-vocab-path",
              cl::desc("Path to the vocabulary file for MIR2Vec"), cl::init(""),
              cl::cat(MIR2VecCategory));
static cl::opt<float>
    OpcWeight("mir2vec-opc-weight", cl::init(1.0),
              cl::desc("Weight for machine opcode embeddings"),
              cl::cat(MIR2VecCategory));
static cl::opt<float>
    CommonOperandWeight("mir2vec-common-operand-weight", cl::init(1.0),
                        cl::desc("Weight for common operand embeddings"),
                        cl::cat(MIR2VecCategory));
static cl::opt<float>
    RegOperandWeight("mir2vec-reg-operand-weight", cl::init(1.0),
                     cl::desc("Weight for register operand embeddings"),
                     cl::cat(MIR2VecCategory));
cl::opt<MIR2VecKind> MIR2VecEmbeddingKind(
    "mir2vec-kind",
    cl::values(clEnumValN(MIR2VecKind::Symbolic, "symbolic",
                          "Generate symbolic embeddings for MIR")),
    cl::init(MIR2VecKind::Symbolic), cl::desc("MIR2Vec embedding kind"),
    cl::cat(MIR2VecCategory));

static cl::opt<bool> PrintAllVocabEntries(
    "mir2vec-print-all-vocab-entries", cl::init(false),
    cl::desc("Print all vocabulary entries including zero embeddings"),
    cl::cat(MIR2VecCategory));

} // namespace mir2vec
} // namespace llvm

//===----------------------------------------------------------------------===//
// Vocabulary
//===----------------------------------------------------------------------===//

MIRVocabulary::MIRVocabulary(VocabMap &&OpcodeMap, VocabMap &&CommonOperandMap,
                             VocabMap &&PhysicalRegisterMap,
                             VocabMap &&VirtualRegisterMap,
                             const TargetInstrInfo &TII,
                             const TargetRegisterInfo &TRI)
    : TII(TII), TRI(TRI) {
  buildCanonicalOpcodeMapping();
  unsigned CanonicalOpcodeCount = UniqueBaseOpcodeNames.size();
  assert(CanonicalOpcodeCount > 0 &&
         "No canonical opcodes found for target - invalid vocabulary");

  buildRegisterOperandMapping();

  // Define layout of vocabulary sections
  Layout.OpcodeBase = 0;
  Layout.CommonOperandBase = CanonicalOpcodeCount;
  // We expect same classes for physical and virtual registers
  Layout.PhyRegBase = Layout.CommonOperandBase + std::size(CommonOperands);
  Layout.VirtRegBase = Layout.PhyRegBase + RegisterOperandNames.size();
  Layout.PredicateBase = Layout.VirtRegBase + RegisterOperandNames.size();
  Layout.IntrinsicBase =
      Layout.PredicateBase + ir2vec::Vocabulary::MaxPredicateKinds;
  Layout.TotalEntries =
      Layout.IntrinsicBase + ir2vec::Vocabulary::MaxIntrinsics;

  // Scale the vocabulary sections based on the provided weights
  auto scaleVocabSection = [](VocabMap &Vocab, double Weight) {
    for (auto &Entry : Vocab)
      Entry.second *= Weight;
  };
  scaleVocabSection(OpcodeMap, OpcWeight);
  scaleVocabSection(CommonOperandMap, CommonOperandWeight);
  scaleVocabSection(PhysicalRegisterMap, RegOperandWeight);
  scaleVocabSection(VirtualRegisterMap, RegOperandWeight);

  generateStorage(OpcodeMap, CommonOperandMap, PhysicalRegisterMap,
                  VirtualRegisterMap);
}

Expected<MIRVocabulary> MIRVocabulary::create(VocabMap &&OpcodeMap,
                                              VocabMap &&CommonOperandMap,
                                              VocabMap &&PhyRegMap,
                                              VocabMap &&VirtRegMap,
                                              const TargetInstrInfo &TII,
                                              const TargetRegisterInfo &TRI) {
  if (OpcodeMap.empty() || CommonOperandMap.empty() || PhyRegMap.empty() ||
      VirtRegMap.empty())
    return createStringError(errc::invalid_argument,
                             "Empty vocabulary entries provided");

  MIRVocabulary Vocab(std::move(OpcodeMap), std::move(CommonOperandMap),
                      std::move(PhyRegMap), std::move(VirtRegMap), TII, TRI);

  // Validate Storage after construction
  if (!Vocab.Storage.isValid())
    return createStringError(errc::invalid_argument,
                             "Failed to create valid vocabulary storage");
  Vocab.ZeroEmbedding = Embedding(Vocab.Storage.getDimension(), 0.0);
  return std::move(Vocab);
}

std::string MIRVocabulary::extractBaseOpcodeName(StringRef InstrName) {
  // Extract base instruction name by capturing the first run of letters and
  // underscores Examples: "ADD32rr" -> "ADD", "ARITH_FENCE" -> "ARITH_FENCE"
  //
  // TODO: Consider more sophisticated extraction:
  // - Handle complex prefixes like "AVX1_SETALLONES" correctly (Currently, it
  // would naively map to "AVX")
  // - Extract width suffixes (8,16,32,64) as separate features
  // - Capture addressing mode suffixes (r,i,m,ri,etc.) for better analysis
  // (Currently, instances like "MOV32mi" map to "MOV", but "ADDPDrr" would map
  // to "ADDPDrr")

  assert(!InstrName.empty() && "Instruction name should not be empty");

  auto IsNameChar = [](char C) { return isAlpha(C) || C == '_'; };
  StringRef BaseName = InstrName.drop_until(IsNameChar).take_while(IsNameChar);

  // Fallback to original name if it has no letters or underscores
  if (BaseName.empty())
    return InstrName.str();

  return BaseName.rtrim('_').str();
}

unsigned MIRVocabulary::getCanonicalIndexForBaseName(StringRef BaseName) const {
  assert(!UniqueBaseOpcodeNames.empty() && "Canonical mapping not built");
  auto It = llvm::lower_bound(UniqueBaseOpcodeNames, BaseName);
  assert(It != UniqueBaseOpcodeNames.end() && *It == BaseName &&
         "Base name not found in unique opcodes");
  return std::distance(UniqueBaseOpcodeNames.begin(), It);
}

unsigned MIRVocabulary::getCanonicalOpcodeIndex(unsigned Opcode) const {
  assert(Opcode < OpcodeToCanonicalIndex.size() && "Opcode out of bounds");
  return OpcodeToCanonicalIndex[Opcode];
}

unsigned
MIRVocabulary::getCanonicalIndexForOperandName(StringRef OperandName) const {
  auto It = llvm::find_if(CommonOperands, [&](const CommonOperandEntry &E) {
    return E.Name == OperandName;
  });
  assert(It != std::end(CommonOperands) &&
         "Operand name not found in common operands");
  return Layout.CommonOperandBase +
         std::distance(std::begin(CommonOperands), It);
}

unsigned
MIRVocabulary::getCanonicalIndexForRegisterClass(StringRef RegName,
                                                 bool IsPhysical) const {
  auto It = std::find(RegisterOperandNames.begin(), RegisterOperandNames.end(),
                      RegName);
  assert(It != RegisterOperandNames.end() &&
         "Register name not found in register operands");
  unsigned LocalIndex = std::distance(RegisterOperandNames.begin(), It);
  return (IsPhysical ? Layout.PhyRegBase : Layout.VirtRegBase) + LocalIndex;
}

unsigned MIRVocabulary::getEntityID(const const_iterator &It) const {
  const size_t SectionBases[] = {Layout.OpcodeBase,    Layout.CommonOperandBase,
                                 Layout.PhyRegBase,    Layout.VirtRegBase,
                                 Layout.PredicateBase, Layout.IntrinsicBase};
  static_assert(std::size(SectionBases) ==
                static_cast<unsigned>(Section::MaxSections));
  return SectionBases[It.getSectionId()] + It.getLocalIndex();
}

std::string MIRVocabulary::getStringKey(unsigned Pos) const {
  assert(Pos < Layout.TotalEntries && "Position out of bounds in vocabulary");

  // Handle opcodes section
  if (Pos < Layout.CommonOperandBase) {
    // Convert canonical index back to base opcode name
    assert(Pos < UniqueBaseOpcodeNames.size() &&
           "Canonical index out of bounds in opcode section");
    return UniqueBaseOpcodeNames[Pos];
  }

  auto getLocalIndex = [](unsigned Pos, size_t BaseOffset, size_t Bound,
                          const char *Msg) {
    unsigned LocalIndex = Pos - BaseOffset;
    assert(LocalIndex < Bound && Msg);
    return LocalIndex;
  };

  // Handle common operands section
  if (Pos < Layout.PhyRegBase) {
    unsigned LocalIndex =
        getLocalIndex(Pos, Layout.CommonOperandBase, std::size(CommonOperands),
                      "Local index out of bounds in common operands");
    return CommonOperands[LocalIndex].Name.str();
  }

  // Handle physical registers section
  if (Pos < Layout.VirtRegBase) {
    unsigned LocalIndex =
        getLocalIndex(Pos, Layout.PhyRegBase, RegisterOperandNames.size(),
                      "Local index out of bounds in physical registers");
    return "PhyReg_" + RegisterOperandNames[LocalIndex];
  }

  // Handle virtual registers section
  if (Pos < Layout.PredicateBase) {
    unsigned LocalIndex =
        getLocalIndex(Pos, Layout.VirtRegBase, RegisterOperandNames.size(),
                      "Local index out of bounds in virtual registers");
    return "VirtReg_" + RegisterOperandNames[LocalIndex];
  }

  if (Pos < Layout.IntrinsicBase)
    return ir2vec::Vocabulary::getVocabKeyForPredicate(
               ir2vec::Vocabulary::getPredicate(Pos - Layout.PredicateBase))
        .str();

  return Intrinsic::getBaseName(Pos - Layout.IntrinsicBase + 1).str();
}

void MIRVocabulary::generateStorage(const VocabMap &OpcodeMap,
                                    const VocabMap &CommonOperandsMap,
                                    const VocabMap &PhyRegMap,
                                    const VocabMap &VirtRegMap) {

  // Helper for handling missing entities in the vocabulary.
  // Currently, we use a zero vector. In the future, we will throw an error to
  // ensure that *all* known entities are present in the vocabulary.
  auto handleMissingEntity = [](StringRef Key) {
    LLVM_DEBUG(errs() << "MIR2Vec: Missing vocabulary entry for " << Key
                      << "; using zero vector. This will result in an error "
                         "in the future.\n");
    ++MIRVocabMissCounter;
  };

  // Initialize opcode embeddings section
  unsigned EmbeddingDim = OpcodeMap.begin()->second.size();
  std::vector<Embedding> OpcodeEmbeddings(Layout.CommonOperandBase,
                                          Embedding(EmbeddingDim));

  // Populate opcode embeddings using canonical mapping
  for (auto COpcodeName : UniqueBaseOpcodeNames) {
    if (auto It = OpcodeMap.find(COpcodeName); It != OpcodeMap.end()) {
      auto COpcodeIndex = getCanonicalIndexForBaseName(COpcodeName);
      assert(COpcodeIndex < Layout.CommonOperandBase &&
             "Canonical index out of bounds");
      OpcodeEmbeddings[COpcodeIndex] = It->second;
    } else {
      handleMissingEntity(COpcodeName);
    }
  }

  // Initialize common operand embeddings section
  std::vector<Embedding> CommonOperandEmbeddings(std::size(CommonOperands),
                                                 Embedding(EmbeddingDim));
  unsigned OperandIndex = 0;
  for (const CommonOperandEntry &Entry : CommonOperands) {
    if (auto It = CommonOperandsMap.find(Entry.Name.str());
        It != CommonOperandsMap.end()) {
      CommonOperandEmbeddings[OperandIndex] = It->second;
    } else {
      handleMissingEntity(Entry.Name);
    }
    ++OperandIndex;
  }

  // Helper lambda for creating register operand embeddings
  auto createRegisterEmbeddings = [&](const VocabMap &RegMap) {
    std::vector<Embedding> RegEmbeddings(RegisterOperandNames.size(),
                                         Embedding(EmbeddingDim));
    unsigned RegOperandIndex = 0;
    for (const auto &RegOperandName : RegisterOperandNames) {
      if (auto It = RegMap.find(RegOperandName); It != RegMap.end())
        RegEmbeddings[RegOperandIndex] = It->second;
      else
        handleMissingEntity(RegOperandName);
      ++RegOperandIndex;
    }
    return RegEmbeddings;
  };

  // Initialize register operand embeddings sections
  std::vector<Embedding> PhyRegEmbeddings = createRegisterEmbeddings(PhyRegMap);
  std::vector<Embedding> VirtRegEmbeddings =
      createRegisterEmbeddings(VirtRegMap);

  // Optional CommonOperands keys, so missing ones are not reported.
  ir2vec::VocabStorage::SparseSection PredicateEmbeddings;
  for (unsigned I : seq(0u, ir2vec::Vocabulary::MaxPredicateKinds)) {
    StringRef Key = ir2vec::Vocabulary::getVocabKeyForPredicate(
        ir2vec::Vocabulary::getPredicate(I));
    if (auto It = CommonOperandsMap.find(Key.str());
        It != CommonOperandsMap.end())
      PredicateEmbeddings.try_emplace(I, It->second);
  }
  ir2vec::VocabStorage::SparseSection IntrinsicEmbeddings =
      ir2vec::VocabStorage::collectIntrinsics(CommonOperandsMap);

  std::vector<std::vector<Embedding>> Sections(
      static_cast<unsigned>(Section::Predicates));
  Sections[static_cast<unsigned>(Section::Opcodes)] =
      std::move(OpcodeEmbeddings);
  Sections[static_cast<unsigned>(Section::CommonOperands)] =
      std::move(CommonOperandEmbeddings);
  Sections[static_cast<unsigned>(Section::PhyRegisters)] =
      std::move(PhyRegEmbeddings);
  Sections[static_cast<unsigned>(Section::VirtRegisters)] =
      std::move(VirtRegEmbeddings);

  // Sparse sections follow the dense ones, starting at Section::Predicates
  std::vector<ir2vec::VocabStorage::SparseSection> SparseSections;
  SparseSections.push_back(std::move(PredicateEmbeddings));
  SparseSections.push_back(std::move(IntrinsicEmbeddings));

  Storage =
      ir2vec::VocabStorage(std::move(Sections), std::move(SparseSections));
}

void MIRVocabulary::buildCanonicalOpcodeMapping() {
  // Check if already built
  if (!UniqueBaseOpcodeNames.empty())
    return;

  // Build mapping from opcodes to canonical base opcode indices
  unsigned NumOpcodes = TII.getNumOpcodes();
  SmallVector<std::string, 0> BaseOpcodes;
  BaseOpcodes.reserve(NumOpcodes);
  for (unsigned Opcode = 0; Opcode < NumOpcodes; ++Opcode)
    BaseOpcodes.push_back(extractBaseOpcodeName(TII.getName(Opcode)));

  UniqueBaseOpcodeNames = BaseOpcodes;
  llvm::sort(UniqueBaseOpcodeNames);
  UniqueBaseOpcodeNames.erase(llvm::unique(UniqueBaseOpcodeNames),
                              UniqueBaseOpcodeNames.end());

  OpcodeToCanonicalIndex.reserve(NumOpcodes);
  for (const std::string &BaseOpcode : BaseOpcodes)
    OpcodeToCanonicalIndex.push_back(getCanonicalIndexForBaseName(BaseOpcode));

  LLVM_DEBUG(dbgs() << "MIR2Vec: Built canonical mapping for target with "
                    << UniqueBaseOpcodeNames.size()
                    << " unique base opcodes\n");
}

void MIRVocabulary::buildRegisterOperandMapping() {
  // Check if already built
  if (!RegisterOperandNames.empty())
    return;

  for (unsigned RC = 0; RC < TRI.getNumRegClasses(); ++RC) {
    const TargetRegisterClass *RegClass = TRI.getRegClass(RC);
    if (!RegClass)
      continue;

    // Get the register class name
    StringRef ClassName = TRI.getRegClassName(RegClass);
    RegisterOperandNames.push_back(ClassName.str());
  }
  assert(RegisterOperandNames.size() == TRI.getNumRegClasses() &&
         "Register operand names must be indexed by register class ID");
  assert(!is_contained(RegisterOperandNames, NoRegClassName) &&
         "Register class name collides with NoRegClass");
  RegisterOperandNames.push_back(NoRegClassName.str());
}

std::optional<unsigned> MIRVocabulary::getCommonOperandIndex(
    MachineOperand::MachineOperandType OperandType) const {
  assert(OperandType != MachineOperand::MO_Register &&
         "Expected non-register operand type");
  assert(OperandType <= MachineOperand::MO_Last &&
         "Operand type out of bounds");
  static constexpr unsigned InvalidIndex = ~0u;
  static constexpr auto OperandTypeToIndex = [] {
    std::array<unsigned, MachineOperand::MO_Last + 1> Map{};
    for (unsigned &I : Map)
      I = InvalidIndex;
    for (unsigned I = 0; I < std::size(CommonOperands); ++I)
      Map[CommonOperands[I].Type] = I;
    return Map;
  }();
  unsigned Index = OperandTypeToIndex[OperandType];
  if (Index == InvalidIndex)
    return std::nullopt;
  return Index;
}

unsigned
MIRVocabulary::getRegisterOperandIndex(Register Reg,
                                       const MachineRegisterInfo &MRI) const {
  assert(!RegisterOperandNames.empty() && "Register operand mapping not built");
  assert(Reg.isValid() && "Invalid register; not expected here");
  assert((Reg.isPhysical() || Reg.isVirtual()) &&
         "Expected a physical or virtual register");

  const TargetRegisterClass *RegClass = nullptr;

  // For physical registers, use TRI to get minimal register class as a
  // physical register can belong to multiple classes. For virtual
  // registers, use MRI to uniquely identify the assigned register class.
  if (Reg.isPhysical())
    RegClass = TRI.getMinimalPhysRegClass(Reg);
  else
    RegClass = MRI.getRegClassOrNull(Reg);

  // Not every register belongs to a register class. This can happen for
  // physical registers, e.g. X86's $mxcsr and $fpcw or AMDGPU's $mode, for
  // which getMinimalPhysRegClass() returns nullptr. It can also happen for
  // generic virtual registers that have not yet been through (or completed)
  // GlobalISel's register bank selection, and thus carry an LLT or a
  // RegisterBank instead of a TargetRegisterClass, for which
  // getRegClassOrNull() returns nullptr.
  // TODO: Key generic vregs on their LLT or RegisterBank instead.
  if (!RegClass) {
    LLVM_DEBUG(errs() << "MIR2Vec: No register class for register " << Reg.id()
                      << ", using NoRegClass.\n");
    ++MIRClasslessRegCounter;
    return RegisterOperandNames.size() - 1;
  }

  return RegClass->getID();
}

Expected<MIRVocabulary> MIRVocabulary::createDummyVocabForTest(
    const TargetInstrInfo &TII, const TargetRegisterInfo &TRI, unsigned Dim) {
  assert(Dim > 0 && "Dimension must be greater than zero");

  float DummyVal = 0.1f;

  VocabMap DummyOpcMap, DummyOperandMap, DummyPhyRegMap, DummyVirtRegMap;

  // Process opcodes directly without creating temporary vocabulary
  for (unsigned Opcode = 0; Opcode < TII.getNumOpcodes(); ++Opcode) {
    std::string BaseOpcode = extractBaseOpcodeName(TII.getName(Opcode));
    if (DummyOpcMap.count(BaseOpcode) == 0) { // Only add if not already present
      DummyOpcMap[BaseOpcode] = Embedding(Dim, DummyVal);
      DummyVal += 0.1f;
    }
  }

  // Add common operands
  for (const CommonOperandEntry &Entry : CommonOperands) {
    DummyOperandMap[Entry.Name.str()] = Embedding(Dim, DummyVal);
    DummyVal += 0.1f;
  }

  // Process register classes directly
  for (unsigned RC = 0; RC < TRI.getNumRegClasses(); ++RC) {
    const TargetRegisterClass *RegClass = TRI.getRegClass(RC);
    if (!RegClass)
      continue;

    std::string ClassName = TRI.getRegClassName(RegClass);
    DummyPhyRegMap[ClassName] = Embedding(Dim, DummyVal);
    DummyVirtRegMap[ClassName] = Embedding(Dim, DummyVal);
    DummyVal += 0.1f;
  }
  DummyPhyRegMap[NoRegClassName.str()] = Embedding(Dim, DummyVal);
  DummyVirtRegMap[NoRegClassName.str()] = Embedding(Dim, DummyVal);

  // Create vocabulary directly without temporary instance
  return MIRVocabulary::create(
      std::move(DummyOpcMap), std::move(DummyOperandMap),
      std::move(DummyPhyRegMap), std::move(DummyVirtRegMap), TII, TRI);
}

//===----------------------------------------------------------------------===//
// MIR2VecVocabProvider and MIR2VecVocabLegacyAnalysis
//===----------------------------------------------------------------------===//

using VocabMap = std::map<std::string, Embedding>;

static Error readVocabulary(VocabMap &OpcodeVocab, VocabMap &CommonOperandVocab,
                            VocabMap &PhyRegVocabMap,
                            VocabMap &VirtRegVocabMap) {
  if (VocabFile.empty())
    return createStringError(
        errc::invalid_argument,
        "MIR2Vec vocabulary file path not specified; set it "
        "using --mir2vec-vocab-path");

  auto BufOrError = MemoryBuffer::getFileOrSTDIN(VocabFile, /*IsText=*/true);
  if (!BufOrError)
    return createFileError(VocabFile, BufOrError.getError());

  auto Content = BufOrError.get()->getBuffer();

  Expected<json::Value> ParsedVocabValue = json::parse(Content);
  if (!ParsedVocabValue)
    return ParsedVocabValue.takeError();

  unsigned OpcodeDim = 0, CommonOperandDim = 0, PhyRegOperandDim = 0,
           VirtRegOperandDim = 0;
  if (auto Err = ir2vec::VocabStorage::parseVocabSection(
          "Opcodes", *ParsedVocabValue, OpcodeVocab, OpcodeDim))
    return Err;

  if (auto Err = ir2vec::VocabStorage::parseVocabSection(
          "CommonOperands", *ParsedVocabValue, CommonOperandVocab,
          CommonOperandDim))
    return Err;

  if (auto Err = ir2vec::VocabStorage::parseVocabSection(
          "PhysicalRegisters", *ParsedVocabValue, PhyRegVocabMap,
          PhyRegOperandDim))
    return Err;

  if (auto Err = ir2vec::VocabStorage::parseVocabSection(
          "VirtualRegisters", *ParsedVocabValue, VirtRegVocabMap,
          VirtRegOperandDim))
    return Err;

  // All sections must have the same embedding dimension
  if (!(OpcodeDim == CommonOperandDim && CommonOperandDim == PhyRegOperandDim &&
        PhyRegOperandDim == VirtRegOperandDim)) {
    return createStringError(
        errc::illegal_byte_sequence,
        "MIR2Vec vocabulary sections have different dimensions");
  }

  return Error::success();
}

static Expected<mir2vec::MIRVocabulary>
buildVocabulary(const TargetSubtargetInfo &ST) {
  VocabMap OpcVocab, CommonOperandVocab, PhyRegVocabMap, VirtRegVocabMap;

  if (Error Err = readVocabulary(OpcVocab, CommonOperandVocab, PhyRegVocabMap,
                                 VirtRegVocabMap))
    return std::move(Err);

  return mir2vec::MIRVocabulary::create(
      std::move(OpcVocab), std::move(CommonOperandVocab),
      std::move(PhyRegVocabMap), std::move(VirtRegVocabMap), *ST.getInstrInfo(),
      *ST.getRegisterInfo());
}

Expected<mir2vec::MIRVocabulary>
MIR2VecVocabProvider::getVocabulary(const Module &M) {
  auto Defs = M.getFunctionDefs();
  if (Defs.empty())
    return createStringError(errc::invalid_argument,
                             "No function definitions found in module");
  return buildVocabulary(*MMI.getTarget().getSubtargetImpl(*Defs.begin()));
}

char MIR2VecVocabLegacyAnalysis::ID = 0;
INITIALIZE_PASS_BEGIN(MIR2VecVocabLegacyAnalysis, "mir2vec-vocab-analysis",
                      "MIR2Vec Vocabulary Analysis", false, true)
INITIALIZE_PASS_DEPENDENCY(MachineModuleInfoWrapperPass)
INITIALIZE_PASS_END(MIR2VecVocabLegacyAnalysis, "mir2vec-vocab-analysis",
                    "MIR2Vec Vocabulary Analysis", false, true)

StringRef MIR2VecVocabLegacyAnalysis::getPassName() const {
  return "MIR2Vec Vocabulary Analysis";
}

AnalysisKey MIR2VecVocabAnalysis::Key;

bool MIRVocabulary::invalidate(Module &M, const PreservedAnalyses &PA,
                               ModuleAnalysisManager::Invalidator &Inv) const {
  return !PA.getChecker<MIR2VecVocabAnalysis>().preservedWhenStateless();
}

MIR2VecVocabAnalysis::Result
MIR2VecVocabAnalysis::run(Module &M, ModuleAnalysisManager &MAM) {
  auto VocabOrErr =
      MIR2VecVocabProvider(MAM.getResult<MachineModuleAnalysis>(M).getMMI())
          .getVocabulary(M);
  if (!VocabOrErr)
    reportFatalUsageError(VocabOrErr.takeError());
  return std::move(*VocabOrErr);
}

//===----------------------------------------------------------------------===//
// MIREmbedder and its subclasses
//===----------------------------------------------------------------------===//

std::unique_ptr<MIREmbedder> MIREmbedder::create(MIR2VecKind Mode,
                                                 const MachineFunction &MF,
                                                 const MIRVocabulary &Vocab) {
  switch (Mode) {
  case MIR2VecKind::Symbolic:
    return std::make_unique<SymbolicMIREmbedder>(MF, Vocab);
  }
  return nullptr;
}

MIREmbedder::MIREmbedder(const MachineFunction &MF, const MIRVocabulary &Vocab)
    : MF(MF), Vocab(Vocab), Dimension(Vocab.getDimension()),
      OpcWeight(mir2vec::OpcWeight),
      CommonOperandWeight(mir2vec::CommonOperandWeight),
      RegOperandWeight(mir2vec::RegOperandWeight) {}

Embedding MIREmbedder::computeEmbeddings(const MachineBasicBlock &MBB) const {
  Embedding MBBVector(Dimension, 0);

  // Get instruction info for opcode name resolution
  const auto &Subtarget = MF.getSubtarget();
  const auto *TII = Subtarget.getInstrInfo();
  if (!TII) {
    MF.getFunction().getContext().emitError(
        "MIR2Vec: No TargetInstrInfo available; cannot compute embeddings");
    return MBBVector;
  }

  // Process each machine instruction in the basic block
  for (const auto &MI : MBB.instrs()) {
    if (shouldSkipInstr(MI))
      continue;
    MBBVector += computeEmbeddings(MI);
  }

  return MBBVector;
}

Embedding MIREmbedder::computeEmbeddings() const {
  Embedding MFuncVector(Dimension, 0);

  if (MF.empty())
    return MFuncVector;

  // Consider all reachable machine basic blocks in the function
  for (const auto *MBB : depth_first(&MF))
    MFuncVector += computeEmbeddings(*MBB);
  return MFuncVector;
}

SymbolicMIREmbedder::SymbolicMIREmbedder(const MachineFunction &MF,
                                         const MIRVocabulary &Vocab)
    : MIREmbedder(MF, Vocab) {}

std::unique_ptr<SymbolicMIREmbedder>
SymbolicMIREmbedder::create(const MachineFunction &MF,
                            const MIRVocabulary &Vocab) {
  return std::make_unique<SymbolicMIREmbedder>(MF, Vocab);
}

Embedding SymbolicMIREmbedder::computeEmbeddings(const MachineInstr &MI) const {
  if (shouldSkipInstr(MI))
    return Embedding(Dimension, 0);

  // Opcode embedding
  Embedding InstructionEmbedding = Vocab[MI.getOpcode()];

  // Add operand contributions
  for (const MachineOperand &MO : MI.operands())
    InstructionEmbedding += Vocab.getOperandEmbedding(MO, MF.getRegInfo());

  return InstructionEmbedding;
}

//===----------------------------------------------------------------------===//
// Printer Passes
//===----------------------------------------------------------------------===//

char MIR2VecVocabPrinterLegacyPass::ID = 0;
INITIALIZE_PASS_BEGIN(MIR2VecVocabPrinterLegacyPass, "print-mir2vec-vocab",
                      "MIR2Vec Vocabulary Printer Pass", false, true)
INITIALIZE_PASS_DEPENDENCY(MIR2VecVocabLegacyAnalysis)
INITIALIZE_PASS_DEPENDENCY(MachineModuleInfoWrapperPass)
INITIALIZE_PASS_END(MIR2VecVocabPrinterLegacyPass, "print-mir2vec-vocab",
                    "MIR2Vec Vocabulary Printer Pass", false, true)

static void printVocabulary(const mir2vec::MIRVocabulary &MIR2VecVocab,
                            raw_ostream &OS) {
  for (auto It = MIR2VecVocab.begin(), End = MIR2VecVocab.end(); It != End;
       ++It) {
    const Embedding &Entry = *It;
    // Skip zero embeddings to avoid printing entries not in the vocabulary.
    // This makes the output stable across changes to the opcode list.
    if (PrintAllVocabEntries || !Entry.isZero()) {
      OS << "Key: " << MIR2VecVocab.getStringKey(MIR2VecVocab.getEntityID(It))
         << ": ";
      Entry.print(OS);
    }
  }
}

bool MIR2VecVocabPrinterLegacyPass::runOnMachineFunction(MachineFunction &MF) {
  return false;
}

bool MIR2VecVocabPrinterLegacyPass::doFinalization(Module &M) {
  auto &Analysis = getAnalysis<MIR2VecVocabLegacyAnalysis>();
  auto MIR2VecVocabOrErr = Analysis.getMIR2VecVocabulary(M);

  if (!MIR2VecVocabOrErr) {
    OS << "MIR2Vec Vocabulary Printer: Failed to get vocabulary - "
       << toString(MIR2VecVocabOrErr.takeError()) << "\n";
    return false;
  }

  printVocabulary(*MIR2VecVocabOrErr, OS);
  return false;
}

MachineFunctionPass *
llvm::createMIR2VecVocabPrinterLegacyPass(raw_ostream &OS) {
  return new MIR2VecVocabPrinterLegacyPass(OS);
}

PreservedAnalyses MIR2VecVocabPrinterPass::run(Module &M,
                                               ModuleAnalysisManager &MAM) {
  printVocabulary(MAM.getResult<MIR2VecVocabAnalysis>(M), OS);
  return PreservedAnalyses::all();
}

static void printEmbeddings(const MachineFunction &MF,
                            const mir2vec::MIRVocabulary &MIRVocab,
                            raw_ostream &OS) {
  auto Emb = mir2vec::MIREmbedder::create(MIR2VecEmbeddingKind, MF, MIRVocab);
  if (!Emb) {
    OS << "Error creating MIR2Vec embeddings for function " << MF.getName()
       << "\n";
    return;
  }

  OS << "MIR2Vec embeddings for machine function " << MF.getName() << ":\n";
  OS << "Machine Function vector: ";
  Emb->getMFunctionVector().print(OS);

  OS << "Machine basic block vectors:\n";
  for (const MachineBasicBlock &MBB : MF) {
    OS << "Machine basic block: " << MBB.getFullName() << ":\n";
    Emb->getMBBVector(MBB).print(OS);
  }

  OS << "Machine instruction vectors:\n";
  for (const MachineBasicBlock &MBB : MF) {
    for (const MachineInstr &MI : MBB.instrs()) {
      if (shouldSkipInstr(MI))
        continue;

      OS << "Machine instruction: ";
      MI.print(OS);
      Emb->getMInstVector(MI).print(OS);
    }
  }
}

char MIR2VecPrinterLegacyPass::ID = 0;
INITIALIZE_PASS_BEGIN(MIR2VecPrinterLegacyPass, "print-mir2vec",
                      "MIR2Vec Embedder Printer Pass", false, true)
INITIALIZE_PASS_DEPENDENCY(MIR2VecVocabLegacyAnalysis)
INITIALIZE_PASS_DEPENDENCY(MachineModuleInfoWrapperPass)
INITIALIZE_PASS_END(MIR2VecPrinterLegacyPass, "print-mir2vec",
                    "MIR2Vec Embedder Printer Pass", false, true)

bool MIR2VecPrinterLegacyPass::runOnMachineFunction(MachineFunction &MF) {
  auto &Analysis = getAnalysis<MIR2VecVocabLegacyAnalysis>();
  auto VocabOrErr =
      Analysis.getMIR2VecVocabulary(*MF.getFunction().getParent());
  if (!VocabOrErr)
    reportFatalUsageError(VocabOrErr.takeError());
  printEmbeddings(MF, *VocabOrErr, OS);
  return false;
}

MachineFunctionPass *llvm::createMIR2VecPrinterLegacyPass(raw_ostream &OS) {
  return new MIR2VecPrinterLegacyPass(OS);
}

PreservedAnalyses
MIR2VecPrinterPass::run(MachineFunction &MF,
                        MachineFunctionAnalysisManager &MFAM) {
  const auto *Vocab =
      MFAM.getResult<ModuleAnalysisManagerMachineFunctionProxy>(MF)
          .getCachedResult<MIR2VecVocabAnalysis>(*MF.getFunction().getParent());
  if (!Vocab)
    reportFatalUsageError("print<mir2vec> requires mir2vec-vocab");
  printEmbeddings(MF, *Vocab, OS);
  return PreservedAnalyses::all();
}
