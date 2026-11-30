//===- VPlanBasicSLP.cpp - SLP-style packing of scalar VPlans -------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file implements VPlanTransforms::basicSLP, a basic SLP vectorizer that
/// runs on the VPlan of scalar loop body(whivh can be unrolled) instead of
/// on LLVM IR.
///
/// The transform works in the following steps:
///  1. Seeds are collected from consecutive stores in the loop body.
///  2. A tree of bundles i.e loads, stores, widened operations and gathers are
///     built bottom-up from each seed, reusing or permuting existing bundles
///     where the lanes allow it.
///  3. The legality of every bundle is checked against memory and control
///     dependences. 
///  4. Then the trees are costed with TTI and compared with the scalar cost. Then only
///     profitable trees are kept.
///  5. Profitable trees are scheduled. Then the scalar recipes of a bundle are
///     moved so that the bundle can be emitted at a single point, and then
///     replaced by recipes carrying an explicit vector width.
///
/// The resulting plan is marked as an SLP plan: its VF stays scalar(1) and the
/// vector width lives in the individual recipes. The transform is only enabled
/// with -enable-vplan-basic-slp.
///
//===----------------------------------------------------------------------===//

#include "VPlan.h"
#include "VPlanCFG.h"
#include "VPlanDominatorTree.h"
#include "VPlanHelpers.h"
#include "VPlanTransforms.h"
#include "VPlanUtils.h"
#include "VectorizeOptions.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/Statistic.h"
#include "llvm/Analysis/AliasAnalysis.h"
#include "llvm/Analysis/LoopAccessAnalysis.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/Analysis/ScalarEvolutionExpressions.h"
#include "llvm/Analysis/TargetTransformInfo.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/Instructions.h"
#include "llvm/Support/Debug.h"
#include <deque>
#include <queue>

using namespace llvm;

#define LV_NAME "loop-vectorize"
#define DEBUG_TYPE LV_NAME

STATISTIC(NumVPlanSLPTrees, "Number of SLP trees materialized in a VPlan");

namespace {

enum class NodeKind { Gather, Load, Store, Bundle };

class VPScheduleBundle;

struct VPScheduleData {
  VPRecipeBase *R = nullptr;

  VPScheduleBundle *Bundle = nullptr;

  int Dependencies = 0;
  int UnscheduledDeps = 0;

  SmallVector<VPScheduleData *, 4> MemoryDependencies;

  SmallVector<VPScheduleData *, 2> ControlDependencies;

  VPScheduleData *NextLoadStore = nullptr;

  int RegionID = 0;

  int Priority = 0;

  bool IsScheduled = false;

  bool HasDeps = false;

  bool HasBarrierAfter = false;

  bool isReady() const { return UnscheduledDeps == 0; }
};

class VPScheduleBundle {
  SmallVector<VPScheduleData *, 8> Members;
  bool Scheduled = false;

public:
  void add(VPScheduleData *SD) { Members.push_back(SD); }
  ArrayRef<VPScheduleData *> members() const { return Members; }
  bool isScheduled() const { return Scheduled; }
  void setScheduled(bool S) { Scheduled = S; }

  bool isReady() const {
    return all_of(Members,
                  [](const VPScheduleData *SD) { return SD->isReady(); });
  }

  VPScheduleData *leader() const {
    return *max_element(Members,
                        [](const VPScheduleData *A, const VPScheduleData *B) {
                          return A->Priority < B->Priority;
                        });
  }
};

struct SLPNode {
  NodeKind Kind = NodeKind::Gather;

  SmallVector<VPValue *, 8> Lanes;

  SmallVector<unsigned, 2> Operands;

  SmallVector<int, 8> ReuseMask;

  unsigned resultLanes() const {
    return ReuseMask.empty() ? lanes() : ReuseMask.size();
  }

  bool Scheduled = false;

  bool AtFirstLane = false;

  unsigned ConsumerIdx = -1u;

  SmallVector<int, 8> Offsets;

  VPRecipeBase *InsertPt = nullptr;

  VPValue *Packed = nullptr;

  bool Emitted = false;

  bool isGather() const { return Kind == NodeKind::Gather; }

  unsigned lanes() const { return Lanes.size(); }

  VPSingleDefRecipe *getLaneRecipe(unsigned Lane) const {
    return cast<VPSingleDefRecipe>(Lanes[Lane]->getDefiningRecipe());
  }

  Instruction *getLaneInstr(unsigned Lane) const {
    return getLaneRecipe(Lane)->getUnderlyingInstr();
  }

  Instruction *mainInstr() const { return getLaneInstr(0); }

  unsigned opcode() const { return mainInstr()->getOpcode(); }

  Type *scalarType() const {
    if (Kind == NodeKind::Store)
      return cast<StoreInst>(mainInstr())->getValueOperand()->getType();
    return mainInstr()->getType();
  }
};

class VPBasicSLP {
public:
  VPBasicSLP(VPlan &Plan, VPRegionBlock *Region, ScalarEvolution &SE,
             AliasAnalysis &AA, const TargetTransformInfo &TTI,
             const DataLayout &DL, const LoopAccessInfo *LAI,
             PredicatedScalarEvolution &PSE, const VectorizeOptions &Opts)
      : Plan(Plan), Region(Region), SE(SE), AA(AA), TTI(TTI), DL(DL), LAI(LAI),
        PSE(PSE), Opts(Opts), VPDT(Plan), VPPDT(Plan) {}

  bool reliedOnRuntimeChecks() const { return UsedRTChecks; }

  bool run();

private:
  std::optional<int64_t> getUnrollPartOf(VPValue *Addr) const;
  std::optional<int64_t> computeUnrollPartOf(VPValue *Addr) const;
  bool advancesOneElementPerCopy(VPValue *Addr, Type *ElemTy) const;
  std::optional<int64_t> getElementDistance(Type *ElemTy, Value *AnchorPtr,
                                            VPValue *AnchorAddr, Value *Ptr,
                                            VPValue *Addr) const;
  const SCEVAddRecExpr *getPredicatedAddRec(Value *Ptr) const;
  ModRefInfo modRefAcrossCopies(Instruction *IA, VPValue *AddrA,
                                unsigned LanesA, Instruction *IL,
                                VPValue *AddrL, unsigned LanesL) const;

  bool vectorizeStoreGroup(ArrayRef<VPSingleDefRecipe *> Group);
  bool vectorizeConsecutiveChain(ArrayRef<VPSingleDefRecipe *> Chain);
  bool tryVectorizeWindow(ArrayRef<VPSingleDefRecipe *> Window);

  unsigned addNode(NodeKind Kind, ArrayRef<VPValue *> VL);
  unsigned buildTree(ArrayRef<VPValue *> VL, unsigned Depth);

  bool classifyLoads(ArrayRef<VPValue *> VL,
                     SmallVectorImpl<int> &Offsets) const;
  void recordConsumers();

  bool isLegalToVectorize();

  bool scheduleAndSettlePoints();

  void recordRegionOrder();

  void restoreRegionOrder();

  struct BlockOrder {
    VPBasicBlock *BB;
    SmallVector<VPRecipeBase *, 64> Recipes;
  };
  SmallVector<BlockOrder, 4> OrderBeforeAttempt;

  bool canSinkBundle(const SLPNode &N, ArrayRef<VPRecipeBase *> Bundle,
                     SmallVectorImpl<VPRecipeBase *> *Conflicting = nullptr);

  bool areControlEquivalent(ArrayRef<VPRecipeBase *> Bundle) const;

  void collectBlocksBetween(VPBasicBlock *FirstBB, VPBasicBlock *LastBB,
                            SmallVectorImpl<VPBasicBlock *> &Between) const;

  class VPBlockScheduling {
    VPBasicSLP &SLP;

    VPBasicBlock *BB = nullptr;
    VPRecipeBase *RegionBegin = nullptr;
    VPRecipeBase *RegionEnd = nullptr;

    std::deque<VPScheduleData> Storage;
    DenseMap<VPRecipeBase *, VPScheduleData *> Map;

    std::deque<VPScheduleBundle> Bundles;

    int RegionID = 0;

    bool DepsValid = false;
    VPRecipeBase *DepsEnd = nullptr;

    // This is to reuse the results from previous attempts
    SmallVector<std::pair<VPScheduleData *, VPScheduleData *>, 8>
        DroppedMemoryDeps;

    // To notify the new attempt to rebuild the dependencies.
    bool SkippedBundleEdge = false;

    // scheduleRegion() reordered the recipes under the graph.
    bool RegionMoved = false;

    struct LaterFirst {
      bool operator()(const VPScheduleData *A, const VPScheduleData *B) const {
        return A->Priority < B->Priority;
      }
    };
    std::priority_queue<VPScheduleData *, SmallVector<VPScheduleData *, 0>,
                        LaterFirst>
        ReadyList;

    VPScheduleData *FirstLoadStore = nullptr;

    SmallVector<VPScheduleData *, 0> Order;

  public:
    VPBlockScheduling(VPBasicSLP &SLP) : SLP(SLP) {}

    void reset(VPBasicBlock *BB);

    // Prepares the scheduler of an earlier attempt in the same block for a
    // new one. Returns false if it can't be reused.
    bool startNewAttempt(VPBasicBlock *NewBB);

    bool extendRegion(VPRecipeBase *R);

    bool syncRegion();

    VPScheduleData *getData(VPRecipeBase *R) const {
      auto It = Map.find(R);
      if (It == Map.end() || It->second->RegionID != RegionID)
        return nullptr;
      return It->second;
    }

    bool tryScheduleBundle(ArrayRef<VPRecipeBase *> Bundle);

    void scheduleRegion();

  private:
    static bool canCover(const VPRecipeBase *R);
    void initData(VPRecipeBase *R);

    void calculateDependencies(VPScheduleData *SD,
                               VPScheduleData *From = nullptr,
                               VPScheduleData *FromMem = nullptr);

    void resetSchedule();

    void rebuildDependencies();

    void enqueueIfReady(VPScheduleData *SD);

    void release(VPScheduleData *SD);

    VPScheduleData *pickReady();
  };

  std::unique_ptr<VPBlockScheduling> Scheduler;

  bool mayConflict(VPRecipeBase *A, VPRecipeBase *B) const;
  bool disjointByRuntimeChecks(Instruction *IA, Instruction *IB) const;

  ModRefInfo modRefAgainst(VPRecipeBase *Access, VPRecipeBase *Loc) const;
  ModRefInfo computeModRefAgainst(VPRecipeBase *Access,
                                  VPRecipeBase *Loc) const;
  bool trySchedule(const SLPNode &N, ArrayRef<VPRecipeBase *> Bundle);
  bool canHoistBundleToFirst(const SLPNode &N, ArrayRef<VPRecipeBase *> Bundle,
                             SmallVectorImpl<VPRecipeBase *> &ToHoist) const;
  bool externalUseNeedsEarlierPoint(const SLPNode &N, VPRecipeBase *At) const;

  unsigned numConsumers(unsigned Idx) const {
    unsigned N = 0;
    for (const SLPNode &C : Nodes)
      N += count(C.Operands, Idx);
    return N;
  }
  bool collectExternalUses();
  void materializeExternalUses();

  InstructionCost nodeVectorCost(const SLPNode &N) const;
  InstructionCost treeVectorCost() const;
  InstructionCost treeScalarCost() const;
  bool isProfitable() const;

  VPValue *emit(unsigned Idx, VPRecipeBase *ParentInsertPt, DebugLoc UserDL);
  void vectorizeTree();

  Type *laneType(const VPValue *V) const;

  VPSingleDefRecipe *asCandidate(VPValue *V) const;

  bool isInRegion(const VPBlockBase *B) const {
    // Regions can be nested so to decide which region a block belongs to, we
    // need to traverse up the parent chain
    while (B) {
      if (B == Region)
        return true;
      B = B->getParent();
    }
    return false;
  }

  bool isInScope(const VPRecipeBase *R) const {
    const VPBasicBlock *ParentBB = R->getParent();
    if (ParentBB == SeedBB)
      return true;
    return isInRegion(ParentBB) && VPDT.dominates(ParentBB, SeedBB);
  }

  bool precedes(const VPRecipeBase *A, const VPRecipeBase *B) const {
    const VPBasicBlock *ABBA = A->getParent();
    const VPBasicBlock *ABBB = B->getParent();
    if (ABBA == ABBB)
      return Pos.lookup(A) < Pos.lookup(B);
    return VPDT.getNode(ABBA)->getDFSNumIn() <
           VPDT.getNode(ABBB)->getDFSNumIn();
  }

  bool dominates(const VPRecipeBase *A, const VPRecipeBase *B) const {
    const VPBasicBlock *ABBA = A->getParent();
    const VPBasicBlock *ABBB = B->getParent();
    if (ABBA == ABBB)
      return Pos.lookup(A) < Pos.lookup(B);
    return VPDT.properlyDominates(ABBA, ABBB);
  }

  VPlan &Plan;
  VPRegionBlock *Region;
  ScalarEvolution &SE;
  AliasAnalysis &AA;
  const TargetTransformInfo &TTI;

  const DataLayout &DL;

  const LoopAccessInfo *LAI;

  PredicatedScalarEvolution &PSE;
  const VectorizeOptions &Opts;

  mutable bool UsedRTChecks = false;

  bool AllowRTChecks = false;

  mutable DenseMap<std::pair<VPRecipeBase *, VPRecipeBase *>,
                   std::pair<ModRefInfo, bool>>
      ModRefCache;

  // To cache the results of getUnrollPartOf(), usually when the graph is
  // unrolled, the recipe will belong to the same unrolled part. Cleared when
  // trees are materialised, and the recipes die.
  mutable DenseMap<VPValue *, std::optional<int64_t>> UnrollPartCache;

  // Where an affine address recurrence starts: a pointer base and a constant
  // offset from it, if it is one.
  struct AddRecStart {
    const SCEV *Base = nullptr;
    std::optional<int64_t> Offset;
  };

  // Caching the results for faster build time
  mutable DenseMap<const SCEVAddRecExpr *, AddRecStart> AddRecStartCache;

  std::optional<int64_t> getStartDistance(const SCEVAddRecExpr *From,
                                          const SCEVAddRecExpr *To) const;

  VPDominatorTree VPDT;

  VPPostDominatorTree VPPDT;

  DenseMap<const VPRecipeBase *, unsigned> Pos;

  VPBasicBlock *SeedBB = nullptr;

  struct ExternalUse {
    unsigned NodeIdx;

    unsigned Lane;
  };

  SmallVector<SLPNode, 8> Nodes;

  SmallPtrSet<VPValue *, 16> Claimed;

  SmallPtrSet<VPValue *, 16> Gathered;

  SmallVector<VPRecipeBase *, 16> Members;
  SmallPtrSet<const VPRecipeBase *, 16> MemberSet;

  DenseMap<const VPRecipeBase *, unsigned> LaneOwner;

  SmallVector<ExternalUse, 4> ExternalUses;
};

} // namespace

static bool isSLPSupportedOpcode(unsigned Opcode) {
  switch (Opcode) {
  case Instruction::Add:
  case Instruction::FAdd:
  case Instruction::Sub:
  case Instruction::FSub:
  case Instruction::Mul:
  case Instruction::FMul:
  case Instruction::And:
  case Instruction::Or:
  case Instruction::Xor:
  case Instruction::Shl:
  case Instruction::LShr:
  case Instruction::AShr:
  case Instruction::FDiv:
  case Instruction::FRem:
  case Instruction::UDiv:
  case Instruction::SDiv:
  case Instruction::URem:
  case Instruction::SRem:
  case Instruction::FNeg:
  case Instruction::Freeze:
  case Instruction::SExt:
  case Instruction::ZExt:
  case Instruction::Trunc:
  case Instruction::FPExt:
  case Instruction::FPTrunc:
  case Instruction::SIToFP:
  case Instruction::UIToFP:
  case Instruction::FPToSI:
  case Instruction::FPToUI:
  case Instruction::BitCast:
  case Instruction::PtrToInt:
  case Instruction::IntToPtr:
  case Instruction::ICmp:
  case Instruction::FCmp:
  case Instruction::Select:
  case Instruction::GetElementPtr:
    return true;
  default:
    return false;
  }
}

static bool slpOpcodeCanTrap(unsigned Opcode) {
  switch (Opcode) {
  case Instruction::UDiv:
  case Instruction::SDiv:
  case Instruction::URem:
  case Instruction::SRem:
    return true;
  default:
    return false;
  }
}

static VectorType *getSLPPackedType(Type *ScalarTy, unsigned Width) {
  return VectorType::get(ScalarTy, ElementCount::getFixed(Width));
}

static bool isIdentityPermute(ArrayRef<int> Mask) {
  return !Mask.empty() && all_of(enumerate(Mask), [](auto P) {
    return P.value() == (int)P.index();
  });
}

static bool isInsideRegion(const VPBlockBase *B, const VPRegionBlock *Region) {
  for (const VPRegionBlock *P = B->getParent(); P; P = P->getParent())
    if (P == Region)
      return true;
  return false;
}

static auto regionBlocks(VPRegionBlock *Region) {
  SmallVector<VPBasicBlock *> Blocks;
  for (VPBlockBase *B : vp_depth_first_deep(Region->getEntry())) {
    auto *VPBB = dyn_cast<VPBasicBlock>(B);
    if (VPBB && isInsideRegion(VPBB, Region))
      Blocks.push_back(VPBB);
  }
  return Blocks;
}

// Number the recipes in the basic blocks for the region
static void numberRecipes(VPRegionBlock *Region,
                          DenseMap<const VPRecipeBase *, unsigned> &Pos) {
  Pos.clear();
  for (VPBasicBlock *VPBB : regionBlocks(Region)) {
    unsigned I = 0;
    for (VPRecipeBase &R : *VPBB)
      Pos.try_emplace(&R, I++);
  }
}

static bool isScalarLaneRecipe(const VPRecipeBase *R) {
  if (isa<VPReplicateRecipe>(R))
    return true;
  const auto *VPI = dyn_cast<VPInstruction>(R);
  return VPI && VPI->getNumDefinedValues() == 1 &&
         isa_and_nonnull<Instruction>(VPI->getUnderlyingValue());
}

static CmpInst::Predicate lanePredicate(const VPValue *V) {
  return cast<VPRecipeWithIRFlags>(V->getDefiningRecipe())->getPredicate();
}

static VPSingleDefRecipe *asScalarLane(VPValue *V) {
  auto *R = dyn_cast_or_null<VPSingleDefRecipe>(V->getDefiningRecipe());
  return R && isScalarLaneRecipe(R) ? R : nullptr;
}

static VPSingleDefRecipe *scalarLaneOf(VPRecipeBase *R) {
  return R && isScalarLaneRecipe(R) ? cast<VPSingleDefRecipe>(R) : nullptr;
}

static Instruction *laneInstrOf(VPRecipeBase *R) {
  if (VPSingleDefRecipe *Lane = scalarLaneOf(R))
    return dyn_cast_or_null<Instruction>(Lane->getUnderlyingValue());
  return nullptr;
}

static bool touchesMemory(VPRecipeBase *R) {
  if (Instruction *I = laneInstrOf(R))
    return I->mayReadOrWriteMemory();
  return R->mayReadOrWriteMemory();
}

static bool hasEffectBeyondMemory(VPRecipeBase *R) {
  if (Instruction *I = laneInstrOf(R))
    return I->mayHaveSideEffects() && !I->mayReadOrWriteMemory();
  return R->mayHaveSideEffects() && !R->mayReadOrWriteMemory();
}

static bool isPureRecipe(VPRecipeBase *R) {
  return !touchesMemory(R) && !hasEffectBeyondMemory(R);
}

static bool mayWriteMemory(VPRecipeBase *R) {
  if (Instruction *I = laneInstrOf(R))
    return I->mayWriteToMemory();
  return R->mayWriteToMemory();
}

static bool mayNotTransferControl(VPRecipeBase *R) {
  auto *SD = dyn_cast<VPSingleDefRecipe>(R);
  if (!SD || !SD->getUnderlyingValue())
    return false;
  const Instruction *I = SD->getUnderlyingInstr();
  return I->mayThrow() || !I->willReturn();
}

static bool isUnsafeToSpeculate(VPRecipeBase *R) {
  if (Instruction *I = laneInstrOf(R))
    return !isSafeToSpeculativelyExecute(I);
  if (auto *W = dyn_cast<VPWidenRecipe>(R))
    return slpOpcodeCanTrap(W->getOpcode());
  return R->mayHaveSideEffects();
}

VPSingleDefRecipe *VPBasicSLP::asCandidate(VPValue *V) const {
  auto *R = dyn_cast_or_null<VPSingleDefRecipe>(V->getDefiningRecipe());
  if (!R || !isScalarLaneRecipe(R))
    return nullptr;
  if (!R->getUnderlyingValue())
    return nullptr;
  if (!isInScope(R))
    return nullptr;
  return R;
}

static bool isValidSLPVectorElementType(Type *Ty) {
  if (Ty->isAggregateType() || Ty->isVoidTy() || Ty->isTokenTy())
    return false;

  // Currently not handling an already vectorized type
  if (Ty->isVectorTy())
    return false;

  return Ty->isIntegerTy() || Ty->isFloatingPointTy() || Ty->isPointerTy();
}

static bool isValidSLPMemoryElementType(Type *Ty, const DataLayout &DL) {
  if (!isValidSLPVectorElementType(Ty))
    return false;

  TypeSize Size = DL.getTypeSizeInBits(Ty);
  return Size == DL.getTypeStoreSizeInBits(Ty) &&
         Size == DL.getTypeAllocSizeInBits(Ty);
}

bool VPBasicSLP::run() {
  MapVector<const Value *, SmallVector<VPSingleDefRecipe *, 8>> Groups;

  for (VPBasicBlock *VPBB : regionBlocks(Region)) {
    for (VPRecipeBase &R : *VPBB) {
      auto *RR = scalarLaneOf(&R);

      if (!RR || !RR->getUnderlyingValue())
        continue;

      auto *SI = dyn_cast<StoreInst>(RR->getUnderlyingInstr());
      if (!SI || !SI->isSimple() ||
          !isValidSLPMemoryElementType(SI->getValueOperand()->getType(), DL))
        continue;

      Groups[getUnderlyingObject(SI->getPointerOperand())].push_back(RR);
    }
  }

  VPDT.recalculate(Plan);
  VPDT.updateDFSNumbers();
  VPPDT.recalculate(Plan);
  numberRecipes(Region, Pos);

  bool Changed = false;

  for (auto &Group : Groups) {
    if (Group.second.size() < 2)
      continue;

    LLVM_DEBUG(dbgs() << "VPlanBasicSLP: Vectorizing store group of size "
                      << Group.second.size() << "\n");

    bool Packed = vectorizeStoreGroup(Group.second);

    if (!Packed && LAI) {
      bool PreviousUsed = UsedRTChecks;
      AllowRTChecks = true;
      ModRefCache.clear();
      Scheduler.reset();
      Packed = vectorizeStoreGroup(Group.second);
      AllowRTChecks = false;
      ModRefCache.clear();
      Scheduler.reset();
      if (!Packed)
        UsedRTChecks = PreviousUsed;
    }
    Changed |= Packed;
  }

  return Changed;
}

static bool isLiveIn(const VPValue *V) { return isa<VPIRValue>(V); }

static std::optional<int64_t> getScalarStepsPart(VPScalarIVStepsRecipe *Steps) {
  VPValue *StepVal = Steps->getStepValue();
  ConstantInt *Step = isLiveIn(StepVal)
                          ? dyn_cast<ConstantInt>(StepVal->getLiveInIRValue())
                          : nullptr;
  // TODO: Extend it to handle cases where step size can be more than one
  if (!Step || !Step->isOne())
    return std::nullopt;

  VPValue *StartIndex = Steps->getStartIndex();
  if (!StartIndex)
    return 0;

  while (auto *Cast =
             dyn_cast_or_null<VPInstruction>(StartIndex->getDefiningRecipe())) {
    if (!Instruction::isCast(Cast->getOpcode()))
      break;
    StartIndex = Cast->getOperand(0);
  }

  VPValue *VFVal = Steps->getVFValue();
  // TODO: Optimize and improve this
  if (StartIndex == VFVal)
    return 1;

  // Steps are of the form: Induction + StartIndex * Step(Copy no.)
  auto *Mult = dyn_cast_or_null<VPInstruction>(StartIndex->getDefiningRecipe());
  if (!Mult || Mult->getOpcode() != Instruction::Mul ||
      Mult->getOperand(0) != VFVal)
    return std::nullopt;

  if (ConstantInt *CopyNo =
          (isLiveIn(Mult->getOperand(1))
               ? dyn_cast<ConstantInt>(Mult->getOperand(1)->getLiveInIRValue())
               : nullptr))
    return CopyNo->getSExtValue();

  return std::nullopt;
}

// WHen the loop is unrolled by UF, we clone the recipes but the underlying IR
// instruction remains the same
std::optional<int64_t> VPBasicSLP::getUnrollPartOf(VPValue *Addr) const {
  if (auto It = UnrollPartCache.find(Addr); It != UnrollPartCache.end())
    return It->second;
  std::optional<int64_t> Part = computeUnrollPartOf(Addr);
  UnrollPartCache[Addr] = Part;
  return Part;
}

std::optional<int64_t> VPBasicSLP::computeUnrollPartOf(VPValue *Addr) const {
  SmallVector<VPValue *, 4> Worklist;
  SmallPtrSet<VPValue *, 4> Visited;

  Worklist.push_back(Addr);
  Visited.insert(Addr);

  std::optional<int64_t> Part;
  while (!Worklist.empty()) {
    VPRecipeBase *R = Worklist.pop_back_val()->getDefiningRecipe();
    if (!R || !isInRegion(R->getParent()))
      continue;

    if (auto *Steps = dyn_cast<VPScalarIVStepsRecipe>(R)) {
      std::optional<int64_t> P = getScalarStepsPart(Steps);
      if (!P || (Part && *Part != *P))
        return std::nullopt;
      Part = *P;
      continue;
    }

    for (VPValue *Op : R->operands()) {
      if (Visited.insert(Op).second)
        Worklist.push_back(Op);
    }
  }
  return Part.value_or(0);
}

std::optional<int64_t>
VPBasicSLP::getStartDistance(const SCEVAddRecExpr *From,
                             const SCEVAddRecExpr *To) const {

  auto StartOf = [&](const SCEVAddRecExpr *AR) {
    auto [It, Inserted] = AddRecStartCache.try_emplace(AR);
    if (Inserted) {
      const SCEV *Start = AR->getStart();
      It->second.Base = SE.getPointerBase(Start);
      if (auto *C = dyn_cast<SCEVConstant>(SE.removePointerBase(Start)))
        if (C->getAPInt().getSignificantBits() <= 64)
          It->second.Offset = C->getAPInt().getSExtValue();
    }
    return It->second;
  };

  const AddRecStart &F = StartOf(From);
  const AddRecStart &T = StartOf(To);

  if (F.Offset && T.Offset && F.Base == T.Base && isa<SCEVUnknown>(F.Base))
    return *T.Offset - *F.Offset;

  auto *Diff = dyn_cast<SCEVConstant>(SE.getMinusSCEV(To, From));

  if (!Diff || Diff->getAPInt().getSignificantBits() > 64)
    return std::nullopt;

  return Diff->getAPInt().getSExtValue();
}

const SCEVAddRecExpr *VPBasicSLP::getPredicatedAddRec(Value *Ptr) const {
  return dyn_cast<SCEVAddRecExpr>(PSE.getSCEV(Ptr));
}

bool VPBasicSLP::advancesOneElementPerCopy(VPValue *Addr, Type *ElemTy) const {
  auto ContributesUnitStride = [&](VPValue *V, bool &SawInduction) {
    SmallVector<VPValue *, 4> Current;
    SmallPtrSet<VPValue *, 4> Visited;

    Current.push_back(V);
    while (!Current.empty()) {
      VPValue *CurrentV = Current.pop_back_val();
      VPRecipeBase *CurrentR = CurrentV->getDefiningRecipe();

      if (!CurrentR || !isInRegion(CurrentR->getParent()))
        continue;

      if (!Visited.insert(CurrentV).second)
        return false;

      if (isa<VPScalarIVStepsRecipe>(CurrentR)) {
        if (SawInduction)
          return false;
        SawInduction = true;
        continue;
      }

      auto *SD = dyn_cast<VPSingleDefRecipe>(CurrentR);
      Instruction *I =
          SD ? dyn_cast_or_null<Instruction>(SD->getUnderlyingValue())
             : nullptr;
      if (I && I->getOpcode() == Instruction::Add &&
          SD->getNumOperands() == 2) {
        Current.push_back(SD->getOperand(0));
        Current.push_back(SD->getOperand(1));
        continue;
      } else if (I && I->getOpcode() == Instruction::Sub &&
                 SD->getNumOperands() == 2) {
        VPRecipeBase *RightHandOperand = SD->getOperand(1)->getDefiningRecipe();

        // TODO: Currently we are rejecting all the cases where the right is
        // defined inside the loop region This check can be relaxed to allow
        // some cases where the right operand is defined inside the loop region
        // but still invariant.
        if (RightHandOperand && isInRegion(RightHandOperand->getParent()))
          return false;

        Current.push_back((SD->getOperand(0)));
        continue;
      }
      // TODO: More cases can be handled.
      return false;
    }
    return true;
  };

  SmallPtrSet<VPValue *, 4> Visited;

  VPValue *Cur = Addr;
  while (Cur && Visited.insert(Cur).second) {
    auto *AddrR = asScalarLane(Cur);
    auto *GEP = AddrR ? dyn_cast<GetElementPtrInst>(AddrR->getUnderlyingInstr())
                      : nullptr;

    // TODO: Extend it to handle more cases
    if (!GEP)
      return false;

    if (GEP->getSourceElementType()->isIntegerTy(8) &&
        GEP->hasAllConstantIndices()) {
      Cur = AddrR->getOperand(0);
      continue;
    }

    if (GEP->getSourceElementType() != ElemTy)
      return false;

    // Checking the wrapping around case
    unsigned IndexWidth = DL.getIndexTypeSizeInBits(GEP->getType());
    auto AddressOverflowCheck = [&](Value *Index) {
      // SCEV AddRecExpr for the index
      const SCEVAddRecExpr *AddRec = getPredicatedAddRec(Index);
      if (!AddRec)
        return false;

      if (!AddRec->getLoop()->isInnermost() ||
          !AddRec->getLoop()->contains(GEP->getParent()) || !AddRec->isAffine())
        return false;

      const SCEV *SignExtAddRec =
          SE.getSignExtendExpr(AddRec, DL.getIndexType(GEP->getType()));
      return isa<SCEVAddRecExpr>(SignExtAddRec);
    };

    bool IndexedByInduction = false;
    for (auto [OperandIdx, Op] : enumerate(AddrR->operands())) {
      bool SawInduction = false;
      if (!ContributesUnitStride(Op, SawInduction))
        return false;

      if (!SawInduction)
        continue;

      // Induction in Operand 0 is different from the induction in other
      // operands
      if (IndexedByInduction || !OperandIdx)
        return false;

      Value *GepIndex = GEP->getOperand(OperandIdx);
      unsigned GepIndexWidth = GepIndex->getType()->getScalarSizeInBits();
      if (GepIndexWidth > IndexWidth ||
          (GepIndexWidth < IndexWidth && !AddressOverflowCheck(GepIndex)))
        return false;

      IndexedByInduction = true;
    }
    return IndexedByInduction;
  }
  return false;
}

std::optional<int64_t> VPBasicSLP::getElementDistance(Type *ElemTy,
                                                      Value *AnchorPtr,
                                                      VPValue *AnchorAddr,
                                                      Value *Ptr,
                                                      VPValue *Addr) const {

  std::optional<int64_t> Diff =
      getPointersDiff(ElemTy, AnchorPtr, ElemTy, Ptr, DL, SE, true);

  if (!Diff)
    return std::nullopt;

  if (!Plan.hasPrebuiltUF())
    return Diff;

  assert(Plan.hasScalarVFOnly() && "SLP VPlan only works on scalar VF");

  std::optional<int64_t> AnchorCopyNum = getUnrollPartOf(AnchorAddr);
  std::optional<int64_t> PtrCopyNum = getUnrollPartOf(Addr);

  if (!AnchorCopyNum || !PtrCopyNum)
    return std::nullopt;

  if (*AnchorCopyNum == *PtrCopyNum)
    return Diff;

  if (!advancesOneElementPerCopy(AnchorAddr, ElemTy) ||
      !advancesOneElementPerCopy(Addr, ElemTy))
    return std::nullopt;

  return *Diff + (*PtrCopyNum - *AnchorCopyNum);
}

bool VPBasicSLP::vectorizeStoreGroup(ArrayRef<VPSingleDefRecipe *> Group) {
  bool Changed = false;
  SmallVector<VPSingleDefRecipe *, 8> Remaining(Group);

  while (Remaining.size() >= 2) {
    VPSingleDefRecipe *Anchor = Remaining.front();

    auto *AnchorSI = cast<StoreInst>(Anchor->getUnderlyingInstr());
    Type *AnchorTy = AnchorSI->getValueOperand()->getType();

    SmallVector<std::pair<int64_t, VPSingleDefRecipe *>, 8> Cluster;
    SmallVector<VPSingleDefRecipe *, 8> Rest;
    Cluster.push_back({0, Anchor});

    for (VPSingleDefRecipe *RR : llvm::drop_begin(Remaining)) {
      auto *SI = cast<StoreInst>(RR->getUnderlyingInstr());
      if (SI->getValueOperand()->getType() == AnchorTy &&
          SI->getPointerAddressSpace() == AnchorSI->getPointerAddressSpace()) {
        if (auto Diff = getElementDistance(
                AnchorTy, AnchorSI->getPointerOperand(), Anchor->getOperand(1),
                SI->getPointerOperand(), RR->getOperand(1))) {
          Cluster.push_back({*Diff, RR});
        } else
          Rest.push_back(RR);
      } else
        Rest.push_back(RR);
    }

    Remaining = std::move(Rest);

    stable_sort(Cluster, [&](const std::pair<int64_t, VPSingleDefRecipe *> &A,
                             const std::pair<int64_t, VPSingleDefRecipe *> &B) {
      return A.first < B.first;
    });

    for (unsigned I = 0, E = Cluster.size(); I < E;) {
      unsigned J = I + 1;

      while (J < E && Cluster[J].first == Cluster[J - 1].first + 1)
        J++;

      if (J - I >= 2) {
        SmallVector<VPSingleDefRecipe *, 8> Chain;
        for (unsigned P = I; P < J; P++)
          Chain.push_back(Cluster[P].second);

        Changed |= vectorizeConsecutiveChain(Chain);
      }
      I = J;
    }
  }
  return Changed;
}

bool VPBasicSLP::vectorizeConsecutiveChain(
    ArrayRef<VPSingleDefRecipe *> Chain) {

  auto *S0 = cast<StoreInst>(Chain[0]->getUnderlyingInstr());
  Type *ElemTy = S0->getValueOperand()->getType();

  TypeSize RegisterWidth =
      TTI.getRegisterBitWidth(TargetTransformInfo::RGK_FixedWidthVector);

  // TODO: Extend it to handle scalable vectorization
  if (RegisterWidth.isScalable() || RegisterWidth.getFixedValue() == 0)
    return false;

  unsigned ElementWidth = DL.getTypeSizeInBits(ElemTy).getFixedValue();
  if (ElementWidth == 0)
    return false;

  unsigned MaxWidthSupported = std::min<unsigned>(
      RegisterWidth.getFixedValue() / ElementWidth, Chain.size());
  if (MaxWidthSupported < 2)
    return false;

  SmallVector<unsigned, 8> Widths;
  for (unsigned W = bit_floor(MaxWidthSupported); W >= 2; W = W / 2)
    Widths.push_back(W);

  LLVM_DEBUG({
    dbgs() << "VPlanBasicSLP: Trying widths:";
    for (unsigned W : Widths)
      dbgs() << " " << W;
    dbgs() << "\n";
  });

  bool Changed = false;
  SmallBitVector Done(Chain.size());

  auto AnySet = [&](unsigned Begin, unsigned End) {
    for (unsigned P = Begin; P < End; P++)
      if (Done.test(P))
        return true;
    return false;
  };

  for (auto Width : Widths) {
    for (unsigned I = 0; I + Width <= Chain.size();) {
      if (AnySet(I, I + Width)) {
        I++;
        continue;
      }
      if (tryVectorizeWindow(Chain.slice(I, Width))) {
        Done.set(I, I + Width);
        Changed = true;
        I += Width;
      } else
        I++;
    }
  }
  return Changed;
}

bool VPBasicSLP::tryVectorizeWindow(ArrayRef<VPSingleDefRecipe *> Window) {

  Nodes.clear();
  Claimed.clear();
  Gathered.clear();
  Members.clear();
  MemberSet.clear();
  ExternalUses.clear();
  OrderBeforeAttempt.clear();

  SmallVector<VPRecipeBase *, 8> Stores(Window.begin(), Window.end());

  std::sort(
      Stores.begin(), Stores.end(),
      [this](VPRecipeBase *A, VPRecipeBase *B) { return precedes(A, B); });

  SeedBB = Stores.back()->getParent();

  if (!areControlEquivalent(Stores)) {
    return false;
  }

  SmallVector<VPValue *, 8> RootVL(Window.begin(),
                                   Window.end()); // the order is important
  unsigned Root = addNode(NodeKind::Store, RootVL);

  SmallVector<VPValue *, 8> StoredValues;
  for (VPSingleDefRecipe *R : Window)
    StoredValues.push_back(R->getOperand(0));

  unsigned Child = buildTree(StoredValues, 1);
  Nodes[Root].Operands.push_back(Child);

  unsigned NumofActualWidened =
      count_if(Nodes, [](const SLPNode &N) { return !N.isGather(); });

  bool IsASplatStore = Nodes[Root].Kind == NodeKind::Store &&
                       Nodes[Child].isGather() && all_equal(Nodes[Child].Lanes);

  if (NumofActualWidened < 2 && !IsASplatStore)
    return false;

  MemberSet.clear();
  for (const SLPNode &N : Nodes) {
    if (N.isGather())
      continue;
    for (unsigned Lane = 0, E = N.lanes(); Lane != E; Lane++)
      MemberSet.insert(N.getLaneRecipe(Lane));
  }

  if (!isLegalToVectorize()) {
    restoreRegionOrder();
    return false;
  }

  if (!isProfitable()) {
    restoreRegionOrder();
    return false;
  }

  vectorizeTree();

  Scheduler.reset();

  NumVPlanSLPTrees++;
  return true;
}

unsigned VPBasicSLP::addNode(NodeKind Kind, ArrayRef<VPValue *> Vals) {
  unsigned Idx = Nodes.size();
  SLPNode N;
  N.Kind = Kind;
  N.Lanes.assign(Vals.begin(), Vals.end());
  Nodes.push_back(N);
  for (VPValue *V : Vals) {
    if (Kind == NodeKind::Gather)
      Gathered.insert(V);
    else
      Claimed.insert(V);
  }
  return Idx;
}

unsigned VPBasicSLP::buildTree(ArrayRef<VPValue *> Vals, unsigned Depth) {
  // Dont construct tree deeper than the max depth
  if (Depth >= Opts.vplan_basic_slp_max_depth)
    return addNode(NodeKind::Gather, Vals);

  // Duplication check if the Vals are already in the tree
  // Gathers are exempted from the duplication check because it is inserted in
  // the code depending upon its consumers
  for (auto [Idx, Node] : enumerate(Nodes)) {
    if (!Node.isGather() && Node.ReuseMask.empty() &&
        ArrayRef<VPValue *>(Node.Lanes).equals(Vals))
      return Idx;
  }

  SmallPtrSet<VPValue *, 8> Unique;
  for (VPValue *V : Vals) {
    if (!asCandidate(V) || Claimed.contains(V))
      return addNode(NodeKind::Gather, Vals);
    Unique.insert(V);
  }

  if (Unique.size() != Vals.size()) {
    if (Unique.size() < 2 || !isPowerOf2_32(Unique.size()))
      return addNode(NodeKind::Gather, Vals);

    // CHecking if the Vals are a permutation of just the unique values
    SmallVector<VPValue *, 8> UniqueVL;
    SmallDenseMap<VPValue *, int, 8> Pos;
    SmallVector<int, 8> Mask;
    for (VPValue *V : Vals) {
      auto It = Pos.find(V);
      if (It == Pos.end()) {
        It = Pos.try_emplace(V, (int)UniqueVL.size()).first;
        UniqueVL.push_back(V);
      }
      Mask.push_back(It->second);
    }

    unsigned NumNodesBefore = Nodes.size();
    unsigned Idx = buildTree(UniqueVL, Depth);
    if (Nodes[Idx].isGather())
      return addNode(NodeKind::Gather, Vals);
    // TODO: This can be handled while emitting the code by inserting the
    // permute before the consumer.
    if (Idx < NumNodesBefore)
      return addNode(NodeKind::Gather, Vals);

    Nodes[Idx].ReuseMask = std::move(Mask);
    return Idx;
  }

  auto GetInstrOf = [&](VPValue *V) {
    return cast<VPSingleDefRecipe>(V->getDefiningRecipe())
        ->getUnderlyingInstr();
  };

  Type *ScalarTy = GetInstrOf(Vals.front())->getType();
  if (!isValidSLPVectorElementType(ScalarTy) || any_of(Vals, [&](VPValue *V) {
        return GetInstrOf(V)->getType() != ScalarTy;
      }))
    return addNode(NodeKind::Gather, Vals);

  unsigned Opcode = GetInstrOf(Vals.front())->getOpcode();
  if (any_of(Vals,
             [&](VPValue *V) { return GetInstrOf(V)->getOpcode() != Opcode; }))
    return addNode(NodeKind::Gather, Vals);

  if (Opcode == Instruction::Load) {
    SmallVector<int, 8> Offsets;
    if (!classifyLoads(Vals, Offsets))
      return addNode(NodeKind::Gather, Vals);

    unsigned Idx = addNode(NodeKind::Load, Vals);
    Nodes[Idx].Offsets = Offsets;
    return Idx;
  }

  if (!isSLPSupportedOpcode(Opcode))
    return addNode(NodeKind::Gather, Vals);

  Instruction *MainInstr = GetInstrOf(Vals.front());
  unsigned NumOperands = MainInstr->getNumOperands();

  if (any_of(Vals, [&](VPValue *V) {
        return GetInstrOf(V)->getNumOperands() != NumOperands;
      }))
    return addNode(NodeKind::Gather, Vals);

  for (unsigned Op = 0; Op != NumOperands; ++Op) {
    Type *OpTy = MainInstr->getOperand(Op)->getType();
    if (!isValidSLPVectorElementType(OpTy) || any_of(Vals, [&](VPValue *V) {
          return GetInstrOf(V)->getOperand(Op)->getType() != OpTy;
        }))
      return addNode(NodeKind::Gather, Vals);
  }

  switch (Opcode) {
  case Instruction::ICmp:
  case Instruction::FCmp:
    if (any_of(Vals, [&](VPValue *V) {
          return lanePredicate(V) != lanePredicate(Vals.front());
        }))
      return addNode(NodeKind::Gather, Vals);
    break;
  case Instruction::GetElementPtr:
    if (any_of(Vals, [&](VPValue *V) {
          return cast<GetElementPtrInst>(GetInstrOf(V))
                     ->getSourceElementType() !=
                 cast<GetElementPtrInst>(MainInstr)->getSourceElementType();
        }))
      return addNode(NodeKind::Gather, Vals);

    {
      // Make sure the struction being accessed is the same for all the lanes
      auto *MainGEP = cast<GetElementPtrInst>(MainInstr);
      Type *AccessTy = MainGEP->getSourceElementType();
      for (unsigned Op = 2, E = MainGEP->getNumOperands(); Op != E; ++Op) {
        if (isa<StructType>(AccessTy) && any_of(Vals, [&](VPValue *V) {
              return GetInstrOf(V)->getOperand(Op) != MainGEP->getOperand(Op);
            }))
          return addNode(NodeKind::Gather, Vals);

        // Keep up on updating the access type for the next operand
        AccessTy = GetElementPtrInst::getTypeAtIndex(AccessTy,
                                                     MainGEP->getOperand(Op));
      }
    }
    break;
  default:
    break;
  }

  unsigned Idx = addNode(NodeKind::Bundle, Vals);

  for (unsigned Op = 0; Op < NumOperands; ++Op) {
    SmallVector<VPValue *, 8> Operands;
    for (VPValue *V : Vals)
      Operands.push_back(V->getDefiningRecipe()->getOperand(Op));
    unsigned ChildIdx = buildTree(Operands, Depth + 1);
    Nodes[Idx].Operands.push_back(ChildIdx);
  }
  return Idx;
}

bool VPBasicSLP::classifyLoads(ArrayRef<VPValue *> Vals,
                               SmallVectorImpl<int> &Offsets) const {
  Offsets.clear();

  auto *MainLoad =
      cast<LoadInst>(cast<VPSingleDefRecipe>(Vals.front()->getDefiningRecipe())
                         ->getUnderlyingInstr());

  auto *MainLoadTy = MainLoad->getType();

  if (!isValidSLPMemoryElementType(MainLoadTy, DL))
    return false;

  unsigned AddressSpace = MainLoad->getPointerAddressSpace();

  VPValue *MainAddr =
      cast<VPSingleDefRecipe>(Vals.front()->getDefiningRecipe())->getOperand(0);

  SmallVector<int64_t, 8> Diffs;

  for (VPValue *V : Vals) {
    auto *LoadR = cast<VPSingleDefRecipe>(V->getDefiningRecipe());
    auto *Load = cast<LoadInst>(LoadR->getUnderlyingInstr());
    if (!Load->isSimple() || Load->getPointerAddressSpace() != AddressSpace ||
        Load->getType() != MainLoadTy)
      return false;

    std::optional<int64_t> Diff =
        getElementDistance(MainLoadTy, MainLoad->getPointerOperand(), MainAddr,
                           Load->getPointerOperand(), LoadR->getOperand(0));
    if (!Diff)
      return false;

    Diffs.push_back(*Diff);
  }

  int64_t Lowest = *llvm::min_element(Diffs);
  int64_t Highest = *llvm::max_element(Diffs);

  SmallDenseSet<int64_t> Visited;
  for (int64_t D : Diffs) {
    if (!Visited.insert(D).second)
      return false;
    Offsets.push_back((int)(D - Lowest));
  }

  if ((uint64_t)(Highest - Lowest) + 1 != Vals.size())
    return false;

  if (isIdentityPermute(Offsets))
    Offsets.clear();

  return true;
}

Type *VPBasicSLP::laneType(const VPValue *V) const {
  if (const Value *UV = V->getUnderlyingValue())
    return UV->getType();
  return V->getScalarType();
}

static bool allLanesConstant(ArrayRef<VPValue *> Lanes) {
  return all_of(Lanes, [](const VPValue *V) {
    return isLiveIn(V) && isa<Constant>(V->getLiveInIRValue());
  });
}

void VPBasicSLP::recordConsumers() {
  for (auto [Idx, N] : enumerate(Nodes))
    for (unsigned Op : N.Operands)
      Nodes[Op].ConsumerIdx = Idx;
}

void VPBasicSLP::recordRegionOrder() {
  OrderBeforeAttempt.clear();
  for (VPBasicBlock *VPBB : regionBlocks(Region)) {
    BlockOrder BO;
    BO.BB = VPBB;
    for (VPRecipeBase &R : *VPBB)
      BO.Recipes.push_back(&R);

    OrderBeforeAttempt.push_back(BO);
  }
}

void VPBasicSLP::restoreRegionOrder() {
  if (OrderBeforeAttempt.empty())
    return;
  for (BlockOrder &BO : OrderBeforeAttempt)
    for (VPRecipeBase *R : BO.Recipes) {
      R->removeFromParent();
      R->insertBefore(BO.BB->end());
    }
  OrderBeforeAttempt.clear();
  numberRecipes(Region, Pos);
}

bool VPBasicSLP::scheduleAndSettlePoints() {
  Scheduler->scheduleRegion();
  numberRecipes(Region, Pos);

  auto ByProgramOrder = [&](const VPRecipeBase *A, const VPRecipeBase *B) {
    return precedes(A, B);
  };

  sort(Members, ByProgramOrder);

  SmallVector<VPRecipeBase *, 8> Bundle;
  for (SLPNode &N : reverse(Nodes)) {
    if (N.isGather())
      continue;

    Bundle.clear();
    for (unsigned Lane = 0, E = N.lanes(); Lane != E; ++Lane)
      Bundle.push_back(N.getLaneRecipe(Lane));

    sort(Bundle, ByProgramOrder);

    N.InsertPt = N.AtFirstLane ? Bundle.front() : Bundle.back();

    if (N.Scheduled)
      continue;

    if (N.AtFirstLane) {
      SmallVector<VPRecipeBase *, 8> ToHoist;
      if (!canHoistBundleToFirst(N, Bundle, ToHoist) || !ToHoist.empty())
        return false;
      continue;
    }

    if (!canSinkBundle(N, Bundle))
      return false;
  }
  return true;
}

bool VPBasicSLP::isLegalToVectorize() {
  for (const SLPNode &N : Nodes) {
    if (N.isGather())
      continue;
    for (unsigned Lane = 0, E = N.lanes(); Lane != E; ++Lane)
      Members.push_back(N.getLaneRecipe(Lane));
  }

  auto SortedByProgramOrder = [this](const VPRecipeBase *A,
                                     const VPRecipeBase *B) {
    return precedes(A, B);
  };

  sort(Members, SortedByProgramOrder);

  MemberSet.insert(Members.begin(), Members.end());

  LaneOwner.clear();
  for (auto [Idx, N] : enumerate(Nodes)) {
    if (N.isGather())
      continue;
    for (unsigned Lane = 0, E = N.lanes(); Lane != E; ++Lane)
      LaneOwner[N.getLaneRecipe(Lane)] = Idx;
  }

  for (const SLPNode &N : Nodes) {
    if (N.Kind != NodeKind::Load && N.Kind != NodeKind::Store)
      continue;

    unsigned AddrIdx = 0;
    if (N.Kind == NodeKind::Store)
      AddrIdx = 1;

    for (unsigned Lane = 0, E = N.lanes(); Lane != E; ++Lane) {
      VPRecipeBase *Def =
          N.getLaneRecipe(Lane)->getOperand(AddrIdx)->getDefiningRecipe();

      if (Def && MemberSet.contains(Def))
        return false;
    }
  }

  recordRegionOrder();

  // Deciding whether to reuse the scheduler from the previous attempt
  if (!Plan.hasPrebuiltUF() || !Scheduler ||
      !Scheduler->startNewAttempt(SeedBB)) {
    Scheduler = std::make_unique<VPBlockScheduling>(*this);
    Scheduler->reset(SeedBB);
  }

  for (SLPNode &N : reverse(Nodes)) {
    if (N.isGather())
      continue;

    SmallVector<VPRecipeBase *, 8> Bundle;
    for (unsigned Lane = 0, E = N.lanes(); Lane != E; ++Lane)
      Bundle.push_back(N.getLaneRecipe(Lane));

    sort(Bundle, SortedByProgramOrder);

    if (N.Kind == NodeKind::Bundle && slpOpcodeCanTrap(N.opcode()) &&
        !areControlEquivalent(Bundle))
      return false;

    if (all_of(Bundle,
               [this](VPRecipeBase *R) { return R->getParent() == SeedBB; }) &&
        Scheduler->tryScheduleBundle(Bundle)) {
      N.InsertPt = Bundle.back();
      N.Scheduled = true;
      continue;
    }

    N.InsertPt = Bundle.back();
    bool WantsFirstLane = !trySchedule(N, Bundle);
    // TODO: This case shouldn't be hit.
    if (!Scheduler->syncRegion()) {
      return false;
    }

    if (!WantsFirstLane &&
        none_of(N.Operands,
                [this](unsigned Op) {
                  return Nodes[Op].isGather() && numConsumers(Op) != 1;
                }) &&
        externalUseNeedsEarlierPoint(N, Bundle.back())) {
      WantsFirstLane = true;
    }

    if (WantsFirstLane) {
      // TODO: This case is really tight, it can be relaxed by adding suitable
      // conditions
      if (&N == Nodes.data())
        return false;

      SmallVector<VPRecipeBase *, 8> ToHoist;

      if (!canHoistBundleToFirst(N, Bundle, ToHoist)) {
        if (numConsumers(&N - Nodes.data()) == 1 && N.Kind == NodeKind::Load) {
          N.Kind = NodeKind::Gather;
          N.Offsets.clear();
          N.InsertPt = nullptr;
          for (VPValue *V : N.Lanes) {
            Claimed.erase(V);
            Gathered.insert(V);
            if (VPRecipeBase *R = V->getDefiningRecipe()) {
              MemberSet.erase(R);
              LaneOwner.erase(R);
              llvm::erase(Members, R);
            }
          }
          continue;
        }
        return false;
      }

      sort(ToHoist, SortedByProgramOrder);

      for (VPRecipeBase *R : ToHoist) {
        R->moveBefore(Bundle.front()->getIterator());
      }

      if (!ToHoist.empty()) {
        Pos.clear();
        numberRecipes(Region, Pos);
        if (!Scheduler->syncRegion()) {
          return false;
        }
      }
      N.InsertPt = Bundle.front();
      N.AtFirstLane = true;
    }
  }

  if (!scheduleAndSettlePoints())
    return false;

  for (const SLPNode &N : Nodes) {
    if (N.isGather())
      continue;
    for (unsigned Op : N.Operands) {
      const SLPNode &C = Nodes[Op];
      if (C.isGather()) {
        VPRecipeBase *At = C.InsertPt ? C.InsertPt : N.InsertPt;
        for (VPValue *L : C.Lanes) {
          VPRecipeBase *D = L->getDefiningRecipe();
          if (!D || !isInRegion(D->getParent()))
            continue;

          if (auto It = LaneOwner.find(D); It != LaneOwner.end())
            D = Nodes[It->second].InsertPt;
          if (!D || !precedes(D, At))
            return false;
        }
        continue;
      }
      if (!C.InsertPt || !precedes(C.InsertPt, N.InsertPt))
        return false;
    }
  }

  assert(Nodes[0].InsertPt == Members.back() &&
         "the root store bundle must end the tree");

  recordConsumers();

  for (const SLPNode &N : Nodes) {
    if (!N.isGather())
      continue;
    if (any_of(N.Lanes, [this](VPValue *V) { return Claimed.contains(V); })) {
      return false;
    }
  }

  if (!collectExternalUses())
    return false;

  return true;
}

bool VPBasicSLP::externalUseNeedsEarlierPoint(const SLPNode &N,
                                              VPRecipeBase *InsertPt) const {
  if (N.isGather() || N.Kind == NodeKind::Store)
    return false;

  for (unsigned Lane = 0, E = N.Lanes.size(); Lane != E; ++Lane) {
    for (VPUser *U : N.Lanes[Lane]->users()) {
      auto *UR = dyn_cast<VPRecipeBase>(U);
      if (!UR || MemberSet.contains(UR))
        continue;
      if (isInRegion(UR->getParent()) && !UR->isPhi() &&
          !dominates(InsertPt, UR))
        return true;
    }
  }
  return false;
}

static bool isPhiLike(const VPRecipeBase *R) {
  if (isa<VPHeaderPHIRecipe, VPWidenPHIRecipe, VPPredInstPHIRecipe>(R))
    return true;

  if (const auto *SD = dyn_cast<VPSingleDefRecipe>(R))
    return SD->getUnderlyingValue() && isa<PHINode>(SD->getUnderlyingInstr());

  return false;
}

bool VPBasicSLP::collectExternalUses() {
  for (auto [Idx, N] : enumerate(Nodes)) {
    if (N.isGather() || N.Kind == NodeKind::Store)
      continue;
    for (unsigned Lane = 0, E = N.lanes(); Lane != E; ++Lane) {
      bool HasExternalUse = false;
      for (VPUser *U : N.Lanes[Lane]->users()) {
        auto *UR = dyn_cast<VPRecipeBase>(U);
        if (!UR)
          return false;
        if (MemberSet.contains(UR))
          continue;
        if (!isInRegion(UR->getParent()) || !dominates(N.InsertPt, UR)) {
          LLVM_DEBUG(dbgs()
                     << "VPlanBasicSLP: Lane is already past its user\n");
          return false;
        }
        HasExternalUse = true;
      }
      if (HasExternalUse)
        ExternalUses.push_back({(unsigned)Idx, Lane});
    }
  }
  return true;
}

bool VPBasicSLP::areControlEquivalent(ArrayRef<VPRecipeBase *> Bundle) const {
  for (unsigned I = 1, E = Bundle.size(); I < E; ++I) {
    const VPBasicBlock *PrevBB = Bundle[I - 1]->getParent();
    const VPBasicBlock *CurBB = Bundle[I]->getParent();
    if (PrevBB == CurBB)
      continue;
    if (!VPDT.dominates(PrevBB, CurBB) || !VPPDT.dominates(CurBB, PrevBB))
      return false;
  }
  return true;
}

void VPBasicSLP::collectBlocksBetween(
    VPBasicBlock *FirstBB, VPBasicBlock *LastBB,
    SmallVectorImpl<VPBasicBlock *> &Between) const {
  assert(VPDT.dominates(FirstBB, LastBB) &&
         "expected a dominating first block");
  if (FirstBB == LastBB)
    return;
  SmallPtrSet<VPBlockBase *, 8> Visited;
  SmallVector<VPBlockBase *, 8> Worklist;

  append_range(Worklist, children<Inverse<VPBlockBase *>>(LastBB));

  while (!Worklist.empty()) {
    VPBlockBase *B = Worklist.pop_back_val();
    if (!VPDT.properlyDominates(FirstBB, B) || !Visited.insert(B).second)
      continue;
    if (auto *VPBB = dyn_cast<VPBasicBlock>(B))
      Between.push_back(VPBB);
    append_range(Worklist, children<Inverse<VPBlockBase *>>(B));
  }
}

bool VPBasicSLP::canSinkBundle(const SLPNode &N,
                               ArrayRef<VPRecipeBase *> Bundle,
                               SmallVectorImpl<VPRecipeBase *> *Conflicting) {

  bool IsLoad = (N.Kind == NodeKind::Load);
  bool IsMemory = (IsLoad || N.Kind == NodeKind::Store);

  if (!IsMemory)
    return true;

  SmallPtrSet<const VPRecipeBase *, 8> InBundle(Bundle.begin(), Bundle.end());

  auto ConflictsWhileSink = [&](VPRecipeBase &R) {
    if (InBundle.contains(&R))
      return false;

    if (isa<VPBranchOnMaskRecipe>(&R))
      return false;

    if (auto *VPI = dyn_cast<VPInstruction>(&R))
      if (VPI->getOpcode() == VPInstruction::BranchOnCond ||
          VPI->getOpcode() == VPInstruction::BranchOnCount)
        return false;

    auto *RR = dyn_cast<VPSingleDefRecipe>(&R);

    if (!RR || !RR->getUnderlyingValue()) {
      if (isPureRecipe(&R))
        return false;

      return true;
    }

    auto *RRI = RR->getUnderlyingInstr();

    if (RRI->mayThrow() || !RRI->willReturn())
      return true;

    if (!RRI->mayReadOrWriteMemory() || (IsLoad && !RRI->mayWriteToMemory()))
      return false;

    for (unsigned Lane = 0, E = Bundle.size(); Lane != E; ++Lane) {
      if (!precedes(Bundle[Lane], &R))
        continue;
      ModRefInfo Ref = modRefAgainst(&R, Bundle[Lane]);
      if (IsLoad ? isModSet(Ref) : !isNoModRef(Ref))
        return true;
    }
    return false;
  };

  VPRecipeBase *First = Bundle.front();
  VPRecipeBase *Last = Bundle.back();
  VPBasicBlock *FirstBB = First->getParent();
  VPBasicBlock *LastBB = Last->getParent();

  // TODO: Repetitive code, can be optimized
  if (Conflicting) {
    auto CollectingConflicts = [&](VPRecipeBase &R) {
      if (ConflictsWhileSink(R)) {
        Conflicting->push_back(&R);
      }
    };

    if (FirstBB == LastBB) {
      for (VPRecipeBase &R :
           make_range(First->getIterator(), Last->getIterator()))
        CollectingConflicts(R);
      return Conflicting->empty();
    }

    for (VPRecipeBase &R : make_range(First->getIterator(), FirstBB->end()))
      CollectingConflicts(R);
    SmallVector<VPBasicBlock *, 8> Between;
    collectBlocksBetween(FirstBB, LastBB, Between);
    for (VPBasicBlock *BB : Between) {
      for (VPRecipeBase &R : *BB)
        CollectingConflicts(R);
    }

    for (VPRecipeBase &R : make_range(LastBB->begin(), Last->getIterator()))
      CollectingConflicts(R);
    return Conflicting->empty();
  }

  if (FirstBB == LastBB)
    return none_of(
        make_range(std::next(First->getIterator()), Last->getIterator()),
        ConflictsWhileSink);

  if (any_of(make_range(First->getIterator(), FirstBB->end()),
             ConflictsWhileSink))
    return false;
  SmallVector<VPBasicBlock *, 8> Between;
  collectBlocksBetween(FirstBB, LastBB, Between);
  for (VPBasicBlock *BB : Between) {
    if (any_of(*BB, ConflictsWhileSink))
      return false;
  }

  return none_of(make_range(LastBB->begin(), Last->getIterator()),
                 ConflictsWhileSink);
}

bool VPBasicSLP::mayConflict(VPRecipeBase *A, VPRecipeBase *B) const {
  if (!touchesMemory(A) || !touchesMemory(B))
    return hasEffectBeyondMemory(A) || hasEffectBeyondMemory(B);

  auto *SA = dyn_cast<VPSingleDefRecipe>(A);
  auto *SB = dyn_cast<VPSingleDefRecipe>(B);
  if (!SA || !SB || !SA->getUnderlyingValue() || !SB->getUnderlyingValue())
    return true;
  Instruction *IA = SA->getUnderlyingInstr();
  Instruction *IB = SB->getUnderlyingInstr();
  if (!IA->mayWriteToMemory() && !IB->mayWriteToMemory())
    return false;
  if (!isa<LoadInst>(IB) && !isa<StoreInst>(IB))
    return true;
  return !isNoModRef(modRefAgainst(A, B));
}

ModRefInfo VPBasicSLP::modRefAgainst(VPRecipeBase *Access,
                                     VPRecipeBase *Loc) const {
  auto [It, Inserted] = ModRefCache.try_emplace({Access, Loc});
  if (Inserted) {
    bool UsedBefore = UsedRTChecks;
    UsedRTChecks = false;
    It->second.first = computeModRefAgainst(Access, Loc);
    It->second.second = UsedRTChecks;
    UsedRTChecks |= UsedBefore;
  } else if (It->second.second) {
    UsedRTChecks = true;
  }
  return It->second.first;
}

ModRefInfo VPBasicSLP::computeModRefAgainst(VPRecipeBase *Access,
                                            VPRecipeBase *Loc) const {
  auto *SA = dyn_cast<VPSingleDefRecipe>(Access);
  auto *SL = dyn_cast<VPSingleDefRecipe>(Loc);

  if (!SA || !SL || !SA->getUnderlyingValue() || !SL->getUnderlyingValue())
    return ModRefInfo::ModRef;

  Instruction *IA = SA->getUnderlyingInstr();
  Instruction *IL = SL->getUnderlyingInstr();

  if (!IA->mayReadOrWriteMemory())
    return ModRefInfo::NoModRef;

  auto getLaneWidth = [](VPRecipeBase *R) {
    if (isa<VPWidenLoadRecipe>(R))
      if (unsigned Width = R->getExplicitVectorWidth())
        return Width;
    return 1u;
  };

  unsigned LanesA = getLaneWidth(Access);
  unsigned LanesL = getLaneWidth(Loc);

  if (LanesA == 1 && LanesL == 1 && disjointByRuntimeChecks(IA, IL))
    return ModRefInfo::NoModRef;

  auto *PtrA = getLoadStorePointerOperand(IA);
  auto *PtrL = getLoadStorePointerOperand(IL);

  if (Plan.hasPrebuiltUF() && PtrA && PtrL &&
      (isa<LoadInst>(IA) || isa<StoreInst>(IA)) &&
      (isa<LoadInst>(IL) || isa<StoreInst>(IL))) {
    Type *TyA = getLoadStoreType(IA);
    Type *TyL = getLoadStoreType(IL);
    VPValue *AddrA = isa<LoadInst>(IA) ? SA->getOperand(0) : SA->getOperand(1);
    VPValue *AddrL = isa<LoadInst>(IL) ? SL->getOperand(0) : SL->getOperand(1);
    if (TyA == TyL && getUnderlyingObject(PtrA) == getUnderlyingObject(PtrL) &&
        PtrA->getType()->getPointerAddressSpace() ==
            PtrL->getType()->getPointerAddressSpace()) {
      if (std::optional<int64_t> D =
              getElementDistance(TyA, PtrA, AddrA, PtrL, AddrL)) {
        if (*D >= int64_t(LanesA) || -*D >= int64_t(LanesL))
          return ModRefInfo::NoModRef;

        return IA->mayWriteToMemory() ? ModRefInfo::ModRef : ModRefInfo::Ref;
      }
    }
    std::optional<int64_t> PartA = getUnrollPartOf(AddrA);
    std::optional<int64_t> PartL = getUnrollPartOf(AddrL);
    if (!PartA || !PartL || *PartA != *PartL)
      return modRefAcrossCopies(IA, AddrA, LanesA, IL, AddrL, LanesL);
  }
  auto Widened = [&](Instruction *I, unsigned Lanes) {
    MemoryLocation ML = MemoryLocation::get(I);
    if (Lanes == 1)
      return ML;

    TypeSize Size = DL.getTypeStoreSize(getLoadStoreType(I));
    return ML
        .getWithNewSize(LocationSize::precise(Size.getFixedValue() * Lanes))
        .getWithoutAATags();
  };

  MemoryLocation LocL = Widened(IL, LanesL);
  if (LanesA == 1)
    return AA.getModRefInfo(IA, LocL);

  return AA.isNoAlias(Widened(IA, LanesA), LocL) ? ModRefInfo::NoModRef
                                                 : ModRefInfo::Ref;
}

ModRefInfo VPBasicSLP::modRefAcrossCopies(Instruction *IA, VPValue *AddrA,
                                          unsigned LanesA, Instruction *IL,
                                          VPValue *AddrL,
                                          unsigned LanesL) const {
  auto isConflicting = [&](const char *ReasonForConflict) {
    LLVM_DEBUG(dbgs() << "VPlanBasicSLP:   no cross-copy distance ("
                      << ReasonForConflict << ") for " << *IA << " and " << *IL
                      << "\n");
    return IA->mayWriteToMemory() ? ModRefInfo::ModRef : ModRefInfo::Ref;
  };

  Value *PtrA = getLoadStorePointerOperand(IA);
  Value *PtrL = getLoadStorePointerOperand(IL);

  if (AA.isNoAlias(MemoryLocation::getBeforeOrAfter(PtrA),
                   MemoryLocation::getBeforeOrAfter(PtrL)))
    return ModRefInfo::NoModRef;

  std::optional<int64_t> PartA = getUnrollPartOf(AddrA);
  std::optional<int64_t> PartL = getUnrollPartOf(AddrL);
  if (!PartA || !PartL)
    return isConflicting("Can't get the unroll part");

  if (getUnderlyingObject(PtrA) != getUnderlyingObject(PtrL))
    return isConflicting("different underlying objects");

  const SCEVAddRecExpr *ARA = getPredicatedAddRec(PtrA);
  const SCEVAddRecExpr *ARL = getPredicatedAddRec(PtrL);

  if (!ARA || !ARL || ARA->getLoop() != ARL->getLoop() ||
      !ARA->getLoop()->isInnermost() ||
      !ARA->getLoop()->contains(IA->getParent()) || !ARA->isAffine() ||
      !ARL->isAffine())
    return isConflicting("not an affine recurrence of the loop");

  auto *StepA = dyn_cast<SCEVConstant>(ARA->getStepRecurrence(SE));
  auto *StepL = dyn_cast<SCEVConstant>(ARL->getStepRecurrence(SE));
  if (!StepA || !StepL || StepA != StepL)
    return isConflicting("different steps");

  std::optional<int64_t> Part0 = getStartDistance(ARA, ARL);
  if (!Part0)
    return isConflicting("non-constant distance");

  TypeSize SizeA = DL.getTypeStoreSize(getLoadStoreType(IA));
  TypeSize SizeL = DL.getTypeStoreSize(getLoadStoreType(IL));
  // TODO: handle scalable sizes
  if (SizeA.isScalable() || SizeL.isScalable())
    return isConflicting("scalable size");

  int64_t Dist = *Part0 + (*PartL - *PartA) * StepA->getAPInt().getSExtValue();
  if (Dist >= int64_t(SizeA.getFixedValue() * LanesA) ||
      -Dist >= int64_t(SizeL.getFixedValue() * LanesL))
    return ModRefInfo::NoModRef;
  return isConflicting("overlapping");
}

bool VPBasicSLP::disjointByRuntimeChecks(Instruction *AI,
                                         Instruction *BI) const {
  if (!AllowRTChecks || !LAI)
    return false;
  const RuntimePointerChecking *RPC = LAI->getRuntimePointerChecking();
  if (!RPC || RPC->getChecks().empty())
    return false;

  Value *PA = getLoadStorePointerOperand(AI);
  Value *PB = getLoadStorePointerOperand(BI);
  if (!PA || !PB || PA == PB)
    return false;

  auto uniqueGroupFor = [&](Value *Ptr) -> const RuntimeCheckingPtrGroup * {
    const RuntimeCheckingPtrGroup *Found = nullptr;
    for (const RuntimeCheckingPtrGroup &G : RPC->CheckingGroups)
      for (unsigned Idx : G.Members)
        if (RPC->getPointerInfo(Idx).PointerValue == Ptr) {
          if (Found && Found != &G)
            return nullptr;
          Found = &G;
          break;
        }
    return Found;
  };

  const RuntimeCheckingPtrGroup *GA = uniqueGroupFor(PA);
  const RuntimeCheckingPtrGroup *GB = uniqueGroupFor(PB);
  if (!GA || !GB || GA == GB)
    return false;

  for (const RuntimePointerCheck &C : RPC->getChecks())
    if ((C.first == GA && C.second == GB) ||
        (C.first == GB && C.second == GA)) {
      LLVM_DEBUG(dbgs() << "VPlanBasicSLP:   runtime checks separate " << *AI
                        << " from " << *BI << "\n");
      UsedRTChecks = true;
      return true;
    }

  return false;
}

bool VPBasicSLP::canHoistBundleToFirst(
    const SLPNode &N, ArrayRef<VPRecipeBase *> Bundle,
    SmallVectorImpl<VPRecipeBase *> &ToHoist) const {
  ToHoist.clear();
  VPRecipeBase *FirstRecipe = Bundle.front();
  VPBasicBlock *FirstRecipeBB = FirstRecipe->getParent();
  if (any_of(Bundle,
             [&](VPRecipeBase *R) { return R->getParent() != FirstRecipeBB; }))
    return false;

  SmallPtrSet<const VPRecipeBase *, 8> InBundle(Bundle.begin(), Bundle.end());

  SmallVector<VPValue *, 16> Operands;
  for (VPRecipeBase *R : Bundle.drop_front())
    Operands.append(R->op_begin(), R->op_end());

  SmallPtrSet<const VPRecipeBase *, 16> Visited;
  while (!Operands.empty()) {
    VPValue *Operand = Operands.pop_back_val();
    VPRecipeBase *OperandDef = Operand->getDefiningRecipe();

    if (!OperandDef || !isInRegion(OperandDef->getParent()))
      continue;

    auto It = LaneOwner.find(OperandDef);
    if (It != LaneOwner.end()) {
      VPRecipeBase *InsertPt = Nodes[It->second].InsertPt;
      if (!InsertPt ||
          (InsertPt != FirstRecipe && !precedes(InsertPt, FirstRecipe)))
        return false;
      continue;
    }

    // TODO: inBundle.contains(Def) == true ideally shouldn't reach. Add a
    // legality check before the scheduler.
    if (OperandDef == FirstRecipe || precedes(OperandDef, FirstRecipe) ||
        InBundle.contains(OperandDef))
      continue;

    if (!isPureRecipe(OperandDef))
      return false;

    if (auto *SD = dyn_cast<VPSingleDefRecipe>(OperandDef))
      if (SD->getUnderlyingValue()) {
        Instruction *I = SD->getUnderlyingInstr();
        if (I && (I->mayThrow() || !I->willReturn()))
          return false;
      }

    if (!Visited.insert(OperandDef).second)
      continue;
    if (Visited.size() >
        Opts.vplan_basic_slp_max_schedule_moves * Bundle.size())
      return false;
    ToHoist.push_back(OperandDef);
    Operands.append(OperandDef->op_begin(), OperandDef->op_end());
  }

  bool IsLoad = N.Kind == NodeKind::Load;
  bool IsMemory = IsLoad || N.Kind == NodeKind::Store;
  for (VPRecipeBase *B : Bundle.drop_front()) {
    auto *BR = dyn_cast<VPSingleDefRecipe>(B);
    if (!BR || !BR->getUnderlyingValue())
      return false;
    for (VPRecipeBase &R :
         make_range(FirstRecipe->getIterator(), BR->getIterator())) {
      if (InBundle.contains(&R))
        continue;
      if (isa<VPBranchOnMaskRecipe>(&R))
        return false;
      if (isPureRecipe(&R))
        continue;
      auto *RR = dyn_cast<VPSingleDefRecipe>(&R);
      if (!RR || !RR->getUnderlyingValue()) {
        if (IsMemory)
          return false;
        continue;
      }
      Instruction *RRI = RR->getUnderlyingInstr();
      if (RRI->mayThrow() || !RRI->willReturn())
        return false;
      if (!IsMemory || !RRI->mayReadOrWriteMemory())
        continue;
      if (!isa<LoadInst>(RRI) && !isa<StoreInst>(RRI))
        return false;
      ModRefInfo Ref = modRefAgainst(&R, B);
      if (IsLoad ? isModSet(Ref) : !isNoModRef(Ref)) {
        return false;
      }
    }
  }
  return true;
}

void VPBasicSLP::VPBlockScheduling::reset(VPBasicBlock *NewBB) {
  ++RegionID;
  BB = NewBB;
  RegionBegin = RegionEnd = nullptr;
  FirstLoadStore = nullptr;
  Bundles.clear();
  Order.clear();
  ReadyList = {};
  DepsValid = false;
}

bool VPBasicSLP::VPBlockScheduling::startNewAttempt(VPBasicBlock *NewBB) {
  if (BB != NewBB)
    return false;

  // The bundles belong to the attempt that has just ended.
  for (VPScheduleBundle &B : Bundles) {
    for (VPScheduleData *SD : B.members())
      SD->Bundle = nullptr;
  }

  Bundles.clear();
  ReadyList = {};

  if (DepsValid && !SkippedBundleEdge) {
    for (auto [M, SD] : DroppedMemoryDeps) {
      M->MemoryDependencies.push_back(SD);
      SD->Dependencies++;
    }
  } else {
    DepsValid = false;
  }

  DroppedMemoryDeps.clear();
  SkippedBundleEdge = false;
  RegionMoved = false;

  // The recipes may have been moved and put back, syncRegion will detect this
  return syncRegion() && DepsValid;
}

bool VPBasicSLP::VPBlockScheduling::syncRegion() {
  if (!RegionBegin)
    return true;

  bool isValid = DepsValid;
  DepsValid = false;
  for (VPScheduleBundle &B : Bundles) {
    for (VPScheduleData *SD : B.members()) {
      if (SD->R->getParent() != BB)
        return false;
    }
  }

  for (auto &[R, SD] : Map) {
    if (SD->RegionID == RegionID && R->getParent() != BB)
      SD->RegionID = RegionID - 1;
  }

  VPRecipeBase *FirstRecipe = nullptr;
  VPRecipeBase *LastRecipe = nullptr;
  for (VPRecipeBase &R : *BB) {
    if (getData(&R)) {
      if (!FirstRecipe)
        FirstRecipe = &R;
      LastRecipe = &R;
    }
  }

  RegionBegin = FirstRecipe;
  RegionEnd = LastRecipe;

  if (!FirstRecipe)
    return true;

  for (VPRecipeBase *R = FirstRecipe;; R = R->getNextNode()) {
    if (!getData(R)) {
      if (!canCover(R))
        return false;
      initData(R);
    }
    if (R == LastRecipe)
      break;
  }
  if (isValid) {
    unsigned Idx = 0;
    for (VPRecipeBase *R = FirstRecipe;; R = R->getNextNode()) {
      if (Idx == Order.size() || Order[Idx] != getData(R))
        return true;
      Idx++;
      if (R == LastRecipe)
        break;
    }
    DepsValid = (Idx == Order.size());
  }
  return true;
}

bool VPBasicSLP::VPBlockScheduling::canCover(const VPRecipeBase *R) {
  return !isPhiLike(R);
}

void VPBasicSLP::VPBlockScheduling::initData(VPRecipeBase *R) {
  if (isPhiLike(R))
    return;
  VPScheduleData *&Slot = Map[R];
  if (!Slot) {
    Storage.emplace_back();
    Slot = &Storage.back();
  }
  Slot->R = R;
  Slot->RegionID = RegionID;
  Slot->Bundle = nullptr;
  Slot->Dependencies = 0;
  Slot->UnscheduledDeps = 0;
  Slot->MemoryDependencies.clear();
  Slot->ControlDependencies.clear();
  Slot->NextLoadStore = nullptr;
  Slot->IsScheduled = false;
  Slot->HasDeps = false;
  Slot->HasBarrierAfter = false;
}

bool VPBasicSLP::VPBlockScheduling::extendRegion(VPRecipeBase *R) {
  if (R->getParent() != BB)
    return false;
  if (getData(R))
    return true;

  if (!RegionBegin) {
    RegionBegin = RegionEnd = R;
    initData(R);
    DepsValid = false;
    return true;
  }

  if (SLP.precedes(R, RegionBegin)) {
    for (VPRecipeBase *P = RegionBegin->getPrevNode(); P;
         P = P->getPrevNode()) {
      if (!canCover(P))
        return false;
      initData(P);
      RegionBegin = P;
      if (P == R)
        return true;
    }
    return false;
  }

  for (VPRecipeBase *P = RegionEnd->getNextNode(); P; P = P->getNextNode()) {
    if (!canCover(P))
      return false;
    initData(P);
    RegionEnd = P;
    if (P == R)
      return true;
  }
  return false;
}

void VPBasicSLP::VPBlockScheduling::calculateDependencies(
    VPScheduleData *SD, VPScheduleData *From, VPScheduleData *FromMem) {
  bool ExtendingTheDependencyGraph = From != nullptr;
  if (!ExtendingTheDependencyGraph) {
    if (SD->HasDeps)
      return;
    SD->HasDeps = true;
  }

  auto IsCandidate = [&](const VPScheduleData *D) {
    return !ExtendingTheDependencyGraph || !D->HasDeps;
  };

  assert((!ExtendingTheDependencyGraph || (SD->HasDeps && !From->HasDeps)) &&
         "extending a recipe the graph does not cover yet");

  for (VPValue *Def : SD->R->definedValues()) {
    for (VPUser *U : Def->users()) {
      if (auto *UR = dyn_cast<VPRecipeBase>(U)) {
        VPScheduleData *UD = getData(UR);
        if (UD && IsCandidate(UD)) {
          SD->Dependencies++;
          if (!UD->IsScheduled)
            SD->UnscheduledDeps++;
        }
      }
    }
  }

  if (touchesMemory(SD->R)) {
    for (VPScheduleData *Nx = ExtendingTheDependencyGraph ? FromMem
                                                          : SD->NextLoadStore;
         Nx; Nx = Nx->NextLoadStore) {
      // Part of the same bundle/packing
      if (SD->Bundle && SD->Bundle == Nx->Bundle) {
        SkippedBundleEdge = true;
        continue;
      }

      // No alias between the two
      if (!SLP.mayConflict(SD->R, Nx->R))
        continue;

      Nx->MemoryDependencies.push_back(SD);
      SD->Dependencies++;
      if (!Nx->IsScheduled)
        SD->UnscheduledDeps++;
    }
  }
  auto AddControlEdge = [](VPScheduleData *SD, VPScheduleData *ND) {
    ND->ControlDependencies.push_back(SD);
    SD->Dependencies++;
    if (!ND->IsScheduled)
      SD->UnscheduledDeps++;
  };

  VPRecipeBase *FirstAfter =
      ExtendingTheDependencyGraph ? From->R : SD->R->getNextNode();

  if (mayNotTransferControl(SD->R)) {
    for (VPRecipeBase *Nx = FirstAfter; Nx; Nx = Nx->getNextNode()) {
      VPScheduleData *ND = getData(Nx);
      if (!ND)
        break;
      if (!touchesMemory(Nx) && !mayNotTransferControl(Nx) &&
          !isUnsafeToSpeculate(Nx))
        continue;
      AddControlEdge(SD, ND);
    }
  }
  if (!SD->HasBarrierAfter && touchesMemory(SD->R) && mayWriteMemory(SD->R)) {
    for (VPRecipeBase *Nx = FirstAfter; Nx; Nx = Nx->getNextNode()) {
      VPScheduleData *ND = getData(Nx);
      if (!ND)
        break;
      if (!mayNotTransferControl(Nx))
        continue;
      AddControlEdge(SD, ND);
      SD->HasBarrierAfter = true;
      break;
    }
  }
}

bool VPBasicSLP::VPBlockScheduling::tryScheduleBundle(
    ArrayRef<VPRecipeBase *> Bundle) {
  if (Bundle.empty())
    return true;

  for (VPRecipeBase *R : Bundle) {
    if (isPhiLike(R))
      return false;
    if (!extendRegion(R))
      return false;
  }

  rebuildDependencies();

  Bundles.emplace_back();
  VPScheduleBundle &B = Bundles.back();
  for (VPRecipeBase *R : Bundle) {
    VPScheduleData *SD = getData(R);
    assert(SD && "extendRegion is not working correctly");
    SD->Bundle = &B;
    B.add(SD);
  }

  // Memory dependencies between two recipes in the same bundle
  // can be dropped
  SmallVector<std::pair<VPScheduleData *, VPScheduleData *>, 8>
      MemoryDepsDropped;
  for (VPScheduleData *M : B.members()) {
    erase_if(M->MemoryDependencies, [&](VPScheduleData *SD) {
      if (SD->Bundle != &B)
        return false;
      SD->Dependencies--;
      MemoryDepsDropped.emplace_back(M, SD);
      return true;
    });
  }

  resetSchedule();

  bool IsReady = B.isReady();
  while (!IsReady) {
    VPScheduleData *PickSD = pickReady();
    if (!PickSD)
      break;

    if (VPScheduleBundle *PB = PickSD->Bundle) {
      for (VPScheduleData *M : PB->members())
        release(M);

      PB->setScheduled(true);
    } else {
      release(PickSD);
    }
    IsReady = B.isReady();
  }

  resetSchedule();

  if (!IsReady) {
    for (VPScheduleData *M : B.members())
      M->Bundle = nullptr;

    for (auto [M, SD] : MemoryDepsDropped) {
      M->MemoryDependencies.push_back(SD);
      SD->Dependencies++;
    }
    Bundles.pop_back();
    resetSchedule();
    return false;
  }

  DroppedMemoryDeps.append(MemoryDepsDropped.begin(), MemoryDepsDropped.end());

  return true;
}

void VPBasicSLP::VPBlockScheduling::rebuildDependencies() {
  if (!RegionBegin)
    return;

  // Whether to rebuild the full dependency graph
  bool Full = !DepsValid || RegionMoved;
  RegionMoved = false;

  VPRecipeBase *GrownFrom =
      !Full && DepsEnd != RegionEnd ? DepsEnd->getNextNode() : nullptr;

  DepsValid = true;
  DepsEnd = RegionEnd;

  if (Full) {
    DroppedMemoryDeps.clear();
    SkippedBundleEdge = false;
    // FLusing out the earlier entries
    for (VPRecipeBase *R = RegionBegin;; R = R->getNextNode()) {
      if (VPScheduleData *SD = getData(R)) {
        SD->HasDeps = false;
        SD->HasBarrierAfter = false;
        SD->Dependencies = 0;
        SD->UnscheduledDeps = 0;
        SD->MemoryDependencies.clear();
        SD->ControlDependencies.clear();
        SD->NextLoadStore = nullptr;
        SD->IsScheduled = false;
      }
      if (R == RegionEnd)
        break;
    }
  }

  VPScheduleData *Prev = nullptr;
  FirstLoadStore = nullptr;

  // Getting all the memory operations in the region
  for (VPRecipeBase *R = RegionBegin;; R = R->getNextNode()) {
    VPScheduleData *SD = getData(R);
    if (SD && touchesMemory(R)) {
      if (!Prev)
        FirstLoadStore = SD;
      else
        Prev->NextLoadStore = SD;
      Prev = SD;
    }
    if (R == RegionEnd)
      break;
  }

  if (Prev)
    Prev->NextLoadStore = nullptr;

  if (GrownFrom) {
    VPScheduleData *From = getData(GrownFrom);
    VPScheduleData *FromMem = nullptr;

    for (VPRecipeBase *R = GrownFrom;; R = R->getNextNode()) {
      if (touchesMemory(R)) {
        FromMem = getData(R);
        break;
      }
      if (R == RegionEnd)
        break;
    }
    for (VPRecipeBase *R = RegionBegin; R != GrownFrom; R = R->getNextNode()) {
      VPScheduleData *SD = getData(R);
      if (SD && SD->HasDeps)
        calculateDependencies(SD, From, FromMem);
    }
  }

  for (VPRecipeBase *R = RegionBegin;; R = R->getNextNode()) {
    if (VPScheduleData *SD = getData(R))
      calculateDependencies(SD);
    if (R == RegionEnd)
      break;
  }

  int Idx = 0;
  Order.clear();
  for (VPRecipeBase *R = RegionBegin;; R = R->getNextNode()) {
    if (VPScheduleData *SD = getData(R)) {
      SD->Priority = Idx++;
      Order.push_back(SD);
    }
    if (R == RegionEnd)
      break;
  }
}

void VPBasicSLP::VPBlockScheduling::enqueueIfReady(VPScheduleData *SD) {
  // Putting the bundle in ready queue if all the recipes in it are ready or
  // scheduled
  if (VPScheduleBundle *B = SD->Bundle) {
    if (B->isScheduled() || !B->isReady())
      return;
    SD = B->leader();
  } else if (SD->IsScheduled || !SD->isReady()) {
    return;
  }
  ReadyList.push(SD);
}

void VPBasicSLP::VPBlockScheduling::release(VPScheduleData *SD) {
  SD->IsScheduled = true;
  auto Decrement = [&](VPScheduleData *D) {
    D->UnscheduledDeps--;
    if (D->UnscheduledDeps == 0)
      enqueueIfReady(D);
  };

  for (VPValue *Op : SD->R->operands()) {
    if (VPRecipeBase *Def = Op->getDefiningRecipe())
      if (VPScheduleData *DD = getData(Def))
        Decrement(DD);
  }
  for (VPScheduleData *MemDep : SD->MemoryDependencies)
    Decrement(MemDep);
  for (VPScheduleData *CtrlDep : SD->ControlDependencies)
    Decrement(CtrlDep);
}

VPScheduleData *VPBasicSLP::VPBlockScheduling::pickReady() {
  while (!ReadyList.empty()) {
    VPScheduleData *SD = ReadyList.top();
    ReadyList.pop();
    bool Ready = SD->Bundle
                     ? SD->Bundle->isReady() && !SD->Bundle->isScheduled()
                     : SD->isReady() && !SD->IsScheduled;
    if (Ready)
      return SD;
  }

  return nullptr;
}

void VPBasicSLP::VPBlockScheduling::resetSchedule() {
  for (VPScheduleData *SD : Order) {
    SD->IsScheduled = false;
    SD->UnscheduledDeps = SD->Dependencies;
  }

  // Resetting the bundles
  for (VPScheduleBundle &B : Bundles)
    B.setScheduled(false);

  ReadyList = {};

  for (VPScheduleData *SD : Order)
    if (getData(SD->R) == SD)
      enqueueIfReady(SD);
}

void VPBasicSLP::VPBlockScheduling::scheduleRegion() {
  if (!RegionBegin)
    return;

  rebuildDependencies();
  resetSchedule();

  VPRecipeBase *LastScheduled = RegionEnd->getNextNode();
  auto Place = [&](VPScheduleData *SD) {
    VPRecipeBase *R = SD->R;
    if (R->getNextNode() != LastScheduled) {
      R->removeFromParent();
      if (LastScheduled)
        R->insertBefore(LastScheduled);
      else
        R->insertBefore(BB->end());
    }
    LastScheduled = R;
  };

  while (VPScheduleData *Best = pickReady()) {
    if (VPScheduleBundle *B = Best->Bundle) {
      SmallVector<VPScheduleData *, 8> Members(B->members());

      // Sorting the members in terms of their position in the program
      sort(Members, [](const VPScheduleData *A, const VPScheduleData *C) {
        return A->Priority < C->Priority;
      });
      for (VPScheduleData *M : reverse(Members))
        Place(M);
      for (VPScheduleData *M : Members)
        release(M);
      B->setScheduled(true);
    } else {
      Place(Best);
      release(Best);
    }
  }

  // As we have moved recipes around, the dependency graph is no longer valid
  RegionMoved = true;
}

bool VPBasicSLP::trySchedule(const SLPNode &N,
                             ArrayRef<VPRecipeBase *> Bundle) {
  if (canSinkBundle(N, Bundle))
    return true;

  VPRecipeBase *LastRecipe = Bundle.back();
  VPBasicBlock *LastRecipeBB = LastRecipe->getParent();
  if (Bundle.front()->getParent() != LastRecipeBB)
    return false;

  SmallVector<VPRecipeBase *, 4> Blockers;
  if (canSinkBundle(N, Bundle, &Blockers))
    return true;
  if (Blockers.empty() ||
      Blockers.size() > Opts.vplan_basic_slp_max_schedule_moves)
    return false;

  SmallPtrSet<const VPRecipeBase *, 8> Moving(Blockers.begin(), Blockers.end());

  for (VPRecipeBase *B : Blockers) {
    auto *BR = dyn_cast<VPSingleDefRecipe>(B);
    if (!BR || !BR->getUnderlyingValue())
      return false;
    Instruction *BRI = BR->getUnderlyingInstr();
    if (BRI->mayThrow() || !BRI->willReturn())
      return false;
    if (auto *LI = dyn_cast<LoadInst>(BRI); LI && !LI->isSimple())
      return false;
    if (auto *SI = dyn_cast<StoreInst>(BRI); SI && !SI->isSimple())
      return false;

    auto ItBegin = std::next(B->getIterator());
    auto ItEnd = std::next(LastRecipe->getIterator());

    for (VPRecipeBase &R : make_range(ItBegin, ItEnd)) {
      if (Moving.contains(&R))
        continue;

      if (any_of(R.operands(),
                 [&](VPValue *Op) { return Op->getDefiningRecipe() == B; }))
        return false;

      if (mayConflict(B, &R))
        return false;
    }
  }

  VPRecipeBase *InsertAfter = LastRecipe;
  for (VPRecipeBase *B : Blockers) {
    B->moveAfter(InsertAfter);
    InsertAfter = B;
  }

  // Renumbering the recipes in the block
  Pos.clear();
  numberRecipes(Region, Pos);

  assert(canSinkBundle(N, Bundle) && "Sinking bundle failed");
  return true;
}

InstructionCost VPBasicSLP::nodeVectorCost(const SLPNode &N) const {
  const auto CostKind = TTI::TCK_RecipThroughput;
  if (!N.ReuseMask.empty()) {
    SLPNode Narrow = N;
    Narrow.ReuseMask.clear();
    InstructionCost NarrowCost = nodeVectorCost(Narrow);
    if (!NarrowCost.isValid())
      return NarrowCost;

    Type *ScalarTy = N.scalarType();
    // Without a valid scalar element type the reuse shuffle cannot be costed.
    if (!ScalarTy || !isValidSLPVectorElementType(ScalarTy))
      return InstructionCost::getInvalid();

    auto *SrcTy = getSLPPackedType(ScalarTy, N.lanes());
    auto DestTy = getSLPPackedType(ScalarTy, N.resultLanes());
    return NarrowCost + TTI.getShuffleCost(TTI::SK_PermuteSingleSrc, DestTy,
                                           SrcTy, CostKind, N.ReuseMask);
  }

  unsigned Width = N.lanes();
  auto Packed = [&](Type *ScalarTy) {
    return getSLPPackedType(ScalarTy, Width);
  };

  if (N.isGather()) {
    Type *ScalarTy = laneType(N.Lanes[0]);
    if (!ScalarTy || !isValidSLPVectorElementType(ScalarTy))
      return InstructionCost::getInvalid();

    VectorType *VecTy = Packed(ScalarTy);
    if (allLanesConstant(N.Lanes))
      return 0;

    if (all_of(N.Lanes, [](const VPValue *V) {
          return vputils::isLoopInvariantInLoop(V);
        }))
      return 0;

    if (all_equal(N.Lanes))
      return TTI.getShuffleCost(TTI::SK_Broadcast, VecTy, VecTy, CostKind);

    InstructionCost Cost = 0;
    for (unsigned Lane = 0; Lane != Width; ++Lane)
      Cost += TTI.getVectorInstrCost(Instruction::InsertElement, VecTy,
                                     CostKind, Lane);
    return Cost;
  }

  Instruction *MainInstr = N.mainInstr();

  if (N.Kind == NodeKind::Load) {
    unsigned BaseLane = llvm::find(N.Offsets, 0) - N.Offsets.begin();
    auto *LI = cast<LoadInst>(N.getLaneInstr(BaseLane));
    Align A = getLoadStoreAlignment(LI);
    unsigned AS = LI->getPointerAddressSpace();
    VectorType *VecTy = Packed(N.scalarType());
    InstructionCost Cost =
        TTI.getMemoryOpCost(Instruction::Load, VecTy, A, AS, CostKind);
    if (!N.Offsets.empty()) {
      bool IsReverse = all_of(enumerate(N.Offsets), [Width](auto P) {
        return P.value() == (int)(Width - 1 - P.index());
      });

      Cost += TTI.getShuffleCost(IsReverse ? TTI::SK_Reverse
                                           : TTI::SK_PermuteSingleSrc,
                                 VecTy, VecTy, CostKind, N.Offsets);
    }
    return Cost;
  }

  if (N.Kind == NodeKind::Store) {
    unsigned BaseLane = N.Offsets.empty() ? 0 : (unsigned)N.Offsets[0];
    auto *SI = cast<StoreInst>(N.getLaneInstr(BaseLane));
    VectorType *VecTy = Packed(N.scalarType());
    InstructionCost Cost = TTI.getMemoryOpCost(
        Instruction::Store, VecTy, getLoadStoreAlignment(SI),
        SI->getPointerAddressSpace(), CostKind);
    if (!N.Offsets.empty()) {
      bool IsReverse = all_of(enumerate(N.Offsets), [Width](auto P) {
        return P.value() == (int)(Width - 1 - P.index());
      });
      Cost += TTI.getShuffleCost(IsReverse ? TTI::SK_Reverse
                                           : TTI::SK_PermuteSingleSrc,
                                 VecTy, VecTy, CostKind, N.Offsets);
    }
    return Cost;
  }

  Type *ResultTy = N.scalarType();
  if (!isValidSLPVectorElementType(ResultTy))
    return InstructionCost::getInvalid();

  unsigned Opcode = N.opcode();

  if (Instruction::isCast(Opcode))
    return TTI.getCastInstrCost(
        Opcode, Packed(ResultTy), Packed(MainInstr->getOperand(0)->getType()),
        TTI::CastContextHint::None, CostKind, MainInstr);

  if (Opcode == Instruction::ICmp || Opcode == Instruction::FCmp) {
    VectorType *OpTy = Packed(MainInstr->getOperand(0)->getType());
    return TTI.getCmpSelInstrCost(Opcode, OpTy,
                                  CmpInst::makeCmpResultType(OpTy),
                                  lanePredicate(N.Lanes[0]), CostKind);
  }

  if (Opcode == Instruction::Select)
    return TTI.getCmpSelInstrCost(Instruction::Select, Packed(ResultTy),
                                  Packed(MainInstr->getOperand(0)->getType()),
                                  CmpInst::BAD_ICMP_PREDICATE, CostKind);

  if (Opcode == Instruction::GetElementPtr)
    return 0;

  return TTI.getArithmeticInstrCost(Opcode, Packed(ResultTy), CostKind);
}

InstructionCost VPBasicSLP::treeVectorCost() const {
  InstructionCost Cost = 0;
  for (const SLPNode &N : Nodes) {
    InstructionCost NodeCost = nodeVectorCost(N);
    if (!NodeCost.isValid())
      return InstructionCost::getInvalid();
    Cost += NodeCost;
  }
  for (const ExternalUse &EU : ExternalUses) {
    const SLPNode &N = Nodes[EU.NodeIdx];
    Type *ScalarTy = N.scalarType();
    if (!isValidSLPVectorElementType(ScalarTy))
      return InstructionCost::getInvalid();
    Cost += TTI.getVectorInstrCost(Instruction::ExtractElement,
                                   getSLPPackedType(ScalarTy, N.lanes()),
                                   TTI::TCK_RecipThroughput, EU.Lane);
  }
  return Cost;
}

InstructionCost VPBasicSLP::treeScalarCost() const {
  const auto CostKind = TTI::TCK_RecipThroughput;
  InstructionCost Cost = 0;
  for (const VPRecipeBase *R : Members) {
    auto *I = cast<VPSingleDefRecipe>(R)->getUnderlyingInstr();
    InstructionCost IC;
    IC = TTI.getInstructionCost(I, CostKind);
    if (!IC.isValid())
      return InstructionCost::getInvalid();
    Cost += IC;
  }
  return Cost;
}

bool VPBasicSLP::isProfitable() const {
  InstructionCost VectorCost = treeVectorCost();
  InstructionCost ScalarCost = treeScalarCost();

  if (!VectorCost.isValid() || !ScalarCost.isValid())
    return false;

  return VectorCost <= ScalarCost;
}

VPValue *VPBasicSLP::emit(unsigned Idx, VPRecipeBase *ParentInsertPt,
                          DebugLoc UserDL) {
  if (Nodes[Idx].Emitted)
    return Nodes[Idx].Packed;

  if (!Nodes[Idx].ReuseMask.empty()) {
    SmallVector<int, 8> Mask = Nodes[Idx].ReuseMask;
    Nodes[Idx].ReuseMask.clear();
    VPValue *Narrow = emit(Idx, ParentInsertPt, UserDL);
    Nodes[Idx].ReuseMask = Mask;
    if (!Narrow)
      return nullptr;
    VPRecipeBase *InsertAt =
        (Nodes[Idx].InsertPt && Nodes[Idx].InsertPt->getNextNode())
            ? Nodes[Idx].InsertPt->getNextNode()
            : ParentInsertPt;

    auto *NewShuffle =
        new VPInstruction(Instruction::ShuffleVector, {Narrow}, {}, {}, UserDL,
                          "slp.shuffle", Nodes[Idx].scalarType());

    NewShuffle->setExplicitVectorWidth(Nodes[Idx].resultLanes());
    NewShuffle->setLanePermute(Mask);
    NewShuffle->insertBefore(InsertAt);

    Nodes[Idx].Packed = NewShuffle;
    Nodes[Idx].Emitted = true;
    return NewShuffle;
  }

  Nodes[Idx].Emitted = true;
  unsigned Width = Nodes[Idx].lanes();

  if (Nodes[Idx].isGather()) {
    auto *NewGather = new VPInstruction(VPInstruction::BuildVector,
                                        Nodes[Idx].Lanes, {}, {}, UserDL);

    VPRecipeBase *InsertAt =
        Nodes[Idx].InsertPt ? Nodes[Idx].InsertPt : ParentInsertPt;

    NewGather->setExplicitVectorWidth(Width);
    NewGather->insertBefore(InsertAt);
    Nodes[Idx].Packed = NewGather;
    return NewGather;
  }

  VPRecipeBase *InsertAt = Nodes[Idx].InsertPt;
  Type *ScalarTy = Nodes[Idx].scalarType();

  switch (Nodes[Idx].Kind) {
  case NodeKind::Load: {
    ArrayRef<int> Offsets = Nodes[Idx].Offsets;
    unsigned BaseLane = 0;
    if (!Offsets.empty())
      BaseLane = std::distance(Offsets.begin(), llvm::find(Offsets, 0));

    auto *BaseInstr = cast<LoadInst>(Nodes[Idx].getLaneInstr(BaseLane));
    auto NewLoad = new VPWidenLoadRecipe(
        *BaseInstr, Nodes[Idx].getLaneRecipe(BaseLane)->getOperand(0), nullptr,
        true, BaseInstr->getAlign(), VPIRMetadata(), BaseInstr->getDebugLoc());

    NewLoad->setExplicitVectorWidth(Width);
    if (!isIdentityPermute(Offsets))
      NewLoad->setLanePermute(Offsets);
    NewLoad->insertBefore(InsertAt);
    Nodes[Idx].Packed = NewLoad;
    return NewLoad;
  }
  case NodeKind::Bundle: {
    Instruction *MainInstr = Nodes[Idx].mainInstr();
    DebugLoc DL = MainInstr->getDebugLoc();
    SmallVector<VPValue *, 3> Ops;
    for (unsigned Op : Nodes[Idx].Operands)
      Ops.push_back(emit(Op, InsertAt, DL));

    VPIRFlags Flags;
    if (isa<FCmpInst>(MainInstr))
      Flags = VPIRFlags(lanePredicate(Nodes[Idx].Lanes[0]), FastMathFlags());
    else if (isa<ICmpInst>(MainInstr))
      Flags = VPIRFlags(lanePredicate(Nodes[Idx].Lanes[0]));
    else
      Flags = VPIRFlags::getDefaultFlags(Nodes[Idx].opcode(), ScalarTy);

    VPSingleDefRecipe *NewBundle;
    if (auto *Gep = dyn_cast<GetElementPtrInst>(MainInstr))
      NewBundle = new VPWidenGEPRecipe(Gep->getSourceElementType(), Ops, Flags,
                                       DL, nullptr);
    else if (MainInstr->isCast())
      NewBundle =
          new VPWidenCastRecipe(Instruction::CastOps(MainInstr->getOpcode()),
                                Ops[0], ScalarTy, nullptr, Flags, {}, DL);
    else
      NewBundle = new VPWidenRecipe(Nodes[Idx].opcode(), Ops, Flags, {}, DL);

    NewBundle->setExplicitVectorWidth(Width);
    NewBundle->setUnderlyingValue(MainInstr);
    NewBundle->insertBefore(InsertAt);
    Nodes[Idx].Packed = NewBundle;
    return NewBundle;
  }
  case NodeKind::Store: {
    ArrayRef<int> Mask = Nodes[Idx].Offsets;
    unsigned BaseLane = Mask.empty() ? 0 : (unsigned)Mask[0];
    auto *SI = cast<StoreInst>(Nodes[Idx].getLaneInstr(BaseLane));
    VPValue *Val = emit(Nodes[Idx].Operands[0], InsertAt, SI->getDebugLoc());
    VPValue *Addr = Nodes[Idx].getLaneRecipe(BaseLane)->getOperand(1);
    auto *NewStore =
        new VPWidenStoreRecipe(*SI, Addr, Val, nullptr, true, SI->getAlign(),
                               VPIRMetadata(), SI->getDebugLoc());

    NewStore->setExplicitVectorWidth(Width);
    if (!isIdentityPermute(Mask))
      NewStore->setLanePermute(Mask);
    NewStore->insertBefore(InsertAt);
    return nullptr;
  }
  case NodeKind::Gather:
    llvm_unreachable("Already handled");
  }
  llvm_unreachable("Unhandled node kind");
}

void VPBasicSLP::materializeExternalUses() {
  for (const ExternalUse &EU : ExternalUses) {
    const SLPNode &N = Nodes[EU.NodeIdx];
    VPValue *EmittedInst = N.Packed;

    // In case of shuffle, get the widened source.
    if (!N.ReuseMask.empty())
      EmittedInst = cast<VPInstruction>(EmittedInst)->getOperand(0);

    Type *IdxTy = Type::getInt32Ty(N.scalarType()->getContext());
    VPValue *LaneIdx = Plan.getConstantInt(IdxTy, EU.Lane);

    auto *NewExtract =
        new VPInstruction(Instruction::ExtractElement, {EmittedInst, LaneIdx},
                          {}, {}, N.getLaneInstr(EU.Lane)->getDebugLoc(),
                          "slp.externaluse.extract", N.scalarType());
    NewExtract->insertBefore(N.InsertPt);
    auto OutsideCheck = [&](VPUser *U) {
      auto *R = dyn_cast<VPRecipeBase>(U);
      return R && !MemberSet.contains(R);
    };
    N.Lanes[EU.Lane]->replaceUsesWithIf(NewExtract, OutsideCheck);
  }
}

void VPBasicSLP::vectorizeTree() {
  emit(0, Nodes[0].InsertPt, Nodes[0].InsertPt->getDebugLoc());

  materializeExternalUses();

  UnrollPartCache.clear();

  // Updating the ModRefInfo cache.
  SmallPtrSet<VPRecipeBase *, 32> Erased(llvm::from_range, Members);
  ModRefCache.remove_if([&](const auto &KV) {
    return Erased.contains(KV.first.first) || Erased.contains(KV.first.second);
  });

  // TODO: Check this as it shouldn't get triggered
  for (VPRecipeBase *R : reverse(Members)) {
    assert(all_of(R->definedValues(),
                  [](VPValue *V) { return V->getNumUsers() == 0; }) &&
           "erasing a lane that is still read");
    R->eraseFromParent();
  }

  numberRecipes(Region, Pos);
  OrderBeforeAttempt.clear();
}

// Current unrollByUF can't handle ExtractLastLane (ExtractLastPart( x )) for
// scalar VF. This function will fold ExtractLastLane with it's input
void VPlanTransforms::foldSLPSubstrateExtracts(VPlan &Plan) {
  assert(Plan.hasScalarVFOnly() && "This path is only for scalar VF");

  for (VPBasicBlock *VPBB : VPBlockUtils::blocksOnly<VPBasicBlock>(
           vp_depth_first_deep(Plan.getEntry()))) {
    for (VPRecipeBase &R : make_early_inc_range(*VPBB)) {
      auto *VPI = dyn_cast<VPInstruction>(&R);
      if (!VPI || VPI->getOpcode() != VPInstruction::ExtractLastLane)
        continue;
      VPI->replaceAllUsesWith(VPI->getOperand(0));
      VPI->eraseFromParent();
    }
  }
}

bool VPlanTransforms::hoistLoopInvariants(VPlan &Plan) {
  VPRegionBlock *Region = Plan.getVectorLoopRegion();
  VPBasicBlock *Preheader = Plan.getVectorPreheader();
  if (!Region || !Preheader)
    return false;

  bool Changed = false;
  bool Continue = true;
  while (Continue) {
    Continue = false;
    for (VPBasicBlock *VPBB : regionBlocks(Region)) {
      for (VPRecipeBase &R : make_early_inc_range(*VPBB)) {
        auto *Def = dyn_cast<VPSingleDefRecipe>(&R);
        if (!Def || R.isPhi() || &R == VPBB->getTerminator())
          continue;
        if (!all_of(R.operands(), [](VPValue *Op) {
              return Op->isDefinedOutsideLoopRegions();
            }))
          continue;

        auto *VPI = dyn_cast<VPInstruction>(&R);
        auto *I = dyn_cast_or_null<Instruction>(Def->getUnderlyingValue());
        if (!I) {
          if (!VPI || !is_contained({unsigned(VPInstruction::BuildVector),
                                     unsigned(Instruction::ShuffleVector),
                                     unsigned(Instruction::ExtractElement),
                                     unsigned(Instruction::InsertElement)},
                                    VPI->getOpcode()))
            continue;
        } else {
          if (I->isTerminator() || isa<PHINode>(I))
            continue;
          if (I->mayReadOrWriteMemory() || I->mayHaveSideEffects() ||
              !isSafeToSpeculativelyExecute(I))
            continue;

          // Insurance check to be sure VPI/R does not have any extra properties
          // that I doesn't have.
          bool IsEqualToI = VPI && (VPI->getOpcode() == I->getOpcode());
          if (!IsEqualToI &&
              (R.mayReadOrWriteMemory() || R.mayHaveSideEffects()))
            continue;
          if (R.hasExplicitVectorWidth() && I->isIntDivRem())
            continue;
        }

        R.moveBefore(Preheader->getTerminator()
                         ? Preheader->getTerminator()->getIterator()
                         : Preheader->end());
        Changed = true;
        Continue = true;
      }
    }
  }
  return Changed;
}

void VPlanTransforms::materializeSLPLeftovers(VPlan &Plan) {
  VPRegionBlock *Region = Plan.getVectorLoopRegion();
  if (!Region)
    return;
  SmallVector<VPBasicBlock *, 8> Blocks(VPBlockUtils::blocksOnly<VPBasicBlock>(
      vp_depth_first_shallow(Region->getEntry())));

  if (VPBasicBlock *Preheader = Plan.getVectorPreheader())
    Blocks.push_back(Preheader);

  for (VPBasicBlock *VPBB : Blocks) {
    for (VPRecipeBase &R : make_early_inc_range(*VPBB)) {
      auto *VPI = dyn_cast<VPInstruction>(&R);
      if (!VPI)
        continue;
      if (isa<VPPhi>(VPI))
        continue;
      if (VPI == VPBB->getTerminator())
        continue;
      auto *I = dyn_cast_or_null<Instruction>(VPI->getUnderlyingValue());
      if (!I)
        continue;
      SmallVector<VPValue *> Ops(VPI->operands());
      VPSingleDefRecipe *Scalar;
      // Casts are rematerialized as VPInstructions, every other leftover
      // becomes a single-scalar replicate recipe.
      if (I->isCast()) {
        auto *Cast = new VPInstruction(
            I->getOpcode(), Ops,
            VPIRFlags::getDefaultFlags(I->getOpcode(), I->getType()),
            VPIRMetadata(*I), VPI->getDebugLoc(), "", I->getType());
        Cast->setUnderlyingValue(I);
        Scalar = Cast;
      } else {
        Scalar = new VPReplicateRecipe(I, Ops, true, nullptr, *VPI,
                                       VPIRMetadata(*I), VPI->getDebugLoc());
      }
      Scalar->insertBefore(VPI);
      if (VPI->getNumDefinedValues() == 1)
        VPI->replaceAllUsesWith(Scalar);
      VPI->eraseFromParent();
    }
  }
}

bool VPlanTransforms::basicSLP(VPlan &Plan, ScalarEvolution &SE,
                               AliasAnalysis *AA,
                               const TargetTransformInfo &TTI,
                               const DataLayout &DL, const LoopAccessInfo *LAI,
                               PredicatedScalarEvolution &PSE,
                               const VectorizeOptions &Opts) {
  if (!AA)
    return false;

  VPRegionBlock *Region = Plan.getVectorLoopRegion();
  if (!Region)
    return false;

  if (Plan.hasPrebuiltUF() && Plan.getPrebuiltUF() > 1) {
    if (!LAI || !LAI->canVectorizeMemory())
      return false;

    const MemoryDepChecker &DC = LAI->getDepChecker();
    if (!DC.isSafeForAnyVectorWidth()) {
      uint64_t WidestPossibleBits = 8;
      for (VPBasicBlock *VPBB : regionBlocks(Region)) {
        for (VPRecipeBase &R : make_early_inc_range(*VPBB)) {
          if (Instruction *I = laneInstrOf(&R))
            if (isa<LoadInst, StoreInst>(I))
              WidestPossibleBits = std::max<uint64_t>(
                  WidestPossibleBits,
                  DL.getTypeSizeInBits(getLoadStoreType(I)).getKnownMinValue());
        }
      }

      if (Plan.getPrebuiltUF() * WidestPossibleBits >
          DC.getMaxSafeVectorWidthInBits()) {
        LLVM_DEBUG(dbgs() << "VPlanBasicSLP: the unroll by "
                          << Plan.getPrebuiltUF()
                          << " exceeds the safe dependence distance\n");
        return false;
      }
    }
  }

  VPBasicSLP SLP(Plan, Region, SE, *AA, TTI, DL, LAI, PSE, Opts);
  if (!SLP.run())
    return false;

  Plan.setSLPPlan();
  if (SLP.reliedOnRuntimeChecks())
    Plan.setNeedsRuntimeChecks();
  return true;
}
