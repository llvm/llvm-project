//===- NVVMIntrRange.cpp - Set range attributes for NVVM intrinsics -------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This pass adds appropriate range attributes for calls to NVVM
// intrinsics that return a limited range of values.
//
//===----------------------------------------------------------------------===//

#include "NVPTX.h"
#include "NVVMProperties.h"
#include "llvm/IR/Attributes.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/IntrinsicsNVPTX.h"
#include "llvm/IR/PassManager.h"
#include <cstdint>
#include <optional>

using namespace llvm;

#define DEBUG_TYPE "nvvm-intr-range"

namespace {
class NVVMIntrRange : public FunctionPass {
public:
  static char ID;
  NVVMIntrRange() : FunctionPass(ID) {}

  bool runOnFunction(Function &) override;
};
} // namespace

FunctionPass *llvm::createNVVMIntrRangePass() { return new NVVMIntrRange(); }

char NVVMIntrRange::ID = 0;
INITIALIZE_PASS(NVVMIntrRange, "nvvm-intr-range",
                "Add !range metadata to NVVM intrinsics.", false, false)

// Adds the passed-in [Low,High) range information as metadata to the
// passed-in call instruction.
static bool addRangeAttr(uint64_t Low, uint64_t High, IntrinsicInst *II) {
  if (II->getMetadata(LLVMContext::MD_range))
    return false;

  const uint64_t BitWidth = II->getType()->getIntegerBitWidth();
  ConstantRange Range(APInt(BitWidth, Low), APInt(BitWidth, High));

  if (auto CurrentRange = II->getRange())
    Range = Range.intersectWith(CurrentRange.value());

  II->addRangeRetAttr(Range);
  return true;
}

namespace {
struct Vector3 {
  unsigned X, Y, Z;
};

struct BlockBounds {
  Vector3 MinBlockDim, MaxBlockDim;
  bool HasLaunchBounds;

  explicit BlockBounds(const Function &F) {
    auto ReqNTID = getReqNTID(F);
    auto OverallMaxNTID = getOverallMaxNTID(F);
    HasLaunchBounds = !ReqNTID.empty() || OverallMaxNTID;

    // reqntid specifies exact dimensions. maxntid only limits the total
    // number of threads, so use the product to bound each dimension.
    if (!ReqNTID.empty()) {
      ReqNTID.resize(3, 1);
      MinBlockDim = MaxBlockDim = {ReqNTID[0], ReqNTID[1], ReqNTID[2]};
      return;
    }

    uint64_t MaxNTID = OverallMaxNTID.value_or(1024);
    unsigned MaxXY = static_cast<unsigned>(std::min<uint64_t>(1024, MaxNTID));
    unsigned MaxZ = static_cast<unsigned>(std::min<uint64_t>(64, MaxNTID));
    MinBlockDim = {1, 1, 1};
    MaxBlockDim = {MaxXY, MaxXY, MaxZ};
  }

  struct Bounds {
    unsigned Low, High;
  };

  std::optional<Bounds> getRange(Intrinsic::ID ID) const {
    switch (ID) {
    // Index within block
    case Intrinsic::nvvm_read_ptx_sreg_tid_x:
      return Bounds{0, MaxBlockDim.X};
    case Intrinsic::nvvm_read_ptx_sreg_tid_y:
      return Bounds{0, MaxBlockDim.Y};
    case Intrinsic::nvvm_read_ptx_sreg_tid_z:
      return Bounds{0, MaxBlockDim.Z};

    // A required block size gives a singleton range.
    case Intrinsic::nvvm_read_ptx_sreg_ntid_x:
      return Bounds{MinBlockDim.X, MaxBlockDim.X + 1};
    case Intrinsic::nvvm_read_ptx_sreg_ntid_y:
      return Bounds{MinBlockDim.Y, MaxBlockDim.Y + 1};
    case Intrinsic::nvvm_read_ptx_sreg_ntid_z:
      return Bounds{MinBlockDim.Z, MaxBlockDim.Z + 1};

    default:
      return std::nullopt;
    }
  }
};
} // namespace

bool llvm::refineNVVMBlockRange(IntrinsicInst &II) {
  const Function &F = *II.getFunction();
  if (!isKernelFunction(F) || II.getMetadata(LLVMContext::MD_range))
    return false;

  BlockBounds Block(F);
  if (!Block.HasLaunchBounds)
    return false;

  auto Bounds = Block.getRange(II.getIntrinsicID());
  if (!Bounds)
    return false;

  unsigned BitWidth = II.getType()->getIntegerBitWidth();
  ConstantRange Range(APInt(BitWidth, Bounds->Low),
                      APInt(BitWidth, Bounds->High));
  if (auto Current = II.getRange()) {
    Range = Range.intersectWith(*Current);
    if (Range == *Current)
      return false;
  }

  // getRange() includes the declaration. Intersecting it with a wrapped
  // call-site range may have lost a gap. Never widen the call-site range.
  Attribute Attr = II.getAttributes().getRetAttr(Attribute::Range);
  if (Attr.isValid() &&
      (Attr.getRange() == Range || !Attr.getRange().contains(Range)))
    return false;

  II.addRangeRetAttr(Range);
  return true;
}

static bool runNVVMIntrRange(Function &F) {
  // All these annotations are only valid for kernel functions.
  if (!isKernelFunction(F))
    return false;

  BlockBounds Block(F);
  auto ClusterDim = getClusterDim(F);
  const std::optional<unsigned> MaxClusterRank = getMaxClusterRank(F);
  const bool HasClusterInfo = !ClusterDim.empty() || MaxClusterRank;

  if (!Block.HasLaunchBounds && !HasClusterInfo)
    return false;

  // When cluster_dim is specified, cluster dimensions are exact compile-time
  // constants. Otherwise, use maxclusterrank (capped at hardware limits) as
  // upper bounds.
  Vector3 MinClusterDim, MaxClusterDim;
  uint64_t MinClusterSize, MaxClusterSize;
  if (!ClusterDim.empty()) {
    ClusterDim.resize(3, 1);
    MinClusterDim =
        MaxClusterDim = {ClusterDim[0], ClusterDim[1], ClusterDim[2]};
    MinClusterSize = MaxClusterSize =
        ClusterDim[0] * ClusterDim[1] * ClusterDim[2];
  } else {
    const unsigned MaxNctaPerCluster =
        MaxClusterRank.value_or(std::numeric_limits<unsigned>::max());
    MinClusterDim = {1, 1, 1};
    MaxClusterDim = {std::min(0x7fffffffu, MaxNctaPerCluster),
                     std::min(0xffffu, MaxNctaPerCluster),
                     std::min(0xffffu, MaxNctaPerCluster)};
    MinClusterSize = 1;
    MaxClusterSize = MaxNctaPerCluster;
  }

  const auto ProcessIntrinsic = [&](IntrinsicInst *II) -> bool {
    if (auto Bounds = Block.getRange(II->getIntrinsicID()))
      return addRangeAttr(Bounds->Low, Bounds->High, II);

    switch (II->getIntrinsicID()) {
    // Cluster size: use single-value ranges when cluster_dim is specified;
    // InstCombine will fold cluster_nctaid.* / cluster_nctarank to constants
    // later.
    case Intrinsic::nvvm_read_ptx_sreg_cluster_ctaid_x:
      return addRangeAttr(0, MaxClusterDim.X, II);
    case Intrinsic::nvvm_read_ptx_sreg_cluster_ctaid_y:
      return addRangeAttr(0, MaxClusterDim.Y, II);
    case Intrinsic::nvvm_read_ptx_sreg_cluster_ctaid_z:
      return addRangeAttr(0, MaxClusterDim.Z, II);
    case Intrinsic::nvvm_read_ptx_sreg_cluster_nctaid_x:
      return addRangeAttr(MinClusterDim.X, MaxClusterDim.X + 1, II);
    case Intrinsic::nvvm_read_ptx_sreg_cluster_nctaid_y:
      return addRangeAttr(MinClusterDim.Y, MaxClusterDim.Y + 1, II);
    case Intrinsic::nvvm_read_ptx_sreg_cluster_nctaid_z:
      return addRangeAttr(MinClusterDim.Z, MaxClusterDim.Z + 1, II);

    case Intrinsic::nvvm_read_ptx_sreg_cluster_ctarank:
      return HasClusterInfo && addRangeAttr(0, MaxClusterSize, II);
    case Intrinsic::nvvm_read_ptx_sreg_cluster_nctarank:
      return HasClusterInfo &&
             addRangeAttr(MinClusterSize, MaxClusterSize + 1, II);
    default:
      return false;
    }
  };

  // Go through the calls in this function.
  bool Changed = false;
  for (Instruction &I : instructions(F))
    if (IntrinsicInst *II = dyn_cast<IntrinsicInst>(&I))
      Changed |= ProcessIntrinsic(II);

  return Changed;
}

bool NVVMIntrRange::runOnFunction(Function &F) { return runNVVMIntrRange(F); }

PreservedAnalyses NVVMIntrRangePass::run(Function &F,
                                         FunctionAnalysisManager &AM) {
  if (!runNVVMIntrRange(F))
    return PreservedAnalyses::all();
  return PreservedAnalyses::none().preserveSet<CFGAnalyses>();
}
