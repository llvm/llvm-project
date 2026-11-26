//===-- AMDGPULowerIntrinsics.cpp -------------------------------------------=//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Lower intrinsics that would otherwise require separate handling in both
// SelectionDAG and GlobalISel.
//
//===----------------------------------------------------------------------===//

#include "AMDGPU.h"
#include "AMDGPUTargetMachine.h"
#include "GCNSubtarget.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/Analysis/VectorUtils.h"
#include "llvm/IR/DiagnosticInfo.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/IntrinsicsAMDGPU.h"
#include "llvm/InitializePasses.h"
#include "llvm/TargetParser/AMDGPUTargetParser.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"

#define DEBUG_TYPE "amdgpu-lower-intrinsics"

using namespace llvm;

namespace {

class AMDGPULowerIntrinsicsImpl {
public:
  Module &M;
  const AMDGPUTargetMachine &TM;

  AMDGPULowerIntrinsicsImpl(Module &M, const AMDGPUTargetMachine &TM)
      : M(M), TM(TM) {}

  bool run();

private:
  bool visitBarrier(IntrinsicInst &I);
  bool visitPtrSBufferLoad(IntrinsicInst &I);
  bool visitMonitorSleep(IntrinsicInst &I);
  bool visitCvtScale(IntrinsicInst &I);
  bool visitUnscaledWMMA(IntrinsicInst &I);
  bool visitF4WMMA(IntrinsicInst &I);
  bool visitMcastLoad(IntrinsicInst &I);
};

class AMDGPULowerIntrinsicsLegacy : public ModulePass {
public:
  static char ID;

  AMDGPULowerIntrinsicsLegacy() : ModulePass(ID) {}

  bool runOnModule(Module &M) override;

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.addRequired<TargetPassConfig>();
  }
};

template <class T> static void forEachCall(Function &Intrin, T Callback) {
  for (User *U : make_early_inc_range(Intrin.users())) {
    if (auto *CI = dyn_cast<IntrinsicInst>(U))
      Callback(CI);
  }
}

} // anonymous namespace

bool AMDGPULowerIntrinsicsImpl::run() {
  bool Changed = false;
  const bool HasMcastFullMaskBug =
      AMDGPU::getFeatureBitset(M.getTargetTriple().getSubArch())
          .test(AMDGPU::FEAT_MCAST_FULL_MASK_BUG);

  for (Function &F : M) {
    switch (F.getIntrinsicID()) {
    default:
      continue;
    case Intrinsic::amdgcn_s_barrier:
    case Intrinsic::amdgcn_s_barrier_signal:
    case Intrinsic::amdgcn_s_barrier_signal_isfirst:
    case Intrinsic::amdgcn_s_barrier_wait:
    case Intrinsic::amdgcn_s_cluster_barrier:
      forEachCall(F, [&](IntrinsicInst *II) { Changed |= visitBarrier(*II); });
      break;
    case Intrinsic::amdgcn_ptr_s_buffer_load:
      forEachCall(
          F, [&](IntrinsicInst *II) { Changed |= visitPtrSBufferLoad(*II); });
      break;
    case Intrinsic::amdgcn_s_monitor_sleep:
      forEachCall(
          F, [&](IntrinsicInst *II) { Changed |= visitMonitorSleep(*II); });
      break;
    case Intrinsic::amdgcn_cvt_scale_pk8_f16_fp8:
    case Intrinsic::amdgcn_cvt_scale_pk8_bf16_fp8:
    case Intrinsic::amdgcn_cvt_scale_pk8_f16_bf8:
    case Intrinsic::amdgcn_cvt_scale_pk8_bf16_bf8:
    case Intrinsic::amdgcn_cvt_scale_pk8_f16_fp4:
    case Intrinsic::amdgcn_cvt_scale_pk8_bf16_fp4:
    case Intrinsic::amdgcn_cvt_scale_pk8_f32_fp8:
    case Intrinsic::amdgcn_cvt_scale_pk8_f32_bf8:
    case Intrinsic::amdgcn_cvt_scale_pk8_f32_fp4:
    case Intrinsic::amdgcn_cvt_scale_pk16_f16_bf6:
    case Intrinsic::amdgcn_cvt_scale_pk16_bf16_bf6:
    case Intrinsic::amdgcn_cvt_scale_pk16_f16_fp6:
    case Intrinsic::amdgcn_cvt_scale_pk16_bf16_fp6:
    case Intrinsic::amdgcn_cvt_scale_pk16_f32_fp6:
    case Intrinsic::amdgcn_cvt_scale_pk16_f32_bf6:
      forEachCall(F, [&](IntrinsicInst *II) { Changed |= visitCvtScale(*II); });
      break;
    case Intrinsic::amdgcn_wmma_f32_16x16x128_f8f6f4:
    case Intrinsic::amdgcn_wmma_f32_16x16x128_fp8_fp8:
    case Intrinsic::amdgcn_wmma_f32_16x16x128_fp8_bf8:
    case Intrinsic::amdgcn_wmma_f32_16x16x128_bf8_fp8:
    case Intrinsic::amdgcn_wmma_f32_16x16x128_bf8_bf8:
      forEachCall(
          F, [&](IntrinsicInst *II) { Changed |= visitUnscaledWMMA(*II); });
      break;
    case Intrinsic::amdgcn_wmma_f32_32x16x128_f4:
    case Intrinsic::amdgcn_wmma_scale_f32_32x16x128_f4:
    case Intrinsic::amdgcn_wmma_scale16_f32_32x16x128_f4:
      forEachCall(F, [&](IntrinsicInst *II) { Changed |= visitF4WMMA(*II); });
      break;
    case Intrinsic::amdgcn_cluster_load_b32:
    case Intrinsic::amdgcn_cluster_load_b64:
    case Intrinsic::amdgcn_cluster_load_b128:
    case Intrinsic::amdgcn_cluster_load_async_to_lds_b8:
    case Intrinsic::amdgcn_cluster_load_async_to_lds_b32:
    case Intrinsic::amdgcn_cluster_load_async_to_lds_b64:
    case Intrinsic::amdgcn_cluster_load_async_to_lds_b128:
    case Intrinsic::amdgcn_tensor_load_to_lds:
      if (!HasMcastFullMaskBug)
        break;
      forEachCall(F,
                  [&](IntrinsicInst *II) { Changed |= visitMcastLoad(*II); });
      break;
    }
  }

  return Changed;
}

// Optimize barriers and lower s_(cluster_)barrier to a sequence of split
// barrier intrinsics.
bool AMDGPULowerIntrinsicsImpl::visitBarrier(IntrinsicInst &I) {
  assert(I.getIntrinsicID() == Intrinsic::amdgcn_s_barrier ||
         I.getIntrinsicID() == Intrinsic::amdgcn_s_barrier_signal ||
         I.getIntrinsicID() == Intrinsic::amdgcn_s_barrier_signal_isfirst ||
         I.getIntrinsicID() == Intrinsic::amdgcn_s_barrier_wait ||
         I.getIntrinsicID() == Intrinsic::amdgcn_s_cluster_barrier);

  const GCNSubtarget &ST = TM.getSubtarget<GCNSubtarget>(*I.getFunction());
  bool IsSingleWaveWG = false;

  if (TM.getOptLevel() > CodeGenOptLevel::None)
    IsSingleWaveWG = ST.isSingleWavefrontWorkgroup(*I.getFunction());

  IRBuilder<> B(&I);

  // Lower the s_cluster_barrier intrinsic first. There is no corresponding
  // hardware instruction in any subtarget.
  if (I.getIntrinsicID() == Intrinsic::amdgcn_s_cluster_barrier) {
    // The default cluster barrier expects one signal per workgroup. So we need
    // a workgroup barrier first.
    if (IsSingleWaveWG) {
      B.CreateIntrinsicWithoutFolding(B.getVoidTy(),
                                      Intrinsic::amdgcn_wave_barrier, {})
          ->copyMetadata(I);
    } else {
      Value *BarrierID_32 = B.getInt32(AMDGPU::Barrier::WORKGROUP);
      Value *BarrierID_16 = B.getInt16(AMDGPU::Barrier::WORKGROUP);
      CallInst *IsFirst = B.CreateIntrinsicWithoutFolding(
          B.getInt1Ty(), Intrinsic::amdgcn_s_barrier_signal_isfirst,
          {BarrierID_32});
      IsFirst->copyMetadata(I);
      B.CreateIntrinsicWithoutFolding(
           B.getVoidTy(), Intrinsic::amdgcn_s_barrier_wait, {BarrierID_16})
          ->copyMetadata(I);

      Instruction *ThenTerm =
          SplitBlockAndInsertIfThen(IsFirst, I.getIterator(), false);
      B.SetInsertPoint(ThenTerm);
    }

    // Now we can signal the cluster barrier from a single wave and wait for the
    // barrier in all waves.
    Value *BarrierID_32 = B.getInt32(AMDGPU::Barrier::CLUSTER);
    Value *BarrierID_16 = B.getInt16(AMDGPU::Barrier::CLUSTER);
    B.CreateIntrinsicWithoutFolding(
         B.getVoidTy(), Intrinsic::amdgcn_s_barrier_signal, {BarrierID_32})
        ->copyMetadata(I);

    B.SetInsertPoint(&I);
    B.CreateIntrinsicWithoutFolding(
         B.getVoidTy(), Intrinsic::amdgcn_s_barrier_wait, {BarrierID_16})
        ->copyMetadata(I);

    I.eraseFromParent();
    return true;
  }

  bool IsWorkgroupScope = false;

  if (I.getIntrinsicID() == Intrinsic::amdgcn_s_barrier_wait ||
      I.getIntrinsicID() == Intrinsic::amdgcn_s_barrier_signal ||
      I.getIntrinsicID() == Intrinsic::amdgcn_s_barrier_signal_isfirst) {
    int BarrierID = cast<ConstantInt>(I.getArgOperand(0))->getSExtValue();
    if (BarrierID == AMDGPU::Barrier::TRAP ||
        BarrierID == AMDGPU::Barrier::WORKGROUP ||
        (BarrierID >= AMDGPU::Barrier::NAMED_BARRIER_FIRST &&
         BarrierID <= AMDGPU::Barrier::NAMED_BARRIER_LAST))
      IsWorkgroupScope = true;
    else if (I.getIntrinsicID() == Intrinsic::amdgcn_s_barrier_signal_isfirst &&
             BarrierID == AMDGPU::Barrier::CLUSTER) {
      I.getContext().diagnose(
          DiagnosticInfoUnsupported(*I.getFunction(),
                                    "s_barrier_signal_isfirst does not support "
                                    "user_cluster_barrier_id (-3)",
                                    I.getDebugLoc()));
    }
  } else {
    assert(I.getIntrinsicID() == Intrinsic::amdgcn_s_barrier);
    IsWorkgroupScope = true;
  }

  if (IsWorkgroupScope && IsSingleWaveWG) {
    // Down-grade waits, remove split signals.
    if (I.getIntrinsicID() == Intrinsic::amdgcn_s_barrier ||
        I.getIntrinsicID() == Intrinsic::amdgcn_s_barrier_wait) {
      B.CreateIntrinsicWithoutFolding(B.getVoidTy(),
                                      Intrinsic::amdgcn_wave_barrier, {})
          ->copyMetadata(I);
    } else if (I.getIntrinsicID() ==
               Intrinsic::amdgcn_s_barrier_signal_isfirst) {
      // If we're the only wave of the workgroup, we're always first.
      I.replaceAllUsesWith(B.getInt1(true));
    }
    I.eraseFromParent();
    return true;
  }

  if (I.getIntrinsicID() == Intrinsic::amdgcn_s_barrier &&
      ST.hasSplitBarriers()) {
    // Lower to split barriers.
    Value *BarrierID_32 = B.getInt32(AMDGPU::Barrier::WORKGROUP);
    Value *BarrierID_16 = B.getInt16(AMDGPU::Barrier::WORKGROUP);
    B.CreateIntrinsicWithoutFolding(
         B.getVoidTy(), Intrinsic::amdgcn_s_barrier_signal, {BarrierID_32})
        ->copyMetadata(I);
    B.CreateIntrinsicWithoutFolding(
         B.getVoidTy(), Intrinsic::amdgcn_s_barrier_wait, {BarrierID_16})
        ->copyMetadata(I);
    I.eraseFromParent();
    return true;
  }

  return false;
}

bool AMDGPULowerIntrinsicsImpl::visitPtrSBufferLoad(IntrinsicInst &I) {
  assert(I.getIntrinsicID() == Intrinsic::amdgcn_ptr_s_buffer_load);

  if (I.hasMetadata(LLVMContext::MD_invariant_load))
    return false;

  I.setMetadata(LLVMContext::MD_invariant_load,
                MDNode::get(I.getContext(), {}));
  return true;
}

bool AMDGPULowerIntrinsicsImpl::visitMonitorSleep(IntrinsicInst &I) {
  assert(I.getIntrinsicID() == Intrinsic::amdgcn_s_monitor_sleep);

  const GCNSubtarget &ST = TM.getSubtarget<GCNSubtarget>(*I.getFunction());
  if (!ST.hasNoSleepForever())
    return false;

  int Sleep = cast<ConstantInt>(I.getArgOperand(0))->getSExtValue();
  if (!(Sleep & 0x8000))
    return false;

  IRBuilder<> B(&I);
  Value *NewSleep = B.getInt16(127); // Maximum
  I.setArgOperand(0, NewSleep);

  return true;
}

bool AMDGPULowerIntrinsicsImpl::visitCvtScale(IntrinsicInst &I) {
  int MaxSel = 0;
  switch (I.getIntrinsicID()) {
  default:
    llvm_unreachable("expected cvt_scale_* intrinsic");
  case Intrinsic::amdgcn_cvt_scale_pk8_f16_fp8:
  case Intrinsic::amdgcn_cvt_scale_pk8_bf16_fp8:
  case Intrinsic::amdgcn_cvt_scale_pk8_f16_bf8:
  case Intrinsic::amdgcn_cvt_scale_pk8_bf16_bf8:
  case Intrinsic::amdgcn_cvt_scale_pk8_f32_fp8:
  case Intrinsic::amdgcn_cvt_scale_pk8_f32_bf8:
    MaxSel = 8;
    break;
  case Intrinsic::amdgcn_cvt_scale_pk8_f16_fp4:
  case Intrinsic::amdgcn_cvt_scale_pk8_bf16_fp4:
  case Intrinsic::amdgcn_cvt_scale_pk8_f32_fp4:
  case Intrinsic::amdgcn_cvt_scale_pk16_f16_bf6:
  case Intrinsic::amdgcn_cvt_scale_pk16_bf16_bf6:
  case Intrinsic::amdgcn_cvt_scale_pk16_f16_fp6:
  case Intrinsic::amdgcn_cvt_scale_pk16_bf16_fp6:
  case Intrinsic::amdgcn_cvt_scale_pk16_f32_fp6:
  case Intrinsic::amdgcn_cvt_scale_pk16_f32_bf6:
    MaxSel = 4;
    break;
  }

  const GCNSubtarget &ST = TM.getSubtarget<GCNSubtarget>(*I.getFunction());
  if (ST.hasBlock16ConversionScaleInsts())
    MaxSel *= 2;

  int ScaleSel = cast<ConstantInt>(I.getArgOperand(2))->getSExtValue();
  if (ScaleSel < MaxSel)
    return false;

  I.getContext().diagnose(DiagnosticInfoUnsupported(
      *I.getFunction(),
      I.getCalledFunction()->getName() +
          Twine(" scale_sel maximum supported value is ") + Twine(MaxSel - 1),
      I.getDebugLoc()));

  return false;
}

static std::pair<AMDGPU::WMMA::MatrixFMT, AMDGPU::WMMA::MatrixFMT>
getWMMAMatrixFormats(Intrinsic::ID ID) {
  using namespace AMDGPU::WMMA;
  switch (ID) {
  default:
    llvm_unreachable("expected wmma_f32_16x16x128_{fp8,bf8}_* intrinsic");
  case Intrinsic::amdgcn_wmma_f32_16x16x128_fp8_fp8:
    return {MATRIX_FMT_FP8, MATRIX_FMT_FP8};
  case Intrinsic::amdgcn_wmma_f32_16x16x128_fp8_bf8:
    return {MATRIX_FMT_FP8, MATRIX_FMT_BF8};
  case Intrinsic::amdgcn_wmma_f32_16x16x128_bf8_fp8:
    return {MATRIX_FMT_BF8, MATRIX_FMT_FP8};
  case Intrinsic::amdgcn_wmma_f32_16x16x128_bf8_bf8:
    return {MATRIX_FMT_BF8, MATRIX_FMT_BF8};
  }
}

bool AMDGPULowerIntrinsicsImpl::visitUnscaledWMMA(IntrinsicInst &I) {
  const GCNSubtarget &ST = TM.getSubtarget<GCNSubtarget>(*I.getFunction());
  if (!ST.hasGFX1250_STRICT())
    return false;

  IRBuilder<> B(&I);

  SmallVector<Value *, 14> Args;
  Value *AReuse = B.getInt1(0), *BReuse = B.getInt1(0);
  if (I.getIntrinsicID() == Intrinsic::amdgcn_wmma_f32_16x16x128_f8f6f4) {
    Args.append(I.arg_begin(), I.arg_end());
  } else {
    auto [AFmt, BFmt] = getWMMAMatrixFormats(I.getIntrinsicID());
    Args = {B.getInt32(AFmt),   I.getArgOperand(0), B.getInt32(BFmt),
            I.getArgOperand(1), I.getArgOperand(2), I.getArgOperand(3)};
    AReuse = I.getArgOperand(4);
    BReuse = I.getArgOperand(5);
  }

  // Convert unscaled WMMA into a scaled version with scale factors 0.
  Args.push_back(B.getInt32(0)); // matrix_a_scale
  Args.push_back(
      B.getInt32(AMDGPU::WMMA::MATRIX_SCALE_FMT_E8)); // matrix_a_scale_fmt
  Args.push_back(B.getInt32(0)); // matrix a scale exponential
  Args.push_back(B.getInt32(0)); // matrix_b_scale
  Args.push_back(
      B.getInt32(AMDGPU::WMMA::MATRIX_SCALE_FMT_E8)); // matrix_b_scale_fmt
  Args.push_back(B.getInt32(0)); // matrix b scale exponential
  Args.push_back(AReuse);        // matrix_a_reuse
  Args.push_back(BReuse);        // matrix_b_reuse

  CallInst *NewI = B.CreateIntrinsicWithoutFolding(
      I.getType(), Intrinsic::amdgcn_wmma_scale_f32_16x16x128_f8f6f4, Args);
  I.replaceAllUsesWith(NewI);
  NewI->copyMetadata(I);
  NewI->takeName(&I);
  I.eraseFromParent();

  return true;
}

bool AMDGPULowerIntrinsicsImpl::visitF4WMMA(IntrinsicInst &I) {
  const GCNSubtarget &ST = TM.getSubtarget<GCNSubtarget>(*I.getFunction());
  if (!ST.hasGFX1250_STRICT())
    return false;

  Intrinsic::ID ID = I.getIntrinsicID();
  Intrinsic::ID NewID =
      ID == Intrinsic::amdgcn_wmma_scale16_f32_32x16x128_f4
          ? Intrinsic::amdgcn_wmma_scale16_f32_16x16x128_f8f6f4
          : Intrinsic::amdgcn_wmma_scale_f32_16x16x128_f8f6f4;

  IRBuilder<> B(&I);
  Value *A = I.getArgOperand(0);
  Value *BMat = I.getArgOperand(1);
  Value *CMod = I.getArgOperand(2);
  Value *C = I.getArgOperand(3);

  Value *AScaleFmt, *AScale, *BScaleFmt, *BScale;
  if (ID == Intrinsic::amdgcn_wmma_f32_32x16x128_f4) {
    AScaleFmt = BScaleFmt = B.getInt32(AMDGPU::WMMA::MATRIX_SCALE_FMT_E8);
    AScale = BScale = B.getInt32(0);
  } else {
    AScaleFmt = I.getArgOperand(5);
    AScale = I.getArgOperand(6);
    BScaleFmt = I.getArgOperand(8);
    BScale = I.getArgOperand(9);
  }

  auto *ATy = cast<FixedVectorType>(A->getType());
  auto *CTy = cast<FixedVectorType>(C->getType());
  unsigned AHalf = ATy->getNumElements() / 2;
  unsigned CHalf = CTy->getNumElements() / 2;
  Type *HalfTy = FixedVectorType::get(CTy->getElementType(), CHalf);
  Value *FP4 = B.getInt32(AMDGPU::WMMA::MATRIX_FMT_FP4);

  Value *Res[2];
  for (unsigned Half = 0; Half < 2; ++Half) {
    Value *AH =
        B.CreateShuffleVector(A, createSequentialMask(Half * AHalf, AHalf, 0));
    Value *CH =
        B.CreateShuffleVector(C, createSequentialMask(Half * CHalf, CHalf, 0));
    Value *Args[] = {FP4,
                     AH,
                     FP4,
                     BMat,
                     CMod,
                     CH,
                     B.getInt32(AMDGPU::WMMA::MATRIX_SCALE_ROW0 + Half),
                     AScaleFmt,
                     AScale,
                     B.getInt32(AMDGPU::WMMA::MATRIX_SCALE_ROW0),
                     BScaleFmt,
                     BScale,
                     B.getFalse(),
                     B.getFalse()};
    CallInst *NewI = B.CreateIntrinsicWithoutFolding(HalfTy, NewID, Args);
    NewI->copyMetadata(I);
    Res[Half] = NewI;
  }

  Value *D = B.CreateShuffleVector(Res[0], Res[1],
                                   createSequentialMask(0, 2 * CHalf, 0));
  D->takeName(&I);
  I.replaceAllUsesWith(D);
  I.eraseFromParent();

  return true;
}

// A multicast load whose workgroup mask names all 16 workgroups of a cluster
// may never return to some of them. Clamp the mask to 0x7fff: workgroups 0-14
// still multicast to each other, and workgroup 15 does an ordinary load (mask
// 0). It is still a single load per wave, and every workgroup still receives
// the data. Only a 16-workgroup cluster has a workgroup 15, so in a smaller
// cluster the clamped mask names the same workgroups.
bool AMDGPULowerIntrinsicsImpl::visitMcastLoad(IntrinsicInst &I) {
  // A cluster size fixed at compile time cannot change at run time.
  AMDGPU::ClusterDimsAttr ClusterDims =
      AMDGPU::ClusterDimsAttr::get(*I.getFunction());
  if (ClusterDims.isNoCluster())
    return false;
  if (ClusterDims.isFixedDims()) {
    const std::array<unsigned, 3> &Dims = ClusterDims.getDims();
    if (Dims[0] * Dims[1] * Dims[2] < 16)
      return false;
  }

  // A tensor load has the mask in bits [15:0] of dword 0 of D# group 1. A
  // cluster load has it in bits [15:0] of its last operand, which goes to M0.
  constexpr uint32_t FullMask = 0xffff;
  bool IsTensor = I.getIntrinsicID() == Intrinsic::amdgcn_tensor_load_to_lds;
  unsigned MaskIdx = IsTensor ? 1 : I.arg_size() - 1;
  Value *MaskOp = I.getArgOperand(MaskIdx);
  SimplifyQuery Q(M.getDataLayout(), &I);
  KnownBits Known;
  if (IsTensor) {
    unsigned NumElts =
        cast<FixedVectorType>(MaskOp->getType())->getNumElements();
    Known = computeKnownBits(MaskOp, APInt::getOneBitSet(NumElts, 0), Q);
  } else {
    Known = computeKnownBits(MaskOp, Q);
  }
  KnownBits KnownMask = Known.trunc(16);
  if (!KnownMask.getMaxValue().isAllOnes())
    return false;
  bool IsKnownFull = KnownMask.isAllOnes();

  IRBuilder<> B(&I);
  Value *Mask = MaskOp;
  if (IsTensor) {
    Mask = findScalarElement(MaskOp, 0);
    if (!Mask)
      Mask = B.CreateExtractElement(MaskOp, uint64_t(0));
  }

  // Compute the clamp mask in the entry block so it is not recomputed in loops.
  IRBuilder<> EntryB(M);
  EntryB.SetInsertPointPastAllocas(I.getFunction());
  Value *FlatID =
      EntryB.CreateIntrinsic(Intrinsic::amdgcn_cluster_workgroup_flat_id, {});
  Value *IsLast = EntryB.CreateICmpEQ(FlatID, EntryB.getInt32(15));
  Value *ClampMask = EntryB.CreateSelect(IsLast, EntryB.getInt32(0xffff0000),
                                         EntryB.getInt32(0xffff7fff));
  Value *NewMask = B.CreateAnd(ClampMask, Mask);
  if (!IsKnownFull) {
    Value *IsFull =
        B.CreateICmpEQ(B.CreateAnd(Mask, FullMask), B.getInt32(FullMask));
    NewMask = B.CreateSelect(IsFull, NewMask, Mask);
  }

  if (IsTensor)
    NewMask = B.CreateInsertElement(MaskOp, NewMask, uint64_t(0));
  I.setArgOperand(MaskIdx, NewMask);
  return true;
}

PreservedAnalyses AMDGPULowerIntrinsicsPass::run(Module &M,
                                                 ModuleAnalysisManager &MAM) {
  AMDGPULowerIntrinsicsImpl Impl(M, TM);
  if (!Impl.run())
    return PreservedAnalyses::all();
  return PreservedAnalyses::none();
}

bool AMDGPULowerIntrinsicsLegacy::runOnModule(Module &M) {
  auto &TPC = getAnalysis<TargetPassConfig>();
  const AMDGPUTargetMachine &TM = TPC.getTM<AMDGPUTargetMachine>();

  AMDGPULowerIntrinsicsImpl Impl(M, TM);
  return Impl.run();
}

#define PASS_DESC "AMDGPU lower intrinsics"
INITIALIZE_PASS_BEGIN(AMDGPULowerIntrinsicsLegacy, DEBUG_TYPE, PASS_DESC, false,
                      false)
INITIALIZE_PASS_DEPENDENCY(TargetPassConfig)
INITIALIZE_PASS_END(AMDGPULowerIntrinsicsLegacy, DEBUG_TYPE, PASS_DESC, false,
                    false)

char AMDGPULowerIntrinsicsLegacy::ID = 0;

ModulePass *llvm::createAMDGPULowerIntrinsicsLegacyPass() {
  return new AMDGPULowerIntrinsicsLegacy;
}
