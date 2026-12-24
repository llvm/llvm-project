//===-- NVPTXTargetTransformInfo.cpp - NVPTX specific TTI -----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "NVPTXTargetTransformInfo.h"
#include "NVVMProperties.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/TargetTransformInfo.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/CodeGen/BasicTTIImpl.h"
#include "llvm/CodeGen/TargetLowering.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/IntrinsicsNVPTX.h"
#include "llvm/IR/NVVMIntrinsicUtils.h"
#include "llvm/IR/Value.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/NVPTXAddrSpace.h"
#include "llvm/Transforms/InstCombine/InstCombiner.h"
#include <optional>
#include <utility>
using namespace llvm;

#define DEBUG_TYPE "NVPTXtti"

// Whether the given intrinsic reads threadIdx.x/y/z.
static bool readsThreadIndex(const IntrinsicInst *II) {
  switch (II->getIntrinsicID()) {
    default: return false;
    case Intrinsic::nvvm_read_ptx_sreg_tid_x:
    case Intrinsic::nvvm_read_ptx_sreg_tid_y:
    case Intrinsic::nvvm_read_ptx_sreg_tid_z:
      return true;
  }
}

static bool readsLaneId(const IntrinsicInst *II) {
  return II->getIntrinsicID() == Intrinsic::nvvm_read_ptx_sreg_laneid;
}

bool NVPTXTTIImpl::isSourceOfDivergence(const Value *V) const {
  // Without inter-procedural analysis, we conservatively assume that arguments
  // to __device__ functions are divergent.
  if (const Argument *Arg = dyn_cast<Argument>(V))
    return !isKernelFunction(*Arg->getParent());

  if (const Instruction *I = dyn_cast<Instruction>(V)) {
    // Without pointer analysis, we conservatively assume values loaded from
    // generic or local address space are divergent.
    if (const LoadInst *LI = dyn_cast<LoadInst>(I)) {
      unsigned AS = LI->getPointerAddressSpace();
      return AS == ADDRESS_SPACE_GENERIC || AS == ADDRESS_SPACE_LOCAL;
    }
    // Atomic instructions may cause divergence. Atomic instructions are
    // executed sequentially across all threads in a warp. Therefore, an earlier
    // executed thread may see different memory inputs than a later executed
    // thread. For example, suppose *a = 0 initially.
    //
    //   atom.global.add.s32 d, [a], 1
    //
    // returns 0 for the first thread that enters the critical region, and 1 for
    // the second thread.
    if (I->isAtomic())
      return true;
    if (const IntrinsicInst *II = dyn_cast<IntrinsicInst>(I)) {
      // Instructions that read threadIdx are obviously divergent.
      if (readsThreadIndex(II) || readsLaneId(II))
        return true;
    }
    // Conservatively consider the return value of function calls as divergent.
    // We could analyze callees with bodies more precisely using
    // inter-procedural analysis.
    if (isa<CallInst>(I))
      return true;
  }

  return false;
}

// Convert NVVM intrinsics to target-generic LLVM code where possible.
static Instruction *convertNvvmIntrinsicToLlvm(InstCombiner &IC,
                                               IntrinsicInst *II) {
  // Each NVVM intrinsic we can simplify can be replaced with one of:
  //
  //  * an LLVM intrinsic,
  //  * an LLVM cast operation,
  //  * an LLVM binary operation, or
  //  * ad-hoc LLVM IR for the particular operation.

  // Some transformations are only valid when the module's
  // flush-denormals-to-zero (ftz) setting is true/false, whereas other
  // transformations are valid regardless of the module's ftz setting.
  enum FtzRequirementTy {
    FTZ_Any,       // Any ftz setting is ok.
    FTZ_MustBeOn,  // Transformation is valid only if ftz is on.
    FTZ_MustBeOff, // Transformation is valid only if ftz is off.
  };
  // Classes of NVVM intrinsics that can't be replaced one-to-one with a
  // target-generic intrinsic, cast op, or binary op but that we can nonetheless
  // simplify.
  enum SpecialCase {
    SPC_Reciprocal,
    SCP_FunnelShiftClamp,
  };

  // SimplifyAction is a poor-man's variant (plus an additional flag) that
  // represents how to replace an NVVM intrinsic with target-generic LLVM IR.
  struct SimplifyAction {
    // Invariant: At most one of these Optionals has a value.
    std::optional<Intrinsic::ID> IID;
    std::optional<Instruction::CastOps> CastOp;
    std::optional<Instruction::BinaryOps> BinaryOp;
    std::optional<SpecialCase> Special;

    FtzRequirementTy FtzRequirement = FTZ_Any;
    // Denormal handling is guarded by different attributes depending on the
    // type (denormal-fp-math vs denormal-fp-math-f32), take note of halfs.
    bool IsHalfTy = false;

    SimplifyAction() = default;

    SimplifyAction(Intrinsic::ID IID, FtzRequirementTy FtzReq,
                   bool IsHalfTy = false)
        : IID(IID), FtzRequirement(FtzReq), IsHalfTy(IsHalfTy) {}

    // Cast operations don't have anything to do with FTZ, so we skip that
    // argument.
    SimplifyAction(Instruction::CastOps CastOp) : CastOp(CastOp) {}

    SimplifyAction(Instruction::BinaryOps BinaryOp, FtzRequirementTy FtzReq)
        : BinaryOp(BinaryOp), FtzRequirement(FtzReq) {}

    SimplifyAction(SpecialCase Special, FtzRequirementTy FtzReq)
        : Special(Special), FtzRequirement(FtzReq) {}
  };

  // Try to generate a SimplifyAction describing how to replace our
  // IntrinsicInstr with target-generic LLVM IR.
  const SimplifyAction Action = [II]() -> SimplifyAction {
    switch (II->getIntrinsicID()) {
    // NVVM intrinsics that map directly to LLVM intrinsics.
    case Intrinsic::nvvm_ceil_d:
      return {Intrinsic::ceil, FTZ_Any};
    case Intrinsic::nvvm_ceil_f:
      return {Intrinsic::ceil, FTZ_MustBeOff};
    case Intrinsic::nvvm_ceil_ftz_f:
      return {Intrinsic::ceil, FTZ_MustBeOn};
    case Intrinsic::nvvm_floor_d:
      return {Intrinsic::floor, FTZ_Any};
    case Intrinsic::nvvm_floor_f:
      return {Intrinsic::floor, FTZ_MustBeOff};
    case Intrinsic::nvvm_floor_ftz_f:
      return {Intrinsic::floor, FTZ_MustBeOn};
    case Intrinsic::nvvm_fma:
    case Intrinsic::nvvm_fma_ftz: {
      // llvm.fma rounds to nearest-even, so only the rn variants map to it.
      if (nvvm::GetRoundingModeFromImmArg(II->getArgOperand(3)) !=
          APFloat::rmNearestTiesToEven)
        return {};
      const bool IsFTZ = II->getIntrinsicID() == Intrinsic::nvvm_fma_ftz;
      Type *EltTy = II->getType()->getScalarType();
      if (EltTy->isDoubleTy())
        return {Intrinsic::fma, FTZ_Any};
      const bool IsHalfTy = EltTy->isHalfTy() || EltTy->isBFloatTy();
      return {Intrinsic::fma, IsFTZ ? FTZ_MustBeOn : FTZ_MustBeOff, IsHalfTy};
    }
    case Intrinsic::nvvm_fmax_d:
      return {Intrinsic::maximumnum, FTZ_Any};
    case Intrinsic::nvvm_fmax_f:
      return {Intrinsic::maximumnum, FTZ_MustBeOff};
    case Intrinsic::nvvm_fmax_ftz_f:
      return {Intrinsic::maximumnum, FTZ_MustBeOn};
    case Intrinsic::nvvm_fmax_nan_f:
      return {Intrinsic::maximum, FTZ_MustBeOff};
    case Intrinsic::nvvm_fmax_ftz_nan_f:
      return {Intrinsic::maximum, FTZ_MustBeOn};
    case Intrinsic::nvvm_fmax_f16:
      return {Intrinsic::maximumnum, FTZ_MustBeOff, true};
    case Intrinsic::nvvm_fmax_ftz_f16:
      return {Intrinsic::maximumnum, FTZ_MustBeOn, true};
    case Intrinsic::nvvm_fmax_f16x2:
      return {Intrinsic::maximumnum, FTZ_MustBeOff, true};
    case Intrinsic::nvvm_fmax_ftz_f16x2:
      return {Intrinsic::maximumnum, FTZ_MustBeOn, true};
    case Intrinsic::nvvm_fmax_nan_f16:
      return {Intrinsic::maximum, FTZ_MustBeOff, true};
    case Intrinsic::nvvm_fmax_ftz_nan_f16:
      return {Intrinsic::maximum, FTZ_MustBeOn, true};
    case Intrinsic::nvvm_fmax_nan_f16x2:
      return {Intrinsic::maximum, FTZ_MustBeOff, true};
    case Intrinsic::nvvm_fmax_ftz_nan_f16x2:
      return {Intrinsic::maximum, FTZ_MustBeOn, true};
    case Intrinsic::nvvm_fmin_d:
      return {Intrinsic::minimumnum, FTZ_Any};
    case Intrinsic::nvvm_fmin_f:
      return {Intrinsic::minimumnum, FTZ_MustBeOff};
    case Intrinsic::nvvm_fmin_ftz_f:
      return {Intrinsic::minimumnum, FTZ_MustBeOn};
    case Intrinsic::nvvm_fmin_nan_f:
      return {Intrinsic::minimum, FTZ_MustBeOff};
    case Intrinsic::nvvm_fmin_ftz_nan_f:
      return {Intrinsic::minimum, FTZ_MustBeOn};
    case Intrinsic::nvvm_fmin_f16:
      return {Intrinsic::minimumnum, FTZ_MustBeOff, true};
    case Intrinsic::nvvm_fmin_ftz_f16:
      return {Intrinsic::minimumnum, FTZ_MustBeOn, true};
    case Intrinsic::nvvm_fmin_f16x2:
      return {Intrinsic::minimumnum, FTZ_MustBeOff, true};
    case Intrinsic::nvvm_fmin_ftz_f16x2:
      return {Intrinsic::minimumnum, FTZ_MustBeOn, true};
    case Intrinsic::nvvm_fmin_nan_f16:
      return {Intrinsic::minimum, FTZ_MustBeOff, true};
    case Intrinsic::nvvm_fmin_ftz_nan_f16:
      return {Intrinsic::minimum, FTZ_MustBeOn, true};
    case Intrinsic::nvvm_fmin_nan_f16x2:
      return {Intrinsic::minimum, FTZ_MustBeOff, true};
    case Intrinsic::nvvm_fmin_ftz_nan_f16x2:
      return {Intrinsic::minimum, FTZ_MustBeOn, true};
    case Intrinsic::nvvm_sqrt_rn_d:
      return {Intrinsic::sqrt, FTZ_Any};
    case Intrinsic::nvvm_sqrt_f:
      // nvvm_sqrt_f is a special case.  For  most intrinsics, foo_ftz_f is the
      // ftz version, and foo_f is the non-ftz version.  But nvvm_sqrt_f adopts
      // the ftz-ness of the surrounding code.  sqrt_rn_f and sqrt_rn_ftz_f are
      // the versions with explicit ftz-ness.
      return {Intrinsic::sqrt, FTZ_Any};
    case Intrinsic::nvvm_trunc_d:
      return {Intrinsic::trunc, FTZ_Any};
    case Intrinsic::nvvm_trunc_f:
      return {Intrinsic::trunc, FTZ_MustBeOff};
    case Intrinsic::nvvm_trunc_ftz_f:
      return {Intrinsic::trunc, FTZ_MustBeOn};

    // NVVM intrinsics that map to LLVM cast operations.
    // Note - we cannot map intrinsics like nvvm_d2ll_rz to LLVM's
    // FPToSI, as NaN to int conversion with FPToSI is considered UB and is
    // eliminated. NVVM conversion intrinsics are translated to PTX cvt
    // instructions which define the outcome for NaN rather than leaving as UB.
    // Therefore, translate NVVM intrinsics to sitofp/uitofp, but not to
    // fptosi/fptoui.
    case Intrinsic::nvvm_i2d_rn:
    case Intrinsic::nvvm_i2f_rn:
    case Intrinsic::nvvm_ll2d_rn:
    case Intrinsic::nvvm_ll2f_rn:
      return {Instruction::SIToFP};
    case Intrinsic::nvvm_ui2d_rn:
    case Intrinsic::nvvm_ui2f_rn:
    case Intrinsic::nvvm_ull2d_rn:
    case Intrinsic::nvvm_ull2f_rn:
      return {Instruction::UIToFP};

    // NVVM intrinsics that map to LLVM binary ops.
    case Intrinsic::nvvm_div_rn_d:
      return {Instruction::FDiv, FTZ_Any};

    // The remainder of cases are NVVM intrinsics that map to LLVM idioms, but
    // need special handling.
    //
    // We seem to be missing intrinsics for rcp.approx.{ftz.}f32, which is just
    // as well.
    case Intrinsic::nvvm_rcp_rn_d:
      return {SPC_Reciprocal, FTZ_Any};

    case Intrinsic::nvvm_fshl_clamp:
    case Intrinsic::nvvm_fshr_clamp:
      return {SCP_FunnelShiftClamp, FTZ_Any};

      // We do not currently simplify intrinsics that give an approximate
      // answer. These include:
      //
      //   - nvvm_cos_approx_{f,ftz_f}
      //   - nvvm_ex2_approx(_ftz)
      //   - nvvm_lg2_approx_{d,f,ftz_f}
      //   - nvvm_sin_approx_{f,ftz_f}
      //   - nvvm_sqrt_approx_{f,ftz_f}
      //   - nvvm_rsqrt_approx_{d,f,ftz_f}
      //   - nvvm_div_approx_{ftz_d,ftz_f,f}
      //   - nvvm_rcp_approx_ftz_d
      //
      // Ideally we'd encode them as e.g. "fast call @llvm.cos", where "fast"
      // means that fastmath is enabled in the intrinsic.  Unfortunately only
      // binary operators (currently) have a fastmath bit in SelectionDAG, so
      // this information gets lost and we can't select on it.
      //
      // TODO: div and rcp are lowered to a binary op, so these we could in
      // theory lower them to "fast fdiv".

    default:
      return {};
    }
  }();

  // If Action.FtzRequirementTy is not satisfied by the module's ftz state, we
  // can bail out now.  (Notice that in the case that IID is not an NVVM
  // intrinsic, we don't have to look up any module metadata, as
  // FtzRequirementTy will be FTZ_Any.)
  if (Action.FtzRequirement != FTZ_Any) {
    // FIXME: Broken for f64
    DenormalMode Mode = II->getFunction()->getDenormalMode(
        Action.IsHalfTy ? APFloat::IEEEhalf() : APFloat::IEEEsingle());
    bool FtzEnabled = Mode.Input == DenormalMode::PreserveSign;

    if (FtzEnabled != (Action.FtzRequirement == FTZ_MustBeOn))
      return nullptr;
  }

  // Simplify to target-generic intrinsic.
  if (Action.IID) {
    SmallVector<Value *, 4> Args(II->args());
    // llvm.fma does not take the trailing rounding-mode operand.
    if (II->getIntrinsicID() == Intrinsic::nvvm_fma ||
        II->getIntrinsicID() == Intrinsic::nvvm_fma_ftz)
      Args.pop_back();
    // All the target-generic intrinsics currently of interest to us have one
    // type argument, equal to that of the nvvm intrinsic's argument.
    Type *Tys[] = {II->getArgOperand(0)->getType()};
    return CallInst::Create(
        Intrinsic::getOrInsertDeclaration(II->getModule(), *Action.IID, Tys),
        Args);
  }

  // Simplify to target-generic binary op.
  if (Action.BinaryOp)
    return BinaryOperator::Create(*Action.BinaryOp, II->getArgOperand(0),
                                  II->getArgOperand(1), II->getName());

  // Simplify to target-generic cast op.
  if (Action.CastOp)
    return CastInst::Create(*Action.CastOp, II->getArgOperand(0), II->getType(),
                            II->getName());

  // All that's left are the special cases.
  if (!Action.Special)
    return nullptr;

  switch (*Action.Special) {
  case SPC_Reciprocal:
    // Simplify reciprocal.
    return BinaryOperator::Create(
        Instruction::FDiv, ConstantFP::get(II->getArgOperand(0)->getType(), 1),
        II->getArgOperand(0), II->getName());

  case SCP_FunnelShiftClamp: {
    // Canonicalize a clamping funnel shift to the generic llvm funnel shift
    // when possible, as this is easier for llvm to optimize further.
    if (const auto *ShiftConst = dyn_cast<ConstantInt>(II->getArgOperand(2))) {
      const bool IsLeft = II->getIntrinsicID() == Intrinsic::nvvm_fshl_clamp;
      if (ShiftConst->getZExtValue() >= II->getType()->getIntegerBitWidth())
        return IC.replaceInstUsesWith(*II, II->getArgOperand(IsLeft ? 1 : 0));

      const unsigned FshIID = IsLeft ? Intrinsic::fshl : Intrinsic::fshr;
      return CallInst::Create(Intrinsic::getOrInsertDeclaration(
                                  II->getModule(), FshIID, II->getType()),
                              SmallVector<Value *, 3>(II->args()));
    }
    return nullptr;
  }
  }
  llvm_unreachable("All SpecialCase enumerators should be handled in switch.");
}

// Returns whether a pointer in AS is in the given specific address space, or
// nullopt when this cannot be determined at compile time.
static std::optional<bool> isInAddressSpace(unsigned AS, unsigned SpecificAS) {
  if (AS == NVPTXAS::ADDRESS_SPACE_GENERIC ||
      AS == NVPTXAS::ADDRESS_SPACE_ENTRY_PARAM)
    return std::nullopt; // Got to check at run-time.
  if (AS == NVPTXAS::ADDRESS_SPACE_SHARED_CLUSTER &&
      SpecificAS == NVPTXAS::ADDRESS_SPACE_SHARED)
    return std::nullopt;
  return AS == SpecificAS ||
         (AS == NVPTXAS::ADDRESS_SPACE_SHARED &&
          SpecificAS == NVPTXAS::ADDRESS_SPACE_SHARED_CLUSTER);
}

// Returns true/false when we know the answer, nullopt otherwise.
static std::optional<bool> evaluateIsSpace(Intrinsic::ID IID, unsigned AS) {
  switch (IID) {
  case Intrinsic::nvvm_isspacep_global:
    return isInAddressSpace(AS, NVPTXAS::ADDRESS_SPACE_GLOBAL);
  case Intrinsic::nvvm_isspacep_local:
    return isInAddressSpace(AS, NVPTXAS::ADDRESS_SPACE_LOCAL);
  case Intrinsic::nvvm_isspacep_shared:
    return isInAddressSpace(AS, NVPTXAS::ADDRESS_SPACE_SHARED);
  case Intrinsic::nvvm_isspacep_shared_cluster:
    return isInAddressSpace(AS, NVPTXAS::ADDRESS_SPACE_SHARED_CLUSTER);
  case Intrinsic::nvvm_isspacep_const:
    return isInAddressSpace(AS, NVPTXAS::ADDRESS_SPACE_CONST);
  default:
    llvm_unreachable("Unexpected intrinsic");
  }
}

// Returns an instruction pointer (may be nullptr if we do not know the answer).
// Returns nullopt if `II` is not one of the `isspacep` intrinsics.
//
// TODO: If InferAddressSpaces were run early enough in the pipeline this could
// be removed in favor of the constant folding that occurs there through
// rewriteIntrinsicWithAddressSpace
static std::optional<Instruction *>
handleSpaceCheckIntrinsics(InstCombiner &IC, IntrinsicInst &II) {

  switch (auto IID = II.getIntrinsicID()) {
  case Intrinsic::nvvm_isspacep_global:
  case Intrinsic::nvvm_isspacep_local:
  case Intrinsic::nvvm_isspacep_shared:
  case Intrinsic::nvvm_isspacep_shared_cluster:
  case Intrinsic::nvvm_isspacep_const: {
    Value *Op0 = II.getArgOperand(0);
    unsigned AS = Op0->getType()->getPointerAddressSpace();
    // Peek through ASC to generic AS.
    // TODO: we could dig deeper through both ASCs and GEPs.
    if (AS == NVPTXAS::ADDRESS_SPACE_GENERIC)
      if (auto *ASCO = dyn_cast<AddrSpaceCastOperator>(Op0))
        AS = ASCO->getOperand(0)->getType()->getPointerAddressSpace();

    if (std::optional<bool> Answer = evaluateIsSpace(IID, AS))
      return IC.replaceInstUsesWith(II,
                                    ConstantInt::get(II.getType(), *Answer));
    return nullptr; // Don't know the answer, got to check at run time.
  }
  default:
    return std::nullopt;
  }
}

static Instruction *foldAbsIntoRedux(InstCombiner &IC, IntrinsicInst &II) {
  Intrinsic::ID AbsIID;
  switch (II.getIntrinsicID()) {
  case Intrinsic::nvvm_redux_sync_fmin:
  case Intrinsic::nvvm_redux_sync_fmin_abs:
    AbsIID = Intrinsic::nvvm_redux_sync_fmin_abs;
    break;
  case Intrinsic::nvvm_redux_sync_fmax:
  case Intrinsic::nvvm_redux_sync_fmax_abs:
    AbsIID = Intrinsic::nvvm_redux_sync_fmax_abs;
    break;
  case Intrinsic::nvvm_redux_sync_fmin_NaN:
  case Intrinsic::nvvm_redux_sync_fmin_abs_NaN:
    AbsIID = Intrinsic::nvvm_redux_sync_fmin_abs_NaN;
    break;
  case Intrinsic::nvvm_redux_sync_fmax_NaN:
  case Intrinsic::nvvm_redux_sync_fmax_abs_NaN:
    AbsIID = Intrinsic::nvvm_redux_sync_fmax_abs_NaN;
    break;
  default:
    return nullptr;
  }

  auto *Abs = dyn_cast<IntrinsicInst>(II.getArgOperand(0));
  if (!Abs || Abs->getIntrinsicID() != Intrinsic::fabs)
    return nullptr;

  II.setCalledFunction(
      Intrinsic::getOrInsertDeclaration(II.getModule(), AbsIID));
  // These attributes described the absolute value, not its source.
  II.removeParamAttr(0, Attribute::NoFPClass);
  II.removeParamAttr(0, Attribute::Returned);
  return IC.replaceOperand(II, 0, Abs->getArgOperand(0));
}

std::optional<Instruction *>
NVPTXTTIImpl::instCombineIntrinsic(InstCombiner &IC, IntrinsicInst &II) const {
  if (std::optional<Instruction *> I = handleSpaceCheckIntrinsics(IC, II))
    return *I;
  if (Instruction *I = convertNvvmIntrinsicToLlvm(IC, &II))
    return I;
  if (Instruction *I = foldAbsIntoRedux(IC, II))
    return I;
  return std::nullopt;
}

bool NVPTXTTIImpl::isProfitableToSinkOperands(
    Instruction *I, SmallVectorImpl<Use *> &Ops) const {
  auto IsDoubleIntegerExtend = [](Use *U) {
    auto *I = dyn_cast<Instruction>(U);
    if (!I)
      return false;

    if (!isa<ZExtInst>(I) && !isa<SExtInst>(I))
      return false;

    // Require integers, disallow vectors.
    Type *SrcTy = I->getOperand(0)->getType();
    Type *DstTy = I->getType();
    if (!SrcTy->isIntegerTy() || !DstTy->isIntegerTy())
      return false;

    // Only support 2x extensions for i16 and i32 types.
    unsigned SrcSize = SrcTy->getScalarSizeInBits();
    unsigned DstSize = DstTy->getScalarSizeInBits();
    return (SrcSize * 2 == DstSize && (SrcSize == 16 || SrcSize == 32));
  };

  // For *ext casts, if the output size (O) is twice the input size (I), all
  // users are multiplications, and all inputs to these multiplications are
  // demotable to size I (either *ext or a constant), then PTX can generate=
  // a wide multiplication of I * I = O. Sink the *ext instruction to each
  // multiplication block as ISel cannot currently optimize cross-block.

  // Check if casts can be sinked for mul instruction.
  if (I->getOpcode() == Instruction::Mul) {
    auto *Op0 = &I->getOperandUse(0);
    auto *Op1 = &I->getOperandUse(1);
    bool IsOp0DIE = IsDoubleIntegerExtend(Op0);
    bool IsOp1DIE = IsDoubleIntegerExtend(Op1);

    // Non-profitable case.
    if (!IsOp0DIE && !IsOp1DIE)
      return false;

    if (IsOp0DIE && IsOp1DIE) {
      // If both operands are profitable to sink, ensure that sign matches for
      // the extensions.
      bool SameOpcode = cast<Instruction>(Op0)->getOpcode() ==
                        cast<Instruction>(Op1)->getOpcode();
      if (SameOpcode) {
        Ops.push_back(Op0);
        Ops.push_back(Op1);
      }

      return SameOpcode;
    }

    Value *NonDIEOp = I->getOperand(IsOp0DIE);
    Use *DIEOp = &I->getOperandUse(IsOp1DIE);
    bool IsSigned = isa<SExtInst>(DIEOp);
    // Input size will be half of mul's type size.
    unsigned OptSize = (I->getOperand(0)->getType()->getScalarSizeInBits()) / 2;

    // Multiplication by constant is safe if the value doesn't exceed
    // signed/unsigned size.
    if (auto *CI = dyn_cast<ConstantInt>(NonDIEOp)) {
      const APInt &Val = CI->getValue();
      bool IsValidConst =
          IsSigned ? Val.isSignedIntN(OptSize) : Val.isIntN(OptSize);
      if (IsValidConst)
        Ops.push_back(DIEOp);

      return IsValidConst;
    }

    // All checks failed for wide mul profitability.
    return false;
  }

  // GEP gets lowered as shl in NVPTX, so check for wide mul profitability by
  // inspecting indices.
  if (I->getOpcode() == Instruction::GetElementPtr) {
    for (Use &IdxOp : cast<GetElementPtrInst>(I)->indices()) {
      if (IsDoubleIntegerExtend(&IdxOp)) {
        Ops.push_back(&IdxOp);
      }
    }

    return !Ops.empty();
  }

  // Check if casts can be sinked for shl instruction.
  if (I->getOpcode() == Instruction::Shl) {
    Use *Op0 = &I->getOperandUse(0);
    if (!IsDoubleIntegerExtend(Op0))
      return false;

    // Require that shift amount is a constant >= 0 and less than bit width.
    if (auto *C = dyn_cast<ConstantInt>(I->getOperand(1))) {
      APInt ShiftAmt = C->getValue();
      unsigned BitWidth = I->getType()->getScalarSizeInBits();
      if (ShiftAmt.sge(0) && ShiftAmt.slt(BitWidth)) {
        Ops.push_back(Op0);
        return true;
      }
    }

    // Checks failed for shl.
    return false;
  }

  return !Ops.empty();
}

InstructionCost
NVPTXTTIImpl::getInstructionCost(const User *U,
                                 ArrayRef<const Value *> Operands,
                                 TTI::TargetCostKind CostKind) const {
  if (const auto *CI = dyn_cast<CallInst>(U))
    if (const auto *IA = dyn_cast<InlineAsm>(CI->getCalledOperand())) {
      // Without this implementation getCallCost() would return the number
      // of arguments+1 as the cost. Because the cost-model assumes it is a call
      // since it is classified as a call in the IR. A better cost model would
      // be to return the number of asm instructions embedded in the asm
      // string.
      StringRef AsmStr = IA->getAsmString();
      const unsigned InstCount =
          count_if(split(AsmStr, ';'), [](StringRef AsmInst) {
            // Trim off scopes denoted by '{' and '}' as these can be ignored
            AsmInst = AsmInst.trim().ltrim("{} \t\n\v\f\r");
            // This is pretty coarse but does a reasonably good job of
            // identifying things that look like instructions, possibly with a
            // predicate ("@").
            return !AsmInst.empty() &&
                   (AsmInst[0] == '@' || isAlpha(AsmInst[0]) ||
                    AsmInst.contains(".pragma"));
          });
      return InstCount * TargetTransformInfo::TCC_Basic;
    }

  return BaseT::getInstructionCost(U, Operands, CostKind);
}

InstructionCost NVPTXTTIImpl::getArithmeticInstrCost(
    unsigned Opcode, Type *Ty, TTI::TargetCostKind CostKind,
    TTI::OperandValueInfo Op1Info, TTI::OperandValueInfo Op2Info,
    ArrayRef<const Value *> Args, const Instruction *CtxI,
    const TargetLibraryInfo *TLibInfo, ArrayRef<const Value *> Scalars) const {
  // Legalize the type.
  std::pair<InstructionCost, MVT> LT = getTypeLegalizationCost(Ty);

  int ISD = TLI->InstructionOpcodeToISD(Opcode);

  switch (ISD) {
  default:
    return BaseT::getArithmeticInstrCost(Opcode, Ty, CostKind, Op1Info,
                                         Op2Info);
  case ISD::ADD:
  case ISD::MUL:
  case ISD::XOR:
  case ISD::OR:
  case ISD::AND:
    // The machine code (SASS) simulates an i64 with two i32. Therefore, we
    // estimate that arithmetic operations on i64 are twice as expensive as
    // those on types that can fit into one machine register.
    if (LT.second.SimpleTy == MVT::i64)
      return 2 * LT.first;
    // Delegate other cases to the basic TTI.
    return BaseT::getArithmeticInstrCost(Opcode, Ty, CostKind, Op1Info,
                                         Op2Info);
  }
}

void NVPTXTTIImpl::getUnrollingPreferences(
    Loop *L, ScalarEvolution &SE, TTI::UnrollingPreferences &UP,
    OptimizationRemarkEmitter *ORE) const {
  BaseT::getUnrollingPreferences(L, SE, UP, ORE);

  // Enable partial unrolling and runtime unrolling, but reduce the
  // threshold.  This partially unrolls small loops which are often
  // unrolled by the PTX to SASS compiler and unrolling earlier can be
  // beneficial.
  UP.Partial = UP.Runtime = true;
  UP.PartialThreshold = UP.Threshold / 4;
}

void NVPTXTTIImpl::getPeelingPreferences(Loop *L, ScalarEvolution &SE,
                                         TTI::PeelingPreferences &PP) const {
  BaseT::getPeelingPreferences(L, SE, PP);
}

namespace {
enum class InvalidAddressSpaceAction { LeaveUnchanged, Trap };

// Describes how to specialize GenericID's PointerOperand from generic memory to
// one of AddressSpaces, using SpecificID (which may be the same intrinsic).
// Trap only when InvalidAction permits it and the pointer is provably outside
// every listed address space; otherwise leave the intrinsic unchanged.
struct IntrinsicAddressSpaceInfo {
  Intrinsic::ID GenericID;
  Intrinsic::ID SpecificID;
  SmallVector<unsigned, 2> AddressSpaces;
  InvalidAddressSpaceAction InvalidAction;
  unsigned PointerOperand;

  IntrinsicAddressSpaceInfo(
      Intrinsic::ID GenericID, Intrinsic::ID SpecificID,
      ArrayRef<unsigned> AddressSpaces = {NVPTXAS::ADDRESS_SPACE_SHARED},
      InvalidAddressSpaceAction InvalidAction = InvalidAddressSpaceAction::Trap,
      unsigned PointerOperand = 0)
      : GenericID(GenericID), SpecificID(SpecificID),
        AddressSpaces(AddressSpaces), InvalidAction(InvalidAction),
        PointerOperand(PointerOperand) {}

  IntrinsicAddressSpaceInfo(
      Intrinsic::ID IID,
      ArrayRef<unsigned> AddressSpaces = {NVPTXAS::ADDRESS_SPACE_SHARED},
      InvalidAddressSpaceAction InvalidAction = InvalidAddressSpaceAction::Trap,
      unsigned PointerOperand = 0)
      : IntrinsicAddressSpaceInfo(IID, IID, AddressSpaces, InvalidAction,
                                  PointerOperand) {}
};
} // namespace

static const IntrinsicAddressSpaceInfo *
getIntrinsicAddressSpaceInfo(Intrinsic::ID IID) {
  static const auto Infos = [] {
    const IntrinsicAddressSpaceInfo Entries[] = {
        {Intrinsic::nvvm_mbarrier_init},
        {Intrinsic::nvvm_mbarrier_inval, Intrinsic::nvvm_mbarrier_inval_shared},
        {Intrinsic::nvvm_mbarrier_check_layout},
        {Intrinsic::nvvm_mbarrier_arrive,
         Intrinsic::nvvm_mbarrier_arrive_shared},
        {Intrinsic::nvvm_mbarrier_arrive_noComplete,
         Intrinsic::nvvm_mbarrier_arrive_noComplete_shared},
        {Intrinsic::nvvm_mbarrier_arrive_drop,
         Intrinsic::nvvm_mbarrier_arrive_drop_shared},
        {Intrinsic::nvvm_mbarrier_arrive_drop_noComplete,
         Intrinsic::nvvm_mbarrier_arrive_drop_noComplete_shared},
        {Intrinsic::nvvm_mbarrier_test_wait,
         Intrinsic::nvvm_mbarrier_test_wait_shared},
        {Intrinsic::nvvm_cp_async_mbarrier_arrive,
         Intrinsic::nvvm_cp_async_mbarrier_arrive_shared},
        {Intrinsic::nvvm_cp_async_mbarrier_arrive_noinc,
         Intrinsic::nvvm_cp_async_mbarrier_arrive_noinc_shared},
        // Other address spaces cannot be specialized but do not imply undefined
        // behavior for prefetch.tensormap.
        {Intrinsic::nvvm_prefetch_tensormap,
         {NVPTXAS::ADDRESS_SPACE_CONST, NVPTXAS::ADDRESS_SPACE_ENTRY_PARAM},
         InvalidAddressSpaceAction::LeaveUnchanged},
    };
    return SmallDenseMap<Intrinsic::ID, IntrinsicAddressSpaceInfo, 16>(
        llvm::from_range, llvm::map_range(Entries, [](const auto &Info) {
          return std::pair{Info.GenericID, Info};
        }));
  }();
  auto It = Infos.find(IID);
  return It == Infos.end() ? nullptr : &It->second;
}

bool NVPTXTTIImpl::collectFlatAddressOperands(SmallVectorImpl<int> &OpIndexes,
                                              Intrinsic::ID IID) const {
  if (const auto *Info = getIntrinsicAddressSpaceInfo(IID)) {
    OpIndexes.push_back(Info->PointerOperand);
    return true;
  }
  switch (IID) {
  case Intrinsic::nvvm_isspacep_const:
  case Intrinsic::nvvm_isspacep_global:
  case Intrinsic::nvvm_isspacep_local:
  case Intrinsic::nvvm_isspacep_shared:
  case Intrinsic::nvvm_isspacep_shared_cluster: {
    OpIndexes.push_back(0);
    return true;
  }
  }
  return false;
}

Value *NVPTXTTIImpl::rewriteIntrinsicWithAddressSpace(IntrinsicInst *II,
                                                      Value *OldV,
                                                      Value *NewV) const {
  const Intrinsic::ID IID = II->getIntrinsicID();
  if (const auto *Info = getIntrinsicAddressSpaceInfo(IID)) {
    if (II->getArgOperand(Info->PointerOperand) != OldV)
      return nullptr;

    unsigned NewAS = NewV->getType()->getPointerAddressSpace();
    if (!llvm::is_contained(Info->AddressSpaces, NewAS)) {
      // A missing rewrite is not necessarily invalid. Trap only when the
      // address is provably outside every allowed space and the entry permits
      // it.
      if (Info->InvalidAction == InvalidAddressSpaceAction::LeaveUnchanged ||
          !llvm::all_of(Info->AddressSpaces, [NewAS](unsigned AS) {
            return isInAddressSpace(NewAS, AS) == false;
          }))
        return nullptr;
      // InferAddressSpaces preserves the CFG. Emit a trap here and leave
      // truncating the block at the noreturn call to SimplifyCFG.
      Value *Trap = IRBuilder<>(II).CreateIntrinsic(Intrinsic::trap, {});
      return II->getType()->isVoidTy() ? Trap : PoisonValue::get(II->getType());
    }

    SmallVector<Type *, 8> ArgTypes(II->getFunctionType()->params());
    ArgTypes[Info->PointerOperand] = NewV->getType();
    FunctionType *FT = FunctionType::get(II->getType(), ArgTypes, false);
    SmallVector<Type *, 4> OverloadTypes;
    if (!Intrinsic::isSignatureValid(Info->SpecificID, FT, OverloadTypes))
      return nullptr;
    Function *Decl = Intrinsic::getOrInsertDeclaration(
        II->getModule(), Info->SpecificID, OverloadTypes);
    II->setArgOperand(Info->PointerOperand, NewV);
    II->setCalledFunction(Decl);
    return II;
  }
  switch (IID) {
  case Intrinsic::nvvm_isspacep_const:
  case Intrinsic::nvvm_isspacep_global:
  case Intrinsic::nvvm_isspacep_local:
  case Intrinsic::nvvm_isspacep_shared:
  case Intrinsic::nvvm_isspacep_shared_cluster: {
    const unsigned NewAS = NewV->getType()->getPointerAddressSpace();
    if (const auto R = evaluateIsSpace(IID, NewAS))
      return ConstantInt::get(II->getType(), *R);
    return nullptr;
  }
  }
  return nullptr;
}

bool NVPTXTTIImpl::isLegalMaskedStore(Type *DataTy, Align Alignment,
                                      unsigned AddrSpace,
                                      TTI::MaskKind MaskKind) const {
  if (MaskKind != TTI::MaskKind::ConstantMask)
    return false;

  //  We currently only support this feature for 256-bit vectors, so the
  //  alignment must be at least 32
  if (Alignment < 32)
    return false;

  if (!ST->has256BitVectorLoadStore(AddrSpace))
    return false;

  auto *VTy = dyn_cast<FixedVectorType>(DataTy);
  if (!VTy)
    return false;

  auto *ElemTy = VTy->getScalarType();
  return (ElemTy->getScalarSizeInBits() == 32 && VTy->getNumElements() == 8) ||
         (ElemTy->getScalarSizeInBits() == 64 && VTy->getNumElements() == 4);
}

bool NVPTXTTIImpl::isLegalMaskedLoad(Type *DataTy, Align Alignment,
                                     unsigned /*AddrSpace*/,
                                     TTI::MaskKind MaskKind) const {
  if (MaskKind != TTI::MaskKind::ConstantMask)
    return false;

  if (Alignment < DL.getTypeStoreSize(DataTy))
    return false;

  // We do not support sub-byte element type masked loads.
  auto *VTy = dyn_cast<FixedVectorType>(DataTy);
  if (!VTy)
    return false;
  return VTy->getElementType()->getScalarSizeInBits() >= 8;
}

unsigned NVPTXTTIImpl::getLoadStoreVecRegBitWidth(unsigned AddrSpace) const {
  // 256 bit loads/stores are currently only supported for global address space
  if (ST->has256BitVectorLoadStore(AddrSpace))
    return 256;
  return 128;
}

// Returns true if V is a value that the host passed to a kernel at launch,
// e.g., kernel arguments or loads from the parameter space.
static bool isKernelLaunchValue(const Value *V) {
  if (const auto *Arg = dyn_cast<Argument>(V))
    return isKernelFunction(*Arg->getParent()) && !Arg->hasByValAttr();
  if (const auto *LI = dyn_cast<LoadInst>(V)) {
    unsigned UnderlyingPtrAS = getUnderlyingObject(LI->getPointerOperand())
                                   ->getType()
                                   ->getPointerAddressSpace();
    return UnderlyingPtrAS == ADDRESS_SPACE_ENTRY_PARAM;
  }
  return false;
}

unsigned NVPTXTTIImpl::getAssumedAddrSpace(const Value *V) const {
  if (isa<AllocaInst>(V))
    return ADDRESS_SPACE_LOCAL;

  // We assume that all device parameters that are passed byval will be
  // placed in the local AS. Very simple cases will be updated after ISel to
  // use the device param space where possible.
  if (const auto *Arg = dyn_cast<Argument>(V))
    if (Arg->hasByValAttr() && !isKernelFunction(*Arg->getParent()))
      return ADDRESS_SPACE_LOCAL;

  const NVPTXTargetMachine &TM =
      static_cast<const NVPTXTargetMachine &>(getTLI()->getTargetMachine());
  if (TM.getDrvInterface() != NVPTX::CUDA)
    return -1;

  // The host may only pass global pointers to a CUDA kernel, either as such or
  // as integers that the kernel merely converts to pointers.
  if (isKernelLaunchValue(V))
    return ADDRESS_SPACE_GLOBAL;
  if (const auto *IntToPtr = dyn_cast<IntToPtrInst>(V)) {
    const Value *Src = IntToPtr->getOperand(0);
    if (isKernelLaunchValue(Src) && all_of(Src->users(), IsaPred<IntToPtrInst>))
      return ADDRESS_SPACE_GLOBAL;
  }

  return -1;
}

void NVPTXTTIImpl::collectKernelLaunchBounds(
    const Function &F,
    SmallVectorImpl<std::pair<StringRef, int64_t>> &LB) const {
  if (const auto Val = getMaxClusterRank(F))
    LB.push_back({"maxclusterrank", *Val});

  const auto MaxNTID = getMaxNTID(F);
  if (MaxNTID.size() > 0)
    LB.push_back({"maxntidx", MaxNTID[0]});
  if (MaxNTID.size() > 1)
    LB.push_back({"maxntidy", MaxNTID[1]});
  if (MaxNTID.size() > 2)
    LB.push_back({"maxntidz", MaxNTID[2]});
}

// Global addresses can only be materialized if they are in generic global or
// constant space.
bool NVPTXTTIImpl::shouldBuildLookupTablesForConstant(Constant *C) const {
  if (const auto *GV = dyn_cast<GlobalValue>(C)) {
    const unsigned AS = GV->getAddressSpace();
    return AS == NVPTXAS::ADDRESS_SPACE_GENERIC ||
           AS == NVPTXAS::ADDRESS_SPACE_GLOBAL ||
           AS == NVPTXAS::ADDRESS_SPACE_CONST;
  }
  return true;
}

ValueUniformity NVPTXTTIImpl::getValueUniformity(const Value *V) const {
  if (isSourceOfDivergence(V))
    return ValueUniformity::NeverUniform;

  return ValueUniformity::Default;
}
