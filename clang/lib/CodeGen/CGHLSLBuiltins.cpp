//===------- CGHLSLBuiltins.cpp - Emit LLVM Code for HLSL builtins --------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This contains code to emit HLSL Builtin calls as LLVM code.
//
//===----------------------------------------------------------------------===//

#include "CGBuiltin.h"
#include "CGHLSLRuntime.h"
#include "CodeGenFunction.h"
#include "clang/AST/HLSLResource.h"
#include "clang/AST/MatrixUtils.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/IR/MatrixBuilder.h"
#include "llvm/Support/DXILABI.h"

using namespace clang;
using namespace CodeGen;
using namespace llvm;

static uint64_t
getEffectiveBarrierMemoryFlags(uint64_t MemoryFlags,
                               llvm::Triple::EnvironmentType Stage) {
  constexpr uint64_t AllMemory =
      llvm::to_underlying(llvm::dxil::BarrierMemoryTypeFlag::ValidMask);
  if (MemoryFlags != AllMemory || Stage == llvm::Triple::Library ||
      Stage == llvm::Triple::UnknownEnvironment)
    return MemoryFlags;

  constexpr uint64_t GroupSharedMemory =
      llvm::to_underlying(llvm::dxil::BarrierMemoryTypeFlag::GroupSharedMemory);
  constexpr uint64_t NodeMemory =
      llvm::to_underlying(llvm::dxil::BarrierMemoryTypeFlag::NodeMemory);
  const bool HasVisibleGroup = Stage == llvm::Triple::Compute ||
                               Stage == llvm::Triple::Mesh ||
                               Stage == llvm::Triple::Amplification;
  if (!HasVisibleGroup)
    MemoryFlags &= ~GroupSharedMemory;
  // Clang has no node shader stage yet, so no known stage exposes node memory.
  return MemoryFlags & ~NodeMemory;
}

static Value *handleAsDoubleBuiltin(CodeGenFunction &CGF, const CallExpr *E) {
  assert((E->getArg(0)->getType()->hasUnsignedIntegerRepresentation() &&
          E->getArg(1)->getType()->hasUnsignedIntegerRepresentation()) &&
         "asdouble operands types mismatch");
  Value *OpLowBits = CGF.EmitScalarExpr(E->getArg(0));
  Value *OpHighBits = CGF.EmitScalarExpr(E->getArg(1));

  llvm::Type *ResultType = CGF.DoubleTy;
  int N = 1;
  if (auto *VTy = E->getArg(0)->getType()->getAs<clang::VectorType>()) {
    N = VTy->getNumElements();
    ResultType = llvm::FixedVectorType::get(CGF.DoubleTy, N);
  }

  if (CGF.CGM.getTarget().getTriple().isDXIL())
    return CGF.Builder.CreateIntrinsic(
        /*ReturnType=*/ResultType, Intrinsic::dx_asdouble,
        {OpLowBits, OpHighBits}, nullptr, "hlsl.asdouble");

  if (!E->getArg(0)->getType()->isVectorType()) {
    OpLowBits = CGF.Builder.CreateVectorSplat(1, OpLowBits);
    OpHighBits = CGF.Builder.CreateVectorSplat(1, OpHighBits);
  }

  llvm::SmallVector<int> Mask;
  for (int i = 0; i < N; i++) {
    Mask.push_back(i);
    Mask.push_back(i + N);
  }

  Value *BitVec = CGF.Builder.CreateShuffleVector(OpLowBits, OpHighBits, Mask);

  return CGF.Builder.CreateBitCast(BitVec, ResultType);
}

static Value *handleHlslClip(const CallExpr *E, CodeGenFunction *CGF) {
  Value *Op0 = CGF->EmitScalarExpr(E->getArg(0));

  Constant *FZeroConst = ConstantFP::getZero(CGF->FloatTy);
  Value *CMP;
  Value *LastInstr;

  if (const auto *VecTy = E->getArg(0)->getType()->getAs<clang::VectorType>()) {
    FZeroConst = ConstantVector::getSplat(
        ElementCount::getFixed(VecTy->getNumElements()), FZeroConst);
    auto *FCompInst = CGF->Builder.CreateFCmpOLT(Op0, FZeroConst);
    CMP = CGF->Builder.CreateIntrinsic(
        CGF->Builder.getInt1Ty(), Intrinsic::vector_reduce_or, {FCompInst});
  } else {
    CMP = CGF->Builder.CreateFCmpOLT(Op0, FZeroConst);
  }

  if (CGF->CGM.getTarget().getTriple().isDXIL()) {
    LastInstr = CGF->Builder.CreateIntrinsic(Intrinsic::dx_discard, {CMP});
  } else if (CGF->CGM.getTarget().getTriple().isSPIRV()) {
    BasicBlock *LT0 = CGF->createBasicBlock("lt0", CGF->CurFn);
    BasicBlock *End = CGF->createBasicBlock("end", CGF->CurFn);

    CGF->Builder.CreateCondBr(CMP, LT0, End);

    CGF->Builder.SetInsertPoint(LT0);

    CGF->Builder.CreateIntrinsic(Intrinsic::spv_discard, {});

    LastInstr = CGF->Builder.CreateBr(End);
    CGF->Builder.SetInsertPoint(End);
  } else {
    llvm_unreachable("Backend Codegen not supported.");
  }

  return LastInstr;
}

static Value *handleHlslSplitdouble(const CallExpr *E, CodeGenFunction *CGF) {
  Value *Op0 = CGF->EmitScalarExpr(E->getArg(0));
  const auto *OutArg1 = dyn_cast<HLSLOutArgExpr>(E->getArg(1));
  const auto *OutArg2 = dyn_cast<HLSLOutArgExpr>(E->getArg(2));

  CallArgList Args;
  LValue Op1TmpLValue =
      CGF->EmitHLSLOutArgExpr(OutArg1, Args, OutArg1->getType());
  LValue Op2TmpLValue =
      CGF->EmitHLSLOutArgExpr(OutArg2, Args, OutArg2->getType());

  if (CGF->getTarget().getCXXABI().areArgsDestroyedLeftToRightInCallee())
    Args.reverseWritebacks();

  Value *LowBits = nullptr;
  Value *HighBits = nullptr;

  if (CGF->CGM.getTarget().getTriple().isDXIL()) {
    llvm::Type *RetElementTy = CGF->Int32Ty;
    if (auto *Op0VecTy = E->getArg(0)->getType()->getAs<clang::VectorType>())
      RetElementTy = llvm::VectorType::get(
          CGF->Int32Ty, ElementCount::getFixed(Op0VecTy->getNumElements()));
    else if (auto *Op0MatTy =
                 E->getArg(0)->getType()->getAs<ConstantMatrixType>())
      RetElementTy = llvm::VectorType::get(
          CGF->Int32Ty, ElementCount::getFixed(Op0MatTy->getNumRows() *
                                               Op0MatTy->getNumColumns()));

    auto *RetTy = llvm::StructType::get(RetElementTy, RetElementTy);

    Value *CI = CGF->Builder.CreateIntrinsic(
        RetTy, Intrinsic::dx_splitdouble, {Op0}, nullptr, "hlsl.splitdouble");

    LowBits = CGF->Builder.CreateExtractValue(CI, 0);
    HighBits = CGF->Builder.CreateExtractValue(CI, 1);
  } else {
    // For Non DXIL targets we generate the instructions.

    if (!Op0->getType()->isVectorTy()) {
      FixedVectorType *DestTy = FixedVectorType::get(CGF->Int32Ty, 2);
      Value *Bitcast = CGF->Builder.CreateBitCast(Op0, DestTy);

      LowBits = CGF->Builder.CreateExtractElement(Bitcast, (uint64_t)0);
      HighBits = CGF->Builder.CreateExtractElement(Bitcast, 1);
    } else {
      int NumElements = 1;
      if (const auto *VecTy =
              E->getArg(0)->getType()->getAs<clang::VectorType>())
        NumElements = VecTy->getNumElements();
      else if (const auto *MatTy =
                   E->getArg(0)->getType()->getAs<ConstantMatrixType>())
        NumElements = MatTy->getNumRows() * MatTy->getNumColumns();

      FixedVectorType *Uint32VecTy =
          FixedVectorType::get(CGF->Int32Ty, NumElements * 2);
      Value *Uint32Vec = CGF->Builder.CreateBitCast(Op0, Uint32VecTy);
      if (NumElements == 1) {
        LowBits = CGF->Builder.CreateExtractElement(Uint32Vec, (uint64_t)0);
        HighBits = CGF->Builder.CreateExtractElement(Uint32Vec, 1);
      } else {
        SmallVector<int> EvenMask, OddMask;
        for (int I = 0, E = NumElements; I != E; ++I) {
          EvenMask.push_back(I * 2);
          OddMask.push_back(I * 2 + 1);
        }
        LowBits = CGF->Builder.CreateShuffleVector(Uint32Vec, EvenMask);
        HighBits = CGF->Builder.CreateShuffleVector(Uint32Vec, OddMask);
      }
    }
  }
  CGF->Builder.CreateStore(LowBits, Op1TmpLValue.getAddress());
  auto *LastInst =
      CGF->Builder.CreateStore(HighBits, Op2TmpLValue.getAddress());
  CGF->EmitWritebacks(Args);
  return LastInst;
}

static Value *handleHlslWaveActiveBallot(CodeGenFunction &CGF,
                                         const CallExpr *E) {
  Value *Cond = CGF.EmitScalarExpr(E->getArg(0));
  llvm::Type *I32 = CGF.Int32Ty;

  llvm::Type *Vec4I32 = llvm::FixedVectorType::get(I32, 4);
  [[maybe_unused]] llvm::StructType *Struct4I32 =
      llvm::StructType::get(CGF.getLLVMContext(), {I32, I32, I32, I32});

  if (CGF.CGM.getTarget().getTriple().isDXIL()) {
    // Call DXIL intrinsic: returns { i32, i32, i32, i32 }
    Value *StructVal =
        CGF.EmitIntrinsicCall(Intrinsic::dx_wave_ballot, {I32}, {Cond});
    assert(StructVal->getType() == Struct4I32 &&
           "dx.wave.ballot must return {i32,i32,i32,i32}");

    // Reassemble struct to <4 x i32>
    llvm::Value *VecVal = llvm::PoisonValue::get(Vec4I32);
    for (unsigned I = 0; I < 4; ++I) {
      Value *Elt = CGF.Builder.CreateExtractValue(StructVal, I);
      VecVal =
          CGF.Builder.CreateInsertElement(VecVal, Elt, CGF.Builder.getInt32(I));
    }

    return VecVal;
  }

  if (CGF.CGM.getTarget().getTriple().isSPIRV())
    return CGF.EmitIntrinsicCall(Intrinsic::spv_subgroup_ballot, {Cond});

  llvm_unreachable(
      "WaveActiveBallot is only supported for DXIL and SPIRV targets");
}

static Value *handleElementwiseF16ToF32(CodeGenFunction &CGF,
                                        const CallExpr *E) {
  Value *Op0 = CGF.EmitScalarExpr(E->getArg(0));
  QualType Op0Ty = E->getArg(0)->getType();
  llvm::Type *ResType = CGF.FloatTy;
  uint64_t NumElements = 0;
  if (Op0->getType()->isVectorTy()) {
    NumElements =
        E->getArg(0)->getType()->castAs<clang::VectorType>()->getNumElements();
    ResType =
        llvm::VectorType::get(ResType, ElementCount::getFixed(NumElements));
  }
  if (!Op0Ty->hasUnsignedIntegerRepresentation())
    llvm_unreachable(
        "f16tof32 operand must have an unsigned int representation");

  if (CGF.CGM.getTriple().isDXIL())
    return CGF.Builder.CreateIntrinsic(ResType, Intrinsic::dx_legacyf16tof32,
                                       ArrayRef<Value *>{Op0}, nullptr,
                                       "hlsl.f16tof32");

  if (CGF.CGM.getTriple().isSPIRV()) {
    // We use the SPIRV UnpackHalf2x16 operation to avoid the need for the
    // Int16 and Float16 capabilities
    auto *UnpackType =
        llvm::VectorType::get(CGF.FloatTy, ElementCount::getFixed(2));

    if (NumElements == 0) {
      // a scalar input - simply extract the first element of the unpacked
      // vector
      Value *Unpack = CGF.Builder.CreateIntrinsic(
          UnpackType, Intrinsic::spv_unpackhalf2x16, ArrayRef<Value *>{Op0});
      return CGF.Builder.CreateExtractElement(Unpack, (uint64_t)0);
    }

    // a vector input - build a congruent output vector by iterating through
    // the input vector calling unpackhalf2x16 for each element
    Value *Result = PoisonValue::get(ResType);
    for (uint64_t I = 0; I < NumElements; I++) {
      Value *InVal = CGF.Builder.CreateExtractElement(Op0, I);
      Value *Unpack = CGF.Builder.CreateIntrinsic(
          UnpackType, Intrinsic::spv_unpackhalf2x16, ArrayRef<Value *>{InVal});
      Value *Res = CGF.Builder.CreateExtractElement(Unpack, (uint64_t)0);
      Result = CGF.Builder.CreateInsertElement(Result, Res, I);
    }
    return Result;
  }

  llvm_unreachable("Intrinsic F16ToF32 not supported by target architecture");
}

static Value *handleElementwiseF32ToF16(CodeGenFunction &CGF,
                                        const CallExpr *E) {
  Value *Op0 = CGF.EmitScalarExpr(E->getArg(0));
  QualType Op0Ty = E->getArg(0)->getType();
  llvm::Type *ResType = CGF.IntTy;
  uint64_t NumElements = 0;
  if (Op0->getType()->isVectorTy()) {
    NumElements =
        E->getArg(0)->getType()->castAs<clang::VectorType>()->getNumElements();
    ResType =
        llvm::VectorType::get(ResType, ElementCount::getFixed(NumElements));
  }
  if (!Op0Ty->hasFloatingRepresentation())
    llvm_unreachable("f32tof16 operand must have a float representation");

  if (CGF.CGM.getTriple().isDXIL())
    return CGF.Builder.CreateIntrinsic(ResType, Intrinsic::dx_legacyf32tof16,
                                       ArrayRef<Value *>{Op0}, nullptr,
                                       "hlsl.f32tof16");

  if (CGF.CGM.getTriple().isSPIRV()) {
    // We use the SPIRV PackHalf2x16 operation to avoid the need for the
    // Int16 and Float16 capabilities
    auto *PackType =
        llvm::VectorType::get(CGF.FloatTy, ElementCount::getFixed(2));

    if (NumElements == 0) {
      // a scalar input - simply insert the scalar in the first element
      // of the 2 element float vector
      Value *Float2 = Constant::getNullValue(PackType);
      Float2 = CGF.Builder.CreateInsertElement(Float2, Op0, (uint64_t)0);
      Value *Result = CGF.Builder.CreateIntrinsic(
          ResType, Intrinsic::spv_packhalf2x16, ArrayRef<Value *>{Float2});
      return Result;
    }

    // a vector input - build a congruent output vector by iterating through
    // the input vector calling packhalf2x16 for each element
    Value *Result = PoisonValue::get(ResType);
    for (uint64_t I = 0; I < NumElements; I++) {
      Value *Float2 = Constant::getNullValue(PackType);
      Value *InVal = CGF.Builder.CreateExtractElement(Op0, I);
      Float2 = CGF.Builder.CreateInsertElement(Float2, InVal, (uint64_t)0);
      Value *Res = CGF.Builder.CreateIntrinsic(
          CGF.IntTy, Intrinsic::spv_packhalf2x16, ArrayRef<Value *>{Float2});
      Result = CGF.Builder.CreateInsertElement(Result, Res, I);
    }
    return Result;
  }

  llvm_unreachable("Intrinsic F32ToF16 not supported by target architecture");
}

// Scopeless atomics will default to CrossDevice, which is illegal in Vulkan.
// Set the memory scope: Workgroup for groupshared, otherwise Device.
static llvm::SyncScope::ID getHLSLAtomicScope(CodeGenFunction &CGF,
                                              const LValue &DestLV) {
  StringRef ScopeName = DestLV.getAddressSpace() == LangAS::hlsl_groupshared
                            ? "workgroup"
                            : "device";
  return CGF.getLLVMContext().getOrInsertSyncScopeID(ScopeName);
}

// The destination can name one element of a vector, as in `buf[0].z` or
// `gs[i]`. `LValue::getAddress` gives the address of the whole vector for such
// an lvalue, so index into the vector to get the address of the element. Sema
// rejects a multi-element swizzle, so the access is always a single element.
static Address getHLSLAtomicDestAddr(CodeGenFunction &CGF,
                                     const LValue &DestLV) {
  if (!DestLV.isVectorElt() && !DestLV.isExtVectorElt())
    return DestLV.getAddress();

  Address VecAddr = DestLV.isVectorElt() ? DestLV.getVectorAddress()
                                         : DestLV.getExtVectorAddress();
  Value *Idx = DestLV.isVectorElt()
                   ? DestLV.getVectorIdx()
                   : llvm::ConstantInt::get(CGF.SizeTy,
                                            CodeGenFunction::getAccessedFieldNo(
                                                0, DestLV.getExtVectorElts()));

  // A vector-element lvalue reports the type of the whole vector, so take the
  // element type from the address. HLSL also treats a scalar as a one-element
  // vector, in which case the address already has the element type.
  llvm::Type *VecTy = VecAddr.getElementType();
  llvm::Type *ElemTy = VecTy->isVectorTy()
                           ? cast<llvm::VectorType>(VecTy)->getElementType()
                           : VecTy;
  return CGF.Builder.CreateGEP(CGF, VecAddr.withElementType(ElemTy), Idx);
}

static LValue getHLSLAtomicOriginalValueLValue(CodeGenFunction &CGF,
                                               const Expr *E,
                                               CallArgList &Args) {
  if (const auto *OutArg = dyn_cast<HLSLOutArgExpr>(E))
    return CGF.EmitHLSLOutArgExpr(OutArg, Args, OutArg->getType());
  return CGF.EmitLValue(E);
}

static Value *handleInterlockedOp(CodeGenFunction &CGF, const CallExpr *E,
                                  llvm::AtomicRMWInst::BinOp Op) {
  // Emit `atomicrmw <op>` directly — no intermediate intrinsic needed on
  // either DXIL or SPIR-V.
  LValue DestLV = CGF.EmitLValue(E->getArg(0));
  Address DestAddr = getHLSLAtomicDestAddr(CGF, DestLV);
  Value *Val = CGF.EmitScalarExpr(E->getArg(1));
  [[maybe_unused]] QualType ValTy = E->getArg(1)->getType();
  if (Op == llvm::AtomicRMWInst::Xchg)
    assert((ValTy->isIntegerType() || ValTy->isFloatingType()) &&
           "InterlockedExchange value operand must be an integer or a float");
  else
    assert(ValTy->isIntegerType() &&
           "Intrinsic InterlockedOp value operand must be an integer");

  llvm::SyncScope::ID SSID = getHLSLAtomicScope(CGF, DestLV);

  llvm::AtomicRMWInst *Call = CGF.Builder.CreateAtomicRMW(
      Op, DestAddr, Val, llvm::AtomicOrdering::Monotonic, SSID);

  // The 3-arg overload writes the old value (the RMW's return value) into
  // the `original_value` reference parameter.
  if (E->getNumArgs() == 3) {
    CallArgList Args;
    LValue OrigLV = getHLSLAtomicOriginalValueLValue(CGF, E->getArg(2), Args);
    CGF.EmitStoreThroughLValue(RValue::get(Call), OrigLV);
    CGF.EmitWritebacks(Args);
  }
  return Call;
}

// Emit `cmpxchg` for InterlockedCompareStore and InterlockedCompareExchange.
// Compare-exchange also reports the previous value.
static Value *handleInterlockedCompareOp(CodeGenFunction &CGF,
                                         const CallExpr *E) {
  LValue DestLV = CGF.EmitLValue(E->getArg(0));
  Address DestAddr = getHLSLAtomicDestAddr(CGF, DestLV);
  Value *Compare = CGF.EmitScalarExpr(E->getArg(1));
  Value *Val = CGF.EmitScalarExpr(E->getArg(2));

  // `cmpxchg` takes an integer or a pointer, so the float-bitwise operations
  // work on the bit pattern of the float. This is what those operations mean,
  // and DXIL and SPIR-V both need the integer form.
  llvm::Type *FloatTy = nullptr;
  if (Compare->getType()->isFloatingPointTy()) {
    FloatTy = Compare->getType();
    llvm::Type *IntTy =
        CGF.Builder.getIntNTy(FloatTy->getPrimitiveSizeInBits());
    Compare = CGF.Builder.CreateBitCast(Compare, IntTy);
    Val = CGF.Builder.CreateBitCast(Val, IntTy);
    DestAddr = DestAddr.withElementType(IntTy);
  }

  Value *Pair = CGF.Builder.CreateAtomicCmpXchg(
      DestAddr, Compare, Val, llvm::AtomicOrdering::Monotonic,
      llvm::AtomicOrdering::Monotonic, getHLSLAtomicScope(CGF, DestLV));

  // Compare-store reports nothing, so it leaves the `cmpxchg` result unused.
  if (E->getNumArgs() < 4)
    return Pair;

  // `cmpxchg` yields a { previous value, success } pair. HLSL reports only the
  // previous value, through the `original_value` reference parameter.
  Value *Original = CGF.Builder.CreateExtractValue(Pair, 0);
  if (FloatTy)
    Original = CGF.Builder.CreateBitCast(Original, FloatTy);
  CallArgList Args;
  LValue OrigLV = getHLSLAtomicOriginalValueLValue(CGF, E->getArg(3), Args);
  CGF.EmitStoreThroughLValue(RValue::get(Original), OrigLV);
  CGF.EmitWritebacks(Args);
  return Original;
}

static Value *emitBufferStride(CodeGenFunction *CGF, const Expr *HandleExpr,
                               LValue &Stride) {
  // Figure out the stride of the buffer elements from the handle type.
  auto *HandleTy =
      cast<HLSLAttributedResourceType>(HandleExpr->getType().getTypePtr());
  QualType ElementTy = HandleTy->getContainedType();
  Value *StrideValue = CGF->getTypeSize(ElementTy);
  return CGF->Builder.CreateStore(StrideValue, Stride.getAddress());
}

// Return dot product intrinsic that corresponds to the QT scalar type
static Intrinsic::ID getDotProductIntrinsic(CGHLSLRuntime &RT, QualType QT) {
  if (QT->isFloatingType())
    return RT.getFDotIntrinsic();
  if (QT->isSignedIntegerType())
    return RT.getSDotIntrinsic();
  assert(QT->isUnsignedIntegerType());
  return RT.getUDotIntrinsic();
}

static Intrinsic::ID getFirstBitHighIntrinsic(CGHLSLRuntime &RT, QualType QT) {
  if (QT->hasSignedIntegerRepresentation()) {
    return RT.getFirstBitSHighIntrinsic();
  }

  assert(QT->hasUnsignedIntegerRepresentation());
  return RT.getFirstBitUHighIntrinsic();
}

// Return wave active sum that corresponds to the QT scalar type
static Intrinsic::ID getWaveActiveSumIntrinsic(llvm::Triple::ArchType Arch,
                                               QualType QT) {
  switch (Arch) {
  case llvm::Triple::spirv:
    return Intrinsic::spv_wave_reduce_sum;
  case llvm::Triple::dxil: {
    if (QT->isUnsignedIntegerType())
      return Intrinsic::dx_wave_reduce_usum;
    return Intrinsic::dx_wave_reduce_sum;
  }
  default:
    llvm_unreachable("Intrinsic WaveActiveSum"
                     " not supported by target architecture");
  }
}

// Return wave active product that corresponds to the QT scalar type
static Intrinsic::ID getWaveActiveProductIntrinsic(llvm::Triple::ArchType Arch,
                                                   QualType QT) {
  switch (Arch) {
  case llvm::Triple::spirv:
    return Intrinsic::spv_wave_product;
  case llvm::Triple::dxil: {
    if (QT->isUnsignedIntegerType())
      return Intrinsic::dx_wave_uproduct;
    return Intrinsic::dx_wave_product;
  }
  default:
    llvm_unreachable("Intrinsic WaveActiveProduct"
                     " not supported by target architecture");
  }
}

static Intrinsic::ID getPrefixCountBitsIntrinsic(llvm::Triple::ArchType Arch) {
  switch (Arch) {
  case llvm::Triple::spirv:
    return Intrinsic::spv_subgroup_prefix_bit_count;
  case llvm::Triple::dxil: {
    return Intrinsic::dx_wave_prefix_bit_count;
  }
  default:
    llvm_unreachable(
        "WavePrefixOp instruction not supported by target architecture");
  }
}

// Return wave prefix sum that corresponds to the QT scalar type
static Intrinsic::ID getWavePrefixSumIntrinsic(llvm::Triple::ArchType Arch,
                                               QualType QT) {
  switch (Arch) {
  case llvm::Triple::spirv:
    return Intrinsic::spv_wave_prefix_sum;
  case llvm::Triple::dxil: {
    if (QT->isUnsignedIntegerType())
      return Intrinsic::dx_wave_prefix_usum;
    return Intrinsic::dx_wave_prefix_sum;
  }
  default:
    llvm_unreachable("Intrinsic WavePrefixSum"
                     " not supported by target architecture");
  }
}

// Return wave prefix product that corresponds to the QT scalar type
static Intrinsic::ID getWavePrefixProductIntrinsic(llvm::Triple::ArchType Arch,
                                                   QualType QT) {
  switch (Arch) {
  case llvm::Triple::spirv:
    return Intrinsic::spv_wave_prefix_product;
  case llvm::Triple::dxil: {
    if (QT->isUnsignedIntegerType())
      return Intrinsic::dx_wave_prefix_uproduct;
    return Intrinsic::dx_wave_prefix_product;
  }
  default:
    llvm_unreachable("Intrinsic WavePrefixProduct"
                     " not supported by target architecture");
  }
}

// Returns the mangled name for a builtin function that the SPIR-V backend
// will expand into a spec Constant.
static std::string getSpecConstantFunctionName(clang::QualType SpecConstantType,
                                               ASTContext &Context) {
  // The parameter types for our conceptual intrinsic function.
  QualType ClangParamTypes[] = {Context.IntTy, SpecConstantType};

  // Create a temporary FunctionDecl for the builtin fuction. It won't be
  // added to the AST.
  FunctionProtoType::ExtProtoInfo EPI;
  QualType FnType =
      Context.getFunctionType(SpecConstantType, ClangParamTypes, EPI);
  DeclarationName FuncName = &Context.Idents.get("__spirv_SpecConstant");
  FunctionDecl *FnDeclForMangling = FunctionDecl::Create(
      Context, Context.getTranslationUnitDecl(), SourceLocation(),
      SourceLocation(), FuncName, FnType, /*TSI=*/nullptr, SC_Extern);

  // Attach the created parameter declarations to the function declaration.
  SmallVector<ParmVarDecl *, 2> ParamDecls;
  for (QualType ParamType : ClangParamTypes) {
    ParmVarDecl *PD = ParmVarDecl::Create(
        Context, FnDeclForMangling, SourceLocation(), SourceLocation(),
        /*IdentifierInfo*/ nullptr, ParamType, /*TSI*/ nullptr, SC_None,
        /*DefaultArg*/ nullptr);
    ParamDecls.push_back(PD);
  }
  FnDeclForMangling->setParams(ParamDecls);

  // Get the mangled name.
  std::string Name;
  llvm::raw_string_ostream MangledNameStream(Name);
  std::unique_ptr<MangleContext> Mangler(Context.createMangleContext());
  Mangler->mangleName(FnDeclForMangling, MangledNameStream);
  MangledNameStream.flush();

  return Name;
}

static const HLSLAttributedResourceType *
getHandleAttributedType(QualType HandleQT) {
  if (const auto *RT = HandleQT->getAs<HLSLAttributedResourceType>())
    return RT;
  // If the expr is a texture/sampler record (or similar), peel to __handle.
  if (const HLSLAttributedResourceType *RT =
          HLSLAttributedResourceType::findHandleTypeOnResource(
              HandleQT.getTypePtr()))
    return RT;
  llvm_unreachable("attributed handle type not found");
}

static const HLSLAttributedResourceType *
getRequiredHandleType(const CallExpr *E, unsigned ArgNo) {
  return getHandleAttributedType(E->getArg(ArgNo)->getType());
}

static const FieldDecl *getResourceHandleField(QualType ResourceTy) {
  const CXXRecordDecl *ResourceDecl = ResourceTy->getAsCXXRecordDecl();
  assert(ResourceDecl && "resource must be a record type");

  IdentifierInfo &II = ResourceDecl->getASTContext().Idents.get("__handle");
  for (const Decl *D : ResourceDecl->lookup(&II))
    if (const auto *Field = dyn_cast<FieldDecl>(D))
      return Field;

  llvm_unreachable("resource handle field not found");
}

static llvm::Type *getOffsetType(CodeGenModule &CGM,
                                 const HLSLAttributedResourceType *RT) {
  const auto &Attrs = RT->getAttrs();
  unsigned OffsetSize =
      clang::hlsl::getResourceDimensions(Attrs.ResourceDimension);
  llvm::Type *Int32Ty = CGM.Int32Ty;
  if (OffsetSize == 1)
    return Int32Ty;
  return llvm::FixedVectorType::get(Int32Ty, OffsetSize);
}

static Value *emitHlslOffset(CodeGenFunction &CGF, const CallExpr *E,
                             unsigned OffsetArgIndex, llvm::Type *OffsetTy) {
  if (E->getNumArgs() > OffsetArgIndex)
    return CGF.EmitScalarExpr(E->getArg(OffsetArgIndex));

  return llvm::Constant::getNullValue(OffsetTy);
}

static Value *emitHlslSampleOffset(CodeGenFunction &CGF, const CallExpr *E,
                                   const HLSLAttributedResourceType *RT,
                                   unsigned OffsetArgIndex) {
  llvm::Type *OffsetTy = getOffsetType(CGF.CGM, RT);
  if (!clang::hlsl::hasResourceOffset(RT->getAttrs().ResourceDimension))
    return llvm::Constant::getNullValue(OffsetTy);
  return emitHlslOffset(CGF, E, OffsetArgIndex, OffsetTy);
}

static unsigned getHlslClampArgIndex(const HLSLAttributedResourceType *RT,
                                     unsigned OffsetArgIndex) {
  return clang::hlsl::hasResourceOffset(RT->getAttrs().ResourceDimension)
             ? OffsetArgIndex + 1
             : OffsetArgIndex;
}

static Value *emitGetDimensions(CodeGenFunction &CGF, const CallExpr *E,
                                unsigned IntrinsicID, unsigned NumRetComps,
                                bool HasLod) {
  Value *Handle = CGF.EmitScalarExpr(E->getArg(0));

  SmallVector<Value *> Args{Handle};
  if (HasLod)
    Args.push_back(CGF.EmitScalarExpr(E->getArg(1)));

  Value *DimValue =
      CGF.Builder.CreateIntrinsic(IntrinsicID, {Handle->getType()}, Args);

  Value *LastStore = nullptr;
  unsigned ArgIndex = HasLod ? 2 : 1;
  for (unsigned i = 0; i < NumRetComps; ++i) {
    const Expr *Arg = E->getArg(ArgIndex++);
    LValue DimOut = CGF.EmitLValue(Arg);
    Value *Elem = DimValue;
    if (NumRetComps > 1)
      Elem = CGF.Builder.CreateExtractElement(DimValue, i);

    // Handle float casting if needed
    if (Arg->getType()->isFloatingType())
      Elem = CGF.Builder.CreateUIToFP(
          Elem, llvm::Type::getFloatTy(CGF.getLLVMContext()));

    LastStore = CGF.Builder.CreateStore(Elem, DimOut.getAddress());
  }
  return LastStore;
}

static llvm::Type *getAggregateType(llvm::Type *ScalarTy, QualType ArgTy) {
  if (auto *MatTy = ArgTy->getAs<ConstantMatrixType>())
    return llvm::VectorType::get(
        ScalarTy, ElementCount::getFixed(MatTy->getNumElementsFlattened()));
  if (auto *VecTy = ArgTy->getAs<clang::VectorType>())
    return llvm::VectorType::get(
        ScalarTy, ElementCount::getFixed(VecTy->getNumElements()));
  return ScalarTy;
}

static Align getRawBufferAlignment(const DataLayout &DL, llvm::Type *Ty) {
  // HLSL records are packed, so Ty's alignment is potentially bad.
  // Instead use the guarantee that structs are aligned to that of the largest
  // scalar element type (of vectors, arrays, or scalars themselves).
  // Alignment guarantees are relative to the base address of the buffer
  if (auto *ST = dyn_cast<llvm::StructType>(Ty)) {
    Align Alignment(1);
    for (llvm::Type *ElementTy : ST->elements())
      Alignment = std::max(Alignment, getRawBufferAlignment(DL, ElementTy));
    return Alignment;
  }
  if (auto *AT = dyn_cast<llvm::ArrayType>(Ty))
    return getRawBufferAlignment(DL, AT->getElementType());
  return DL.getABITypeAlign(Ty->getScalarType());
}

static Value *emitRawBufferAccess(CodeGenFunction &CGF, llvm::Type *Ty,
                                  Value *Handle, Value *Offset, Align Alignment,
                                  Value *Stored = nullptr) {
  auto &B = CGF.Builder;
  const DataLayout &DL = CGF.CGM.getDataLayout();
  // Split aggregates into loads/stores of their elements
  if (Ty->isAggregateType()) {
    auto *ST = dyn_cast<llvm::StructType>(Ty);
    auto *AT = dyn_cast<llvm::ArrayType>(Ty);
    assert((ST || AT) && "expected a struct or array aggregate");
    unsigned Count = ST ? ST->getNumElements() : AT->getNumElements();
    Value *Result = PoisonValue::get(Ty);
    for (unsigned I = 0; I != Count; ++I) {
      llvm::Type *ElementTy = ST ? ST->getElementType(I) : AT->getElementType();
      uint64_t ByteOffset =
          ST ? DL.getStructLayout(ST)->getElementOffset(I)
             : I * DL.getTypeAllocSize(ElementTy).getFixedValue();
      Value *Element = emitRawBufferAccess(
          CGF, ElementTy, Handle, B.CreateAdd(Offset, B.getInt32(ByteOffset)),
          commonAlignment(Alignment, ByteOffset),
          Stored ? B.CreateExtractValue(Stored, {I}) : nullptr);
      if (!Stored)
        Result = B.CreateInsertValue(Result, Element, {I});
    }
    return Result;
  }
  // For DXIL, split long vectors into 4-element chunks. SPIRV can make
  // this decision later, because untyped pointers + long vectors extensions
  // make this unecessary.
  // TODO, this could be done in backend-independent pass
  if (auto *VT = dyn_cast<llvm::FixedVectorType>(Ty);
      CGF.CGM.getTriple().isDXIL() && VT && VT->getNumElements() > 4) {
    Value *Result = PoisonValue::get(Ty);
    llvm::Type *ScalarTy = VT->getElementType();
    uint64_t Stride = DL.getTypeStoreSize(ScalarTy).getFixedValue();
    for (unsigned I = 0; I < VT->getNumElements(); I += 4) {
      unsigned Count = std::min(4u, VT->getNumElements() - I);
      auto *ChunkTy = llvm::FixedVectorType::get(ScalarTy, Count);
      SmallVector<int, 4> Mask;
      for (unsigned J = 0; J != Count; ++J)
        Mask.push_back(I + J);
      Value *Chunk = emitRawBufferAccess(
          CGF, ChunkTy, Handle, B.CreateAdd(Offset, B.getInt32(I * Stride)),
          commonAlignment(Alignment, I * Stride),
          Stored ? B.CreateShuffleVector(Stored, Mask) : nullptr);
      if (!Stored)
        for (unsigned J = 0; J != Count; ++J)
          Result = B.CreateInsertElement(
              Result, B.CreateExtractElement(Chunk, J), I + J);
    }
    return Result;
  }
  if (CGF.CGM.getTriple().isSPIRV()) {
    if (Stored)
      return CGF.EmitIntrinsicCall(
          Intrinsic::spv_resource_store_rawbuffer, {Handle->getType(), Ty},
          {Handle, Offset, Stored, B.getInt32(Alignment.value())});
    return CGF.EmitIntrinsicCall(
        Intrinsic::spv_resource_load_rawbuffer, {Ty, Handle->getType()},
        {Handle, Offset, B.getInt32(Alignment.value())});
  }
  Value *UnusedOffset = PoisonValue::get(B.getInt32Ty());
  if (Stored)
    return B.CreateIntrinsic(Intrinsic::dx_resource_store_rawbuffer,
                             {Handle->getType(), Ty},
                             {Handle, Offset, UnusedOffset, Stored});
  llvm::Type *ResultTy = llvm::StructType::get(Ty, B.getInt1Ty());
  Value *Loaded =
      B.CreateIntrinsic(ResultTy, Intrinsic::dx_resource_load_rawbuffer,
                        {Handle, Offset, UnusedOffset});
  return B.CreateExtractValue(Loaded, {0});
}

Value *CodeGenFunction::EmitHLSLBuiltinExpr(unsigned BuiltinID,
                                            const CallExpr *E,
                                            ReturnValueSlot ReturnValue) {
  if (!getLangOpts().HLSL)
    return nullptr;

  switch (BuiltinID) {
  case Builtin::BI__builtin_hlsl_adduint64: {
    Value *OpA = EmitScalarExpr(E->getArg(0));
    Value *OpB = EmitScalarExpr(E->getArg(1));
    QualType Arg0Ty = E->getArg(0)->getType();
    uint64_t NumElements = Arg0Ty->castAs<VectorType>()->getNumElements();
    assert(Arg0Ty == E->getArg(1)->getType() &&
           "AddUint64 operand types must match");
    assert(Arg0Ty->hasIntegerRepresentation() &&
           "AddUint64 operands must have an integer representation");
    assert((NumElements == 2 || NumElements == 4) &&
           "AddUint64 operands must have 2 or 4 elements");

    llvm::Value *LowA;
    llvm::Value *HighA;
    llvm::Value *LowB;
    llvm::Value *HighB;

    // Obtain low and high words of inputs A and B
    if (NumElements == 2) {
      LowA = Builder.CreateExtractElement(OpA, (uint64_t)0, "LowA");
      HighA = Builder.CreateExtractElement(OpA, (uint64_t)1, "HighA");
      LowB = Builder.CreateExtractElement(OpB, (uint64_t)0, "LowB");
      HighB = Builder.CreateExtractElement(OpB, (uint64_t)1, "HighB");
    } else {
      LowA = Builder.CreateShuffleVector(OpA, {0, 2}, "LowA");
      HighA = Builder.CreateShuffleVector(OpA, {1, 3}, "HighA");
      LowB = Builder.CreateShuffleVector(OpB, {0, 2}, "LowB");
      HighB = Builder.CreateShuffleVector(OpB, {1, 3}, "HighB");
    }

    // Use an uadd_with_overflow to compute the sum of low words and obtain a
    // carry value
    llvm::Value *Carry;
    llvm::Value *LowSum = EmitOverflowIntrinsic(
        *this, Intrinsic::uadd_with_overflow, LowA, LowB, Carry);
    llvm::Value *ZExtCarry =
        Builder.CreateZExt(Carry, HighA->getType(), "CarryZExt");

    // Sum the high words and the carry
    llvm::Value *HighSum = Builder.CreateAdd(HighA, HighB, "HighSum");
    llvm::Value *HighSumPlusCarry =
        Builder.CreateAdd(HighSum, ZExtCarry, "HighSumPlusCarry");

    if (NumElements == 4) {
      return Builder.CreateShuffleVector(LowSum, HighSumPlusCarry, {0, 2, 1, 3},
                                         "hlsl.AddUint64");
    }

    llvm::Value *Result = PoisonValue::get(OpA->getType());
    Result = Builder.CreateInsertElement(Result, LowSum, (uint64_t)0,
                                         "hlsl.AddUint64.upto0");
    Result = Builder.CreateInsertElement(Result, HighSumPlusCarry, (uint64_t)1,
                                         "hlsl.AddUint64");
    return Result;
  }
  case Builtin::BI__builtin_hlsl_resource_getpointer:
  case Builtin::BI__builtin_hlsl_resource_getpointer_typed: {
    Value *HandleOp = EmitScalarExpr(E->getArg(0));
    bool IsIndexed =
        BuiltinID == Builtin::BI__builtin_hlsl_resource_getpointer_typed ||
        E->getNumArgs() > 1;

    llvm::Type *RetTy = ConvertType(E->getType());
    if (IsIndexed) {
      Value *IndexOp = EmitScalarExpr(E->getArg(1));
      return EmitIntrinsicCall(
          CGM.getHLSLRuntime().getCreateResourceGetPointerIntrinsic(),
          {RetTy, HandleOp->getType(), IndexOp->getType()},
          {HandleOp, IndexOp});
    }

    return EmitIntrinsicCall(
        CGM.getHLSLRuntime().getCreateResourceGetBasePointerIntrinsic(),
        {RetTy, HandleOp->getType()}, {HandleOp});
  }
  case Builtin::BI__builtin_hlsl_transpose_if_memory_is_row_major: {
    const Expr *ValueExpr = E->getArg(0);
    if (hasAggregateEvaluationKind(ValueExpr->getType())) {
      EmitAnyExprToMem(ValueExpr, ReturnValue.getAddress(),
                       ValueExpr->getType().getQualifiers(), /*IsInit=*/true);
      return ReturnValue.getAddress().getBasePointer();
    }

    Value *ValueOp = EmitScalarExpr(ValueExpr);
    const auto *MatTy = ValueExpr->getType()->getAs<ConstantMatrixType>();
    if (!MatTy || !getLangOpts().HLSLSpvUseLegacyBufferMatrixOrder)
      return ValueOp;

    bool IsLoad =
        E->getArg(1)->EvaluateKnownConstInt(getContext()).getBoolValue();
    unsigned Rows = MatTy->getNumRows();
    unsigned Columns = MatTy->getNumColumns();
    llvm::MatrixBuilder MB(Builder);
    return IsLoad ? MB.CreateMatrixTranspose(ValueOp, Columns, Rows)
                  : MB.CreateMatrixTranspose(ValueOp, Rows, Columns);
  }
  case Builtin::BI__builtin_hlsl_resource_sample: {
    Value *HandleOp = EmitScalarExpr(E->getArg(0));
    Value *SamplerOp = EmitScalarExpr(E->getArg(1));
    Value *CoordOp = EmitScalarExpr(E->getArg(2));
    const HLSLAttributedResourceType *RT = getRequiredHandleType(E, 0);

    SmallVector<Value *, 4> Args;
    Args.push_back(HandleOp);
    Args.push_back(SamplerOp);
    Args.push_back(CoordOp);
    constexpr unsigned OffsetIdx = 3;
    Args.push_back(emitHlslSampleOffset(*this, E, RT, OffsetIdx));

    llvm::Type *RetTy = ConvertType(E->getType());
    const unsigned ClampIdx = getHlslClampArgIndex(RT, OffsetIdx);
    if (E->getNumArgs() <= ClampIdx)
      return EmitIntrinsicCall(CGM.getHLSLRuntime().getSampleIntrinsic(), Args,
                               RetTy);

    Args.push_back(EmitScalarExpr(E->getArg(ClampIdx)));
    return EmitIntrinsicCall(CGM.getHLSLRuntime().getSampleClampIntrinsic(),
                             Args, RetTy);
  }
  case Builtin::BI__builtin_hlsl_resource_sample_bias: {
    Value *HandleOp = EmitScalarExpr(E->getArg(0));
    Value *SamplerOp = EmitScalarExpr(E->getArg(1));
    Value *CoordOp = EmitScalarExpr(E->getArg(2));
    Value *BiasOp = EmitScalarExpr(E->getArg(3));
    const HLSLAttributedResourceType *RT = getRequiredHandleType(E, 0);

    SmallVector<Value *, 6> Args; // Max 6 arguments for SampleBias
    Args.push_back(HandleOp);
    Args.push_back(SamplerOp);
    Args.push_back(CoordOp);
    Args.push_back(BiasOp);
    constexpr unsigned OffsetIdx = 4;
    Args.push_back(emitHlslSampleOffset(*this, E, RT, OffsetIdx));

    llvm::Type *RetTy = ConvertType(E->getType());
    const unsigned ClampIdx = getHlslClampArgIndex(RT, OffsetIdx);
    if (E->getNumArgs() <= ClampIdx)
      return EmitIntrinsicCall(CGM.getHLSLRuntime().getSampleBiasIntrinsic(),
                               Args, RetTy);

    Args.push_back(EmitScalarExpr(E->getArg(ClampIdx)));
    return EmitIntrinsicCall(CGM.getHLSLRuntime().getSampleBiasClampIntrinsic(),
                             Args, RetTy);
  }
  case Builtin::BI__builtin_hlsl_resource_sample_grad: {
    Value *HandleOp = EmitScalarExpr(E->getArg(0));
    Value *SamplerOp = EmitScalarExpr(E->getArg(1));
    Value *CoordOp = EmitScalarExpr(E->getArg(2));
    Value *DDXOp = EmitScalarExpr(E->getArg(3));
    Value *DDYOp = EmitScalarExpr(E->getArg(4));
    const HLSLAttributedResourceType *RT = getRequiredHandleType(E, 0);

    SmallVector<Value *, 7> Args;
    Args.push_back(HandleOp);
    Args.push_back(SamplerOp);
    Args.push_back(CoordOp);
    Args.push_back(DDXOp);
    Args.push_back(DDYOp);
    constexpr unsigned OffsetIdx = 5;
    Args.push_back(emitHlslSampleOffset(*this, E, RT, OffsetIdx));

    llvm::Type *RetTy = ConvertType(E->getType());

    const unsigned ClampIdx = getHlslClampArgIndex(RT, OffsetIdx);
    if (E->getNumArgs() <= ClampIdx)
      return Builder.CreateIntrinsic(
          RetTy, CGM.getHLSLRuntime().getSampleGradIntrinsic(), Args);

    Args.push_back(EmitScalarExpr(E->getArg(ClampIdx)));
    return Builder.CreateIntrinsic(
        RetTy, CGM.getHLSLRuntime().getSampleGradClampIntrinsic(), Args);
  }
  case Builtin::BI__builtin_hlsl_resource_sample_level: {
    Value *HandleOp = EmitScalarExpr(E->getArg(0));
    Value *SamplerOp = EmitScalarExpr(E->getArg(1));
    Value *CoordOp = EmitScalarExpr(E->getArg(2));
    Value *LODOp = EmitScalarExpr(E->getArg(3));
    const HLSLAttributedResourceType *RT = getRequiredHandleType(E, 0);

    SmallVector<Value *, 5> Args; // Max 5 arguments for SampleLevel
    Args.push_back(HandleOp);
    Args.push_back(SamplerOp);
    Args.push_back(CoordOp);
    Args.push_back(LODOp);
    constexpr unsigned OffsetIdx = 4;
    Args.push_back(emitHlslSampleOffset(*this, E, RT, OffsetIdx));

    llvm::Type *RetTy = ConvertType(E->getType());
    return Builder.CreateIntrinsic(
        RetTy, CGM.getHLSLRuntime().getSampleLevelIntrinsic(), Args);
  }
  case Builtin::BI__builtin_hlsl_resource_load_level: {
    Value *HandleOp = EmitScalarExpr(E->getArg(0));
    Value *CoordLODOp = EmitScalarExpr(E->getArg(1));
    const HLSLAttributedResourceType *RT = getRequiredHandleType(E, 0);

    const auto &Attrs = RT->getAttrs();

    Value *CoordOp = nullptr;
    Value *LODOp = nullptr;
    if (Attrs.ResourceClass == llvm::dxil::ResourceClass::UAV) {
      // A UAV descriptor binds a single mip slice, so a RWTexture location is
      // all coordinate and there is no mip level to select.
      CoordOp = CoordLODOp;
      LODOp = llvm::PoisonValue::get(Int32Ty);
    } else {
      // Split CoordLOD into Coord and LOD. 1D resources use a scalar
      // coordinate rather than a 1-element vector.
      unsigned CoordSize =
          clang::hlsl::getResourceDimensions(Attrs.ResourceDimension) +
          (Attrs.IsArray ? 1 : 0);
      assert(cast<llvm::FixedVectorType>(CoordLODOp->getType())
                     ->getNumElements() == CoordSize + 1 &&
             "CoordLOD must have one element per coordinate, plus the level");

      if (CoordSize == 1) {
        CoordOp = Builder.CreateExtractElement(CoordLODOp, uint64_t(0),
                                               "hlsl.load.coord");
      } else {
        SmallVector<int, 4> Mask;
        for (unsigned I = 0; I < CoordSize; ++I)
          Mask.push_back(I);
        CoordOp =
            Builder.CreateShuffleVector(CoordLODOp, Mask, "hlsl.load.coord");
      }
      LODOp =
          Builder.CreateExtractElement(CoordLODOp, CoordSize, "hlsl.load.lod");
    }

    SmallVector<Value *, 4> Args;
    Args.push_back(HandleOp);
    Args.push_back(CoordOp);
    Args.push_back(LODOp);
    Args.push_back(emitHlslOffset(*this, E, 2, getOffsetType(CGM, RT)));

    llvm::Type *RetTy = ConvertType(E->getType());
    return Builder.CreateIntrinsic(
        RetTy, CGM.getHLSLRuntime().getLoadLevelIntrinsic(), Args);
  }
  case Builtin::BI__builtin_hlsl_resource_load_ms: {
    Value *HandleOp = EmitScalarExpr(E->getArg(0));
    Value *CoordOp = EmitScalarExpr(E->getArg(1));
    Value *SampleOp = EmitScalarExpr(E->getArg(2));
    const HLSLAttributedResourceType *RT = getRequiredHandleType(E, 0);

    SmallVector<Value *, 4> Args;
    Args.push_back(HandleOp);
    Args.push_back(CoordOp);
    Args.push_back(SampleOp);
    Args.push_back(emitHlslOffset(*this, E, 3, getOffsetType(CGM, RT)));

    llvm::Type *RetTy = ConvertType(E->getType());
    return Builder.CreateIntrinsic(
        RetTy, CGM.getHLSLRuntime().getLoadMSIntrinsic(), Args);
  }
  case Builtin::BI__builtin_hlsl_resource_sample_cmp: {
    Value *HandleOp = EmitScalarExpr(E->getArg(0));
    Value *SamplerOp = EmitScalarExpr(E->getArg(1));
    Value *CoordOp = EmitScalarExpr(E->getArg(2));
    Value *CmpOp = EmitScalarExpr(E->getArg(3));
    const HLSLAttributedResourceType *RT = getRequiredHandleType(E, 0);

    SmallVector<Value *, 6> Args; // Max 6 arguments for SampleCmp
    Args.push_back(HandleOp);
    Args.push_back(SamplerOp);
    Args.push_back(CoordOp);
    Args.push_back(CmpOp);
    constexpr unsigned OffsetIdx = 4;
    Args.push_back(emitHlslSampleOffset(*this, E, RT, OffsetIdx));

    llvm::Type *RetTy = ConvertType(E->getType());
    const unsigned ClampIdx = getHlslClampArgIndex(RT, OffsetIdx);
    if (E->getNumArgs() <= ClampIdx)
      return Builder.CreateIntrinsic(
          RetTy, CGM.getHLSLRuntime().getSampleCmpIntrinsic(), Args);

    Args.push_back(EmitScalarExpr(E->getArg(ClampIdx)));
    return Builder.CreateIntrinsic(
        RetTy, CGM.getHLSLRuntime().getSampleCmpClampIntrinsic(), Args);
  }
  case Builtin::BI__builtin_hlsl_resource_sample_cmp_level_zero: {
    Value *HandleOp = EmitScalarExpr(E->getArg(0));
    Value *SamplerOp = EmitScalarExpr(E->getArg(1));
    Value *CoordOp = EmitScalarExpr(E->getArg(2));
    Value *CmpOp = EmitScalarExpr(E->getArg(3));
    const HLSLAttributedResourceType *RT = getRequiredHandleType(E, 0);

    SmallVector<Value *, 5> Args;
    Args.push_back(HandleOp);
    Args.push_back(SamplerOp);
    Args.push_back(CoordOp);
    Args.push_back(CmpOp);
    constexpr unsigned OffsetIdx = 4;
    Args.push_back(emitHlslSampleOffset(*this, E, RT, OffsetIdx));

    llvm::Type *RetTy = ConvertType(E->getType());
    return Builder.CreateIntrinsic(
        RetTy, CGM.getHLSLRuntime().getSampleCmpLevelZeroIntrinsic(), Args);
  }
  case Builtin::BI__builtin_hlsl_resource_calculate_lod: {
    Value *HandleOp = EmitScalarExpr(E->getArg(0));
    Value *SamplerOp = EmitScalarExpr(E->getArg(1));
    Value *CoordOp = EmitScalarExpr(E->getArg(2));

    return EmitIntrinsicCall(CGM.getHLSLRuntime().getCalculateLodIntrinsic(),
                             {HandleOp, SamplerOp, CoordOp},
                             ConvertType(E->getType()));
  }
  case Builtin::BI__builtin_hlsl_resource_calculate_lod_unclamped: {
    Value *HandleOp = EmitScalarExpr(E->getArg(0));
    Value *SamplerOp = EmitScalarExpr(E->getArg(1));
    Value *CoordOp = EmitScalarExpr(E->getArg(2));

    return EmitIntrinsicCall(
        CGM.getHLSLRuntime().getCalculateLodUnclampedIntrinsic(),
        {HandleOp, SamplerOp, CoordOp}, ConvertType(E->getType()));
  }
  case Builtin::BI__builtin_hlsl_resource_gather: {
    Value *HandleOp = EmitScalarExpr(E->getArg(0));
    Value *SamplerOp = EmitScalarExpr(E->getArg(1));
    Value *CoordOp = EmitScalarExpr(E->getArg(2));
    Value *ComponentOp = EmitScalarExpr(E->getArg(3));
    const HLSLAttributedResourceType *RT = getRequiredHandleType(E, 0);

    SmallVector<Value *, 5> Args;
    Args.push_back(HandleOp);
    Args.push_back(SamplerOp);
    Args.push_back(CoordOp);
    Args.push_back(ComponentOp);
    Args.push_back(emitHlslOffset(*this, E, 4, getOffsetType(CGM, RT)));

    llvm::Type *RetTy = ConvertType(E->getType());
    return Builder.CreateIntrinsic(
        RetTy, CGM.getHLSLRuntime().getGatherIntrinsic(), Args);
  }
  case Builtin::BI__builtin_hlsl_resource_gather_cmp: {
    Value *HandleOp = EmitScalarExpr(E->getArg(0));
    Value *SamplerOp = EmitScalarExpr(E->getArg(1));
    Value *CoordOp = EmitScalarExpr(E->getArg(2));
    Value *CompareOp = EmitScalarExpr(E->getArg(3));

    SmallVector<Value *, 6> Args;
    Args.push_back(HandleOp);
    Args.push_back(SamplerOp);
    Args.push_back(CoordOp);
    Args.push_back(CompareOp);

    if (CGM.getTarget().getTriple().isDXIL()) {
      Value *ComponentOp = EmitScalarExpr(E->getArg(4));
      Args.push_back(ComponentOp);
    }

    const HLSLAttributedResourceType *RT = getRequiredHandleType(E, 0);
    Args.push_back(emitHlslOffset(*this, E, 5, getOffsetType(CGM, RT)));

    llvm::Type *RetTy = ConvertType(E->getType());
    return Builder.CreateIntrinsic(
        RetTy, CGM.getHLSLRuntime().getGatherCmpIntrinsic(), Args);
  }
  case Builtin::BI__builtin_hlsl_resource_load_with_status:
  case Builtin::BI__builtin_hlsl_resource_load_with_status_typed: {
    Value *HandleOp = EmitScalarExpr(E->getArg(0));
    Value *IndexOp = EmitScalarExpr(E->getArg(1));

    // Get the *address* of the status argument to write to it by reference
    LValue StatusLVal = EmitLValue(E->getArg(2));
    Address StatusAddr = StatusLVal.getAddress();

    QualType HandleTy = E->getArg(0)->getType();
    const HLSLAttributedResourceType *RT =
        HandleTy->getAs<HLSLAttributedResourceType>();
    assert(CGM.getTarget().getTriple().getArch() == llvm::Triple::dxil &&
           "Only DXIL currently implements load with status");

    Intrinsic::ID IntrID = RT->getAttrs().RawBuffer
                               ? llvm::Intrinsic::dx_resource_load_rawbuffer
                               : llvm::Intrinsic::dx_resource_load_typedbuffer;

    llvm::Type *DataTy = ConvertType(E->getType());
    llvm::Type *RetTy = llvm::StructType::get(Builder.getContext(),
                                              {DataTy, Builder.getInt1Ty()});

    SmallVector<Value *, 3> Args;
    Args.push_back(HandleOp);
    Args.push_back(IndexOp);

    if (RT->isRaw()) {
      Value *Offset = Builder.getInt32(0);
      // The offset parameter needs to be poison for ByteAddressBuffer
      if (!RT->isStructured())
        Offset = llvm::PoisonValue::get(Builder.getInt32Ty());
      Args.push_back(Offset);
    }

    // The load intrinsics give us a (T value, i1 status) pair -
    // shepherd these into the return value and out reference respectively.
    Value *ResRet =
        Builder.CreateIntrinsic(RetTy, IntrID, Args, {}, "ld.struct");
    Value *LoadedValue = Builder.CreateExtractValue(ResRet, {0}, "ld.value");
    Value *StatusBit = Builder.CreateExtractValue(ResRet, {1}, "ld.status");
    Value *ExtendedStatus =
        Builder.CreateZExt(StatusBit, Builder.getInt32Ty(), "ld.status.ext");
    Builder.CreateStore(ExtendedStatus, StatusAddr);

    return LoadedValue;
  }
  case Builtin::BI__builtin_hlsl_resource_uninitializedhandle: {
    llvm::Type *HandleTy = CGM.getTypes().ConvertType(E->getType());
    return llvm::PoisonValue::get(HandleTy);
  }
  case Builtin::BI__builtin_hlsl_resource_handlefrombinding: {
    llvm::Type *HandleTy = CGM.getTypes().ConvertType(E->getType());
    Value *RegisterOp = EmitScalarExpr(E->getArg(1));
    Value *SpaceOp = EmitScalarExpr(E->getArg(2));
    Value *RangeOp = EmitScalarExpr(E->getArg(3));
    Value *IndexOp = EmitScalarExpr(E->getArg(4));
    Value *Name = EmitScalarExpr(E->getArg(5));
    llvm::Intrinsic::ID IntrinsicID =
        CGM.getHLSLRuntime().getCreateHandleFromBindingIntrinsic();
    SmallVector<Value *> Args{SpaceOp, RegisterOp, RangeOp, IndexOp, Name};
    return Builder.CreateIntrinsic(HandleTy, IntrinsicID, Args);
  }
  case Builtin::BI__builtin_hlsl_resource_handlefromimplicitbinding: {
    llvm::Type *HandleTy = CGM.getTypes().ConvertType(E->getType());
    Value *OrderID = EmitScalarExpr(E->getArg(1));
    Value *SpaceOp = EmitScalarExpr(E->getArg(2));
    Value *RangeOp = EmitScalarExpr(E->getArg(3));
    Value *IndexOp = EmitScalarExpr(E->getArg(4));
    Value *Name = EmitScalarExpr(E->getArg(5));
    llvm::Intrinsic::ID IntrinsicID =
        CGM.getHLSLRuntime().getCreateHandleFromImplicitBindingIntrinsic();
    SmallVector<Value *> Args{OrderID, SpaceOp, RangeOp, IndexOp, Name};
    return Builder.CreateIntrinsic(HandleTy, IntrinsicID, Args);
  }
  case Builtin::BI__builtin_hlsl_resource_counterhandlefromimplicitbinding: {
    Value *MainHandle = EmitScalarExpr(E->getArg(0));
    if (!CGM.getTriple().isSPIRV())
      return MainHandle;

    llvm::Type *HandleTy = CGM.getTypes().ConvertType(E->getType());
    Value *OrderID = EmitScalarExpr(E->getArg(1));
    Value *SpaceOp = EmitScalarExpr(E->getArg(2));
    llvm::Intrinsic::ID IntrinsicID =
        llvm::Intrinsic::spv_resource_counterhandlefromimplicitbinding;
    SmallVector<Value *> Args{MainHandle, OrderID, SpaceOp};
    return EmitIntrinsicCall(IntrinsicID, {HandleTy, MainHandle->getType()},
                             Args);
  }
  case Builtin::BI__builtin_hlsl_resource_handlefromheap: {
    llvm::Type *HandleTy = CGM.getTypes().ConvertType(E->getType());
    Value *IndexOp = EmitScalarExpr(E->getArg(1));
    llvm::Intrinsic::ID IntrinsicID =
        CGM.getHLSLRuntime().getCreateHandleFromHeapIntrinsic();
    return Builder.CreateIntrinsic(HandleTy, IntrinsicID, {IndexOp});
  }
  case Builtin::BI__builtin_hlsl_resource_counterhandlefromheap: {
    Value *MainHandle = EmitScalarExpr(E->getArg(0));
    if (!CGM.getTriple().isSPIRV())
      return MainHandle;

    llvm::Type *HandleTy = CGM.getTypes().ConvertType(E->getType());
    llvm::Intrinsic::ID IntrinsicID =
        llvm::Intrinsic::spv_resource_counterhandlefromheap;
    return EmitIntrinsicCall(IntrinsicID, {HandleTy, MainHandle->getType()},
                             {MainHandle});
  }

  case Builtin::BI__builtin_hlsl_resource_nonuniformindex: {
    Value *IndexOp = EmitScalarExpr(E->getArg(0));
    llvm::Type *RetTy = ConvertType(E->getType());
    return Builder.CreateIntrinsic(
        RetTy, CGM.getHLSLRuntime().getNonUniformResourceIndexIntrinsic(),
        ArrayRef<Value *>{IndexOp});
  }
  case Builtin::BI__builtin_hlsl_resource_getdimensions_x:
  case Builtin::BI__builtin_hlsl_resource_getdimensions_x_float:
    return emitGetDimensions(*this, E,
                             CGM.getHLSLRuntime().getGetDimensionsXIntrinsic(),
                             1, /*HasLod=*/false);
  case Builtin::BI__builtin_hlsl_resource_getdimensions_xy:
  case Builtin::BI__builtin_hlsl_resource_getdimensions_xy_float:
    return emitGetDimensions(*this, E,
                             CGM.getHLSLRuntime().getGetDimensionsXYIntrinsic(),
                             2, /*HasLod=*/false);
  case Builtin::BI__builtin_hlsl_resource_getdimensions_levels_xy:
  case Builtin::BI__builtin_hlsl_resource_getdimensions_levels_xy_float:
    return emitGetDimensions(
        *this, E, CGM.getHLSLRuntime().getGetDimensionsLevelsXYIntrinsic(), 3,
        /*HasLod=*/true);
  case Builtin::BI__builtin_hlsl_resource_getstride: {
    LValue Stride = EmitLValue(E->getArg(1));
    return emitBufferStride(this, E->getArg(0), Stride);
  }
  case Builtin::BI__builtin_hlsl_and: {
    Value *Op0 = EmitScalarExpr(E->getArg(0));
    Value *Op1 = EmitScalarExpr(E->getArg(1));
    return Builder.CreateAnd(Op0, Op1, "hlsl.and");
  }
  case Builtin::BI__builtin_hlsl_or: {
    Value *Op0 = EmitScalarExpr(E->getArg(0));
    Value *Op1 = EmitScalarExpr(E->getArg(1));
    return Builder.CreateOr(Op0, Op1, "hlsl.or");
  }
  case Builtin::BI__builtin_hlsl_asdouble:
    return handleAsDoubleBuiltin(*this, E);
  case Builtin::BI__builtin_hlsl_elementwise_clamp: {
    Value *OpX = EmitScalarExpr(E->getArg(0));
    Value *OpMin = EmitScalarExpr(E->getArg(1));
    Value *OpMax = EmitScalarExpr(E->getArg(2));

    QualType Ty = E->getArg(0)->getType();
    if (auto *VecTy = Ty->getAs<VectorType>())
      Ty = VecTy->getElementType();
    else if (auto *MatTy = Ty->getAs<ConstantMatrixType>())
      Ty = MatTy->getElementType();

    Intrinsic::ID Intr;
    if (Ty->isFloatingType()) {
      Intr = CGM.getHLSLRuntime().getNClampIntrinsic();
    } else if (Ty->isUnsignedIntegerType()) {
      Intr = CGM.getHLSLRuntime().getUClampIntrinsic();
    } else {
      assert(Ty->isSignedIntegerType());
      Intr = CGM.getHLSLRuntime().getSClampIntrinsic();
    }
    return Builder.CreateIntrinsic(
        /*ReturnType=*/OpX->getType(), Intr,
        ArrayRef<Value *>{OpX, OpMin, OpMax}, nullptr, "hlsl.clamp");
  }
  case Builtin::BI__builtin_hlsl_dot: {
    Value *Op0 = EmitScalarExpr(E->getArg(0));
    Value *Op1 = EmitScalarExpr(E->getArg(1));
    llvm::Type *T0 = Op0->getType();
    llvm::Type *T1 = Op1->getType();

    // If the arguments are scalars, just emit a multiply
    if (!T0->isVectorTy() && !T1->isVectorTy()) {
      if (T0->isFloatingPointTy())
        return Builder.CreateFMul(Op0, Op1, "hlsl.dot");

      if (T0->isIntegerTy())
        return Builder.CreateMul(Op0, Op1, "hlsl.dot");

      llvm_unreachable(
          "Scalar dot product is only supported on ints and floats.");
    }
    // For vectors, validate types and emit the appropriate intrinsic
    assert(CGM.getContext().hasSameUnqualifiedType(E->getArg(0)->getType(),
                                                   E->getArg(1)->getType()) &&
           "Dot product operands must have the same type.");

    auto *VecTy0 = E->getArg(0)->getType()->castAs<VectorType>();
    assert(VecTy0 && "Dot product argument must be a vector.");

    return Builder.CreateIntrinsic(
        /*ReturnType=*/T0->getScalarType(),
        getDotProductIntrinsic(CGM.getHLSLRuntime(), VecTy0->getElementType()),
        ArrayRef<Value *>{Op0, Op1}, nullptr, "hlsl.dot");
  }
  case Builtin::BI__builtin_hlsl_dot4add_i8packed: {
    Value *X = EmitScalarExpr(E->getArg(0));
    Value *Y = EmitScalarExpr(E->getArg(1));
    Value *Acc = EmitScalarExpr(E->getArg(2));

    Intrinsic::ID ID = CGM.getHLSLRuntime().getDot4AddI8PackedIntrinsic();
    // Note that the argument order disagrees between the builtin and the
    // intrinsic here.
    return Builder.CreateIntrinsic(
        /*ReturnType=*/Acc->getType(), ID, ArrayRef<Value *>{Acc, X, Y},
        nullptr, "hlsl.dot4add.i8packed");
  }
  case Builtin::BI__builtin_hlsl_dot4add_u8packed: {
    Value *X = EmitScalarExpr(E->getArg(0));
    Value *Y = EmitScalarExpr(E->getArg(1));
    Value *Acc = EmitScalarExpr(E->getArg(2));

    Intrinsic::ID ID = CGM.getHLSLRuntime().getDot4AddU8PackedIntrinsic();
    // Note that the argument order disagrees between the builtin and the
    // intrinsic here.
    return Builder.CreateIntrinsic(
        /*ReturnType=*/Acc->getType(), ID, ArrayRef<Value *>{Acc, X, Y},
        nullptr, "hlsl.dot4add.u8packed");
  }
  case Builtin::BI__builtin_hlsl_elementwise_firstbithigh: {
    Value *X = EmitScalarExpr(E->getArg(0));

    return Builder.CreateIntrinsic(
        /*ReturnType=*/ConvertType(E->getType()),
        getFirstBitHighIntrinsic(CGM.getHLSLRuntime(), E->getArg(0)->getType()),
        ArrayRef<Value *>{X}, nullptr, "hlsl.firstbithigh");
  }
  case Builtin::BI__builtin_hlsl_elementwise_firstbitlow: {
    Value *X = EmitScalarExpr(E->getArg(0));

    return Builder.CreateIntrinsic(
        /*ReturnType=*/ConvertType(E->getType()),
        CGM.getHLSLRuntime().getFirstBitLowIntrinsic(), ArrayRef<Value *>{X},
        nullptr, "hlsl.firstbitlow");
  }
  case Builtin::BI__builtin_hlsl_elementwise_f16tof32: {
    return handleElementwiseF16ToF32(*this, E);
  }
  case Builtin::BI__builtin_hlsl_elementwise_f32tof16: {
    return handleElementwiseF32ToF16(*this, E);
  }
  case Builtin::BI__builtin_hlsl_elementwise_frac: {
    Value *Op0 = EmitScalarExpr(E->getArg(0));
    if (!E->getArg(0)->getType()->hasFloatingRepresentation())
      llvm_unreachable("frac operand must have a float representation");
    return Builder.CreateIntrinsic(
        /*ReturnType=*/Op0->getType(), CGM.getHLSLRuntime().getFracIntrinsic(),
        ArrayRef<Value *>{Op0}, nullptr, "hlsl.frac");
  }
  case Builtin::BI__builtin_hlsl_elementwise_isfinite: {
    Value *Op0 = EmitScalarExpr(E->getArg(0));
    if (!E->getArg(0)->getType()->hasFloatingRepresentation())
      llvm_unreachable("isfinite operand must have a float representation");
    llvm::Type *retType = getAggregateType(
        llvm::Type::getInt1Ty(getLLVMContext()), E->getArg(0)->getType());
    return Builder.CreateIntrinsic(
        retType, CGM.getHLSLRuntime().getIsFiniteIntrinsic(),
        ArrayRef<Value *>{Op0}, nullptr, "hlsl.isfinite");
  }
  case Builtin::BI__builtin_hlsl_elementwise_isinf: {
    Value *Op0 = EmitScalarExpr(E->getArg(0));
    if (!E->getArg(0)->getType()->hasFloatingRepresentation())
      llvm_unreachable("isinf operand must have a float representation");
    llvm::Type *retType = getAggregateType(
        llvm::Type::getInt1Ty(getLLVMContext()), E->getArg(0)->getType());
    return Builder.CreateIntrinsic(
        retType, CGM.getHLSLRuntime().getIsInfIntrinsic(),
        ArrayRef<Value *>{Op0}, nullptr, "hlsl.isinf");
  }
  case Builtin::BI__builtin_hlsl_elementwise_isnan: {
    Value *Op0 = EmitScalarExpr(E->getArg(0));
    if (!E->getArg(0)->getType()->hasFloatingRepresentation())
      llvm_unreachable("isnan operand must have a float representation");
    llvm::Type *retType = getAggregateType(
        llvm::Type::getInt1Ty(getLLVMContext()), E->getArg(0)->getType());
    return Builder.CreateIntrinsic(
        retType, CGM.getHLSLRuntime().getIsNaNIntrinsic(),
        ArrayRef<Value *>{Op0}, nullptr, "hlsl.isnan");
  }
  case Builtin::BI__builtin_hlsl_mad: {
    Value *M = EmitScalarExpr(E->getArg(0));
    Value *A = EmitScalarExpr(E->getArg(1));
    Value *B = EmitScalarExpr(E->getArg(2));
    if (E->getArg(0)->getType()->hasFloatingRepresentation())
      return Builder.CreateIntrinsic(
          /*ReturnType*/ M->getType(), Intrinsic::fmuladd,
          ArrayRef<Value *>{M, A, B}, nullptr, "hlsl.fmad");

    if (E->getArg(0)->getType()->hasSignedIntegerRepresentation()) {
      if (CGM.getTarget().getTriple().getArch() == llvm::Triple::dxil)
        return Builder.CreateIntrinsic(
            /*ReturnType*/ M->getType(), Intrinsic::dx_imad,
            ArrayRef<Value *>{M, A, B}, nullptr, "dx.imad");

      Value *Mul = Builder.CreateNSWMul(M, A);
      return Builder.CreateNSWAdd(Mul, B);
    }
    assert(E->getArg(0)->getType()->hasUnsignedIntegerRepresentation());
    if (CGM.getTarget().getTriple().getArch() == llvm::Triple::dxil)
      return Builder.CreateIntrinsic(
          /*ReturnType=*/M->getType(), Intrinsic::dx_umad,
          ArrayRef<Value *>{M, A, B}, nullptr, "dx.umad");

    Value *Mul = Builder.CreateNUWMul(M, A);
    return Builder.CreateNUWAdd(Mul, B);
  }
  case Builtin::BI__builtin_hlsl_mul: {
    Value *Op0 = EmitScalarExpr(E->getArg(0));
    Value *Op1 = EmitScalarExpr(E->getArg(1));
    QualType QTy0 = E->getArg(0)->getType();
    QualType QTy1 = E->getArg(1)->getType();

    bool IsVec0 = QTy0->isVectorType();
    bool IsVec1 = QTy1->isVectorType();
    bool IsMat0 = QTy0->isConstantMatrixType();
    bool IsMat1 = QTy1->isConstantMatrixType();

    llvm::MatrixBuilder MB(Builder);
    if (IsVec0 && IsMat1) {
      unsigned N = QTy0->castAs<VectorType>()->getNumElements();
      auto *MatTy = QTy1->castAs<ConstantMatrixType>();
      unsigned Cols = MatTy->getNumColumns();
      assert(N == MatTy->getNumRows() &&
             "vector length must match matrix row count");
      return MB.CreateMatrixMultiply(Op0, Op1, 1, N, Cols, "hlsl.mul");
    }
    if (IsMat0 && IsVec1) {
      auto *MatTy = QTy0->castAs<ConstantMatrixType>();
      unsigned Rows = MatTy->getNumRows();
      unsigned Cols = MatTy->getNumColumns();
      assert(QTy1->castAs<VectorType>()->getNumElements() == Cols &&
             "vector length must match matrix column count");
      return MB.CreateMatrixMultiply(Op0, Op1, Rows, Cols, 1, "hlsl.mul");
    }
    assert(IsMat0 && IsMat1);
    auto *MatTy0 = QTy0->castAs<ConstantMatrixType>();
    auto *MatTy1 = QTy1->castAs<ConstantMatrixType>();
    unsigned Rows0 = MatTy0->getNumRows();
    unsigned Cols0 = MatTy0->getNumColumns();
    unsigned Cols1 = MatTy1->getNumColumns();
    assert(Cols0 == MatTy1->getNumRows() &&
           "inner matrix dimensions must match for multiplication");
    return MB.CreateMatrixMultiply(Op0, Op1, Rows0, Cols0, Cols1, "hlsl.mul");
  }
  case Builtin::BI__builtin_hlsl_transpose: {
    Value *Op0 = EmitScalarExpr(E->getArg(0));
    auto *MatTy = E->getArg(0)->getType()->castAs<ConstantMatrixType>();
    unsigned Rows = MatTy->getNumRows();
    unsigned Cols = MatTy->getNumColumns();
    if (auto *Transpose = dyn_cast<CallInst>(Op0);
        Transpose &&
        Transpose->getIntrinsicID() == Intrinsic::matrix_transpose &&
        Transpose->use_empty() &&
        cast<ConstantInt>(Transpose->getArgOperand(1))->getZExtValue() ==
            Cols &&
        cast<ConstantInt>(Transpose->getArgOperand(2))->getZExtValue() ==
            Rows) {
      Value *Result = Transpose->getArgOperand(0);
      Transpose->eraseFromParent();
      return Result;
    }
    llvm::MatrixBuilder MB(Builder);
    return MB.CreateMatrixTranspose(Op0, Rows, Cols);
  }
  case Builtin::BI__builtin_hlsl_elementwise_rcp: {
    Value *Op0 = EmitScalarExpr(E->getArg(0));
    if (!E->getArg(0)->getType()->hasFloatingRepresentation())
      llvm_unreachable("rcp operand must have a float representation");
    llvm::Type *Ty = Op0->getType();
    llvm::Type *EltTy = Ty->getScalarType();
    Constant *One = Ty->isVectorTy()
                        ? ConstantVector::getSplat(
                              ElementCount::getFixed(
                                  cast<FixedVectorType>(Ty)->getNumElements()),
                              ConstantFP::get(EltTy, 1.0))
                        : ConstantFP::get(EltTy, 1.0);
    return Builder.CreateFDiv(One, Op0, "hlsl.rcp");
  }
  case Builtin::BI__builtin_hlsl_elementwise_rsqrt: {
    Value *Op0 = EmitScalarExpr(E->getArg(0));
    if (!E->getArg(0)->getType()->hasFloatingRepresentation())
      llvm_unreachable("rsqrt operand must have a float representation");
    return Builder.CreateIntrinsic(
        /*ReturnType=*/Op0->getType(), CGM.getHLSLRuntime().getRsqrtIntrinsic(),
        ArrayRef<Value *>{Op0}, nullptr, "hlsl.rsqrt");
  }
  case Builtin::BI__builtin_hlsl_elementwise_saturate: {
    Value *Op0 = EmitScalarExpr(E->getArg(0));
    assert(E->getArg(0)->getType()->hasFloatingRepresentation() &&
           "saturate operand must have a float representation");
    return Builder.CreateIntrinsic(
        /*ReturnType=*/Op0->getType(),
        CGM.getHLSLRuntime().getSaturateIntrinsic(), ArrayRef<Value *>{Op0},
        nullptr, "hlsl.saturate");
  }
  case Builtin::BI__builtin_hlsl_wave_prefix_count_bits: {
    Value *Op = EmitScalarExpr(E->getArg(0));
    assert(Op->getType()->isIntegerTy(1) &&
           "WavePrefixBitCount operand must be a boolean type");

    Intrinsic::ID IID =
        getPrefixCountBitsIntrinsic(getTarget().getTriple().getArch());

    return EmitIntrinsicCall(IID, ArrayRef{Op}, "hlsl.wave.prefix.bit.count");
  }
  case Builtin::BI__builtin_hlsl_select: {
    Value *OpCond = EmitScalarExpr(E->getArg(0));
    RValue RValTrue = EmitAnyExpr(E->getArg(1));
    Value *OpTrue =
        RValTrue.isScalar()
            ? RValTrue.getScalarVal()
            : Builder.CreateLoad(RValTrue.getAggregateAddress(), "true_val");
    RValue RValFalse = EmitAnyExpr(E->getArg(2));
    Value *OpFalse =
        RValFalse.isScalar()
            ? RValFalse.getScalarVal()
            : Builder.CreateLoad(RValFalse.getAggregateAddress(), "false_val");

    unsigned NumElements = 0;
    if (auto *VTy = E->getType()->getAs<VectorType>())
      NumElements = VTy->getNumElements();
    else if (auto *MTy = E->getType()->getAs<ConstantMatrixType>())
      NumElements = MTy->getNumElementsFlattened();
    if (NumElements) {
      if (!OpTrue->getType()->isVectorTy())
        OpTrue = Builder.CreateVectorSplat(NumElements, OpTrue, "splat");
      if (!OpFalse->getType()->isVectorTy())
        OpFalse = Builder.CreateVectorSplat(NumElements, OpFalse, "splat");
    }

    Value *SelectVal =
        Builder.CreateSelect(OpCond, OpTrue, OpFalse, "hlsl.select");
    if (!RValTrue.isScalar())
      Builder.CreateStore(SelectVal, ReturnValue.getAddress(),
                          ReturnValue.isVolatile());

    return SelectVal;
  }
  case Builtin::BI__builtin_hlsl_wave_active_all_equal: {
    Value *Op = EmitScalarExpr(E->getArg(0));

    Intrinsic::ID ID = CGM.getHLSLRuntime().getWaveActiveAllEqualIntrinsic();
    return EmitIntrinsicCall(ID, {Op->getType()}, {Op});
  }
  case Builtin::BI__builtin_hlsl_wave_active_all_true: {
    Value *Op = EmitScalarExpr(E->getArg(0));
    assert(Op->getType()->isIntegerTy(1) &&
           "Intrinsic WaveActiveAllTrue operand must be a bool");

    Intrinsic::ID ID = CGM.getHLSLRuntime().getWaveActiveAllTrueIntrinsic();
    return EmitIntrinsicCall(ID, {Op});
  }
  case Builtin::BI__builtin_hlsl_wave_active_any_true: {
    Value *Op = EmitScalarExpr(E->getArg(0));
    assert(Op->getType()->isIntegerTy(1) &&
           "Intrinsic WaveActiveAnyTrue operand must be a bool");

    Intrinsic::ID ID = CGM.getHLSLRuntime().getWaveActiveAnyTrueIntrinsic();
    return EmitIntrinsicCall(ID, {Op});
  }
  case Builtin::BI__builtin_hlsl_wave_active_bit_or: {
    Value *Op = EmitScalarExpr(E->getArg(0));
    assert(E->getArg(0)->getType()->hasUnsignedIntegerRepresentation() &&
           "Intrinsic WaveActiveBitOr operand must have an unsigned integer "
           "representation");

    Intrinsic::ID ID = CGM.getHLSLRuntime().getWaveActiveBitOrIntrinsic();
    return EmitIntrinsicCall(ID, {Op->getType()}, ArrayRef{Op},
                             "hlsl.wave.active.bit.or");
  }
  case Builtin::BI__builtin_hlsl_wave_active_bit_xor: {
    Value *Op = EmitScalarExpr(E->getArg(0));
    assert(E->getArg(0)->getType()->hasUnsignedIntegerRepresentation() &&
           "Intrinsic WaveActiveBitXor operand must have an unsigned integer "
           "representation");

    Intrinsic::ID ID = CGM.getHLSLRuntime().getWaveActiveBitXorIntrinsic();
    return EmitIntrinsicCall(ID, {Op->getType()}, ArrayRef{Op},
                             "hlsl.wave.active.bit.xor");
  }
  case Builtin::BI__builtin_hlsl_wave_active_bit_and: {
    Value *Op = EmitScalarExpr(E->getArg(0));
    assert(E->getArg(0)->getType()->hasUnsignedIntegerRepresentation() &&
           "Intrinsic WaveActiveBitAnd operand must have an unsigned integer "
           "representation");

    Intrinsic::ID ID = CGM.getHLSLRuntime().getWaveActiveBitAndIntrinsic();
    return EmitIntrinsicCall(ID, {Op->getType()}, ArrayRef{Op},
                             "hlsl.wave.active.bit.and");
  }
  case Builtin::BI__builtin_hlsl_interlocked_add: {
    // Emit `atomicrmw` directly for both DXIL and SPIR-V — the backends pick
    // up the raw instruction (DXIL routes it via `dx.resource.atomic.binop`
    // in DXILResourceAccess for resource pointers, SPIR-V lowers via
    // selectAtomicRMW). No intermediate intrinsic.
    return handleInterlockedOp(*this, E, llvm::AtomicRMWInst::Add);
  }
  case Builtin::BI__builtin_hlsl_interlocked_and: {
    return handleInterlockedOp(*this, E, llvm::AtomicRMWInst::And);
  }
  case Builtin::BI__builtin_hlsl_interlocked_compare_exchange:
  case Builtin::BI__builtin_hlsl_interlocked_compare_exchange_float_bitwise:
  case Builtin::BI__builtin_hlsl_interlocked_compare_store:
  case Builtin::BI__builtin_hlsl_interlocked_compare_store_float_bitwise: {
    return handleInterlockedCompareOp(*this, E);
  }
  case Builtin::BI__builtin_hlsl_interlocked_exchange: {
    return handleInterlockedOp(*this, E, llvm::AtomicRMWInst::Xchg);
  }
  case Builtin::BI__builtin_hlsl_interlocked_max: {
    llvm::AtomicRMWInst::BinOp Op =
        E->getArg(0)->getType()->hasSignedIntegerRepresentation()
            ? llvm::AtomicRMWInst::Max
            : llvm::AtomicRMWInst::UMax;
    return handleInterlockedOp(*this, E, Op);
  }
  case Builtin::BI__builtin_hlsl_interlocked_min: {
    llvm::AtomicRMWInst::BinOp Op =
        E->getArg(0)->getType()->hasSignedIntegerRepresentation()
            ? llvm::AtomicRMWInst::Min
            : llvm::AtomicRMWInst::UMin;
    return handleInterlockedOp(*this, E, Op);
  }
  case Builtin::BI__builtin_hlsl_interlocked_or: {
    return handleInterlockedOp(*this, E, llvm::AtomicRMWInst::Or);
  }
  case Builtin::BI__builtin_hlsl_interlocked_xor: {
    return handleInterlockedOp(*this, E, llvm::AtomicRMWInst::Xor);
  }
  case Builtin::BI__builtin_hlsl_wave_active_ballot: {
    [[maybe_unused]] Value *Op = EmitScalarExpr(E->getArg(0));
    assert(Op->getType()->isIntegerTy(1) &&
           "Intrinsic WaveActiveBallot operand must be a bool");

    return handleHlslWaveActiveBallot(*this, E);
  }
  case Builtin::BI__builtin_hlsl_wave_active_count_bits: {
    Value *OpExpr = EmitScalarExpr(E->getArg(0));
    Intrinsic::ID ID = CGM.getHLSLRuntime().getWaveActiveCountBitsIntrinsic();
    return EmitIntrinsicCall(ID, ArrayRef{OpExpr});
  }
  case Builtin::BI__builtin_hlsl_wave_active_sum: {
    // Due to the use of variadic arguments, explicitly retrieve argument
    Value *OpExpr = EmitScalarExpr(E->getArg(0));
    Intrinsic::ID IID = getWaveActiveSumIntrinsic(
        getTarget().getTriple().getArch(), E->getArg(0)->getType());

    return EmitIntrinsicCall(IID, {OpExpr->getType()}, ArrayRef{OpExpr},
                             "hlsl.wave.active.sum");
  }
  case Builtin::BI__builtin_hlsl_wave_active_product: {
    // Due to the use of variadic arguments, explicitly retrieve argument
    Value *OpExpr = EmitScalarExpr(E->getArg(0));
    Intrinsic::ID IID = getWaveActiveProductIntrinsic(
        getTarget().getTriple().getArch(), E->getArg(0)->getType());

    return EmitIntrinsicCall(IID, {OpExpr->getType()}, ArrayRef{OpExpr},
                             "hlsl.wave.active.product");
  }
  case Builtin::BI__builtin_hlsl_wave_active_max: {
    // Due to the use of variadic arguments, explicitly retrieve argument
    Value *OpExpr = EmitScalarExpr(E->getArg(0));
    QualType QT = E->getArg(0)->getType();
    Intrinsic::ID IID;
    if (QT->isUnsignedIntegerType())
      IID = CGM.getHLSLRuntime().getWaveActiveUMaxIntrinsic();
    else
      IID = CGM.getHLSLRuntime().getWaveActiveMaxIntrinsic();

    return EmitIntrinsicCall(IID, {OpExpr->getType()}, ArrayRef{OpExpr},
                             "hlsl.wave.active.max");
  }
  case Builtin::BI__builtin_hlsl_wave_active_min: {
    // Due to the use of variadic arguments, explicitly retrieve argument
    Value *OpExpr = EmitScalarExpr(E->getArg(0));
    QualType QT = E->getArg(0)->getType();
    Intrinsic::ID IID;
    if (QT->isUnsignedIntegerType())
      IID = CGM.getHLSLRuntime().getWaveActiveUMinIntrinsic();
    else
      IID = CGM.getHLSLRuntime().getWaveActiveMinIntrinsic();

    return EmitIntrinsicCall(IID, {OpExpr->getType()}, ArrayRef{OpExpr},
                             "hlsl.wave.active.min");
  }
  case Builtin::BI__builtin_hlsl_wave_get_lane_index: {
    // We don't define a SPIR-V intrinsic, instead it is a SPIR-V built-in
    // defined in SPIRVBuiltins.td. So instead we manually get the matching name
    // for the DirectX intrinsic and the demangled builtin name
    switch (CGM.getTarget().getTriple().getArch()) {
    case llvm::Triple::dxil:
      return EmitIntrinsicCall(Intrinsic::dx_wave_getlaneindex);
    case llvm::Triple::spirv:
      return EmitRuntimeCall(
          CGM.CreateRuntimeFunction(llvm::FunctionType::get(IntTy, {}, false),
                                    "__hlsl_wave_get_lane_index", {}, false,
                                    /*AssumeConvergent=*/true),
          {}, "", /*IsConvergent=*/true);
    default:
      llvm_unreachable(
          "Intrinsic WaveGetLaneIndex not supported by target architecture");
    }
  }
  case Builtin::BI__builtin_hlsl_wave_is_first_lane: {
    Intrinsic::ID ID = CGM.getHLSLRuntime().getWaveIsFirstLaneIntrinsic();
    return EmitIntrinsicCall(ID);
  }
  case Builtin::BI__builtin_hlsl_wave_get_lane_count: {
    Intrinsic::ID ID = CGM.getHLSLRuntime().getWaveGetLaneCountIntrinsic();
    return EmitIntrinsicCall(ID);
  }
  case Builtin::BI__builtin_hlsl_wave_read_lane_at: {
    // Due to the use of variadic arguments we must explicitly retrieve them and
    // create our function type.
    Value *OpExpr = EmitScalarExpr(E->getArg(0));
    Value *OpIndex = EmitScalarExpr(E->getArg(1));
    return EmitIntrinsicCall(CGM.getHLSLRuntime().getWaveReadLaneAtIntrinsic(),
                             {OpExpr->getType()}, ArrayRef{OpExpr, OpIndex},
                             "hlsl.wave.readlane");
  }
  case Builtin::BI__builtin_hlsl_wave_read_lane_first: {
    Value *OpExpr = EmitScalarExpr(E->getArg(0));
    return EmitIntrinsicCall(
        CGM.getHLSLRuntime().getWaveReadLaneFirstIntrinsic(),
        {OpExpr->getType()}, ArrayRef{OpExpr}, "hlsl.wave.readlane.first");
  }
  case Builtin::BI__builtin_hlsl_wave_prefix_sum: {
    Value *OpExpr = EmitScalarExpr(E->getArg(0));
    Intrinsic::ID IID = getWavePrefixSumIntrinsic(
        getTarget().getTriple().getArch(), E->getArg(0)->getType());
    return EmitIntrinsicCall(IID, {OpExpr->getType()}, ArrayRef{OpExpr},
                             "hlsl.wave.prefix.sum");
  }
  case Builtin::BI__builtin_hlsl_wave_multi_prefix_count_bits:
  case Builtin::BI__builtin_hlsl_wave_multi_prefix_product:
  case Builtin::BI__builtin_hlsl_wave_multi_prefix_sum:
  case Builtin::BI__builtin_hlsl_wave_multi_prefix_bit_and:
  case Builtin::BI__builtin_hlsl_wave_multi_prefix_bit_or:
  case Builtin::BI__builtin_hlsl_wave_multi_prefix_bit_xor: {
    Value *ValueOp = EmitScalarExpr(E->getArg(0));
    Value *Mask = EmitScalarExpr(E->getArg(1));
    SmallVector<Value *, 5> Args{ValueOp};
    for (unsigned I = 0; I != 4; ++I)
      Args.push_back(Builder.CreateExtractElement(Mask, I));
    if (BuiltinID == Builtin::BI__builtin_hlsl_wave_multi_prefix_count_bits)
      return EmitIntrinsicCall(Intrinsic::dx_wave_multi_prefix_bit_count, Args,
                               "hlsl.wave.multi.prefix.bit.count");
    if (BuiltinID == Builtin::BI__builtin_hlsl_wave_multi_prefix_product) {
      Intrinsic::ID IID =
          E->getArg(0)->getType()->hasUnsignedIntegerRepresentation()
              ? CGM.getHLSLRuntime().getWaveMultiPrefixUProductIntrinsic()
              : CGM.getHLSLRuntime().getWaveMultiPrefixProductIntrinsic();
      return EmitIntrinsicCall(IID, {ValueOp->getType()}, Args,
                               "hlsl.wave.multi.prefix.product");
    }
    if (BuiltinID == Builtin::BI__builtin_hlsl_wave_multi_prefix_sum) {
      Intrinsic::ID IID =
          E->getArg(0)->getType()->hasUnsignedIntegerRepresentation()
              ? CGM.getHLSLRuntime().getWaveMultiPrefixUSumIntrinsic()
              : CGM.getHLSLRuntime().getWaveMultiPrefixSumIntrinsic();
      return EmitIntrinsicCall(IID, {ValueOp->getType()}, Args,
                               "hlsl.wave.multi.prefix.sum");
    }
    if (BuiltinID == Builtin::BI__builtin_hlsl_wave_multi_prefix_bit_and)
      return EmitIntrinsicCall(
          CGM.getHLSLRuntime().getWaveMultiPrefixBitAndIntrinsic(),
          {ValueOp->getType()}, Args, "hlsl.wave.multi.prefix.bit.and");
    if (BuiltinID == Builtin::BI__builtin_hlsl_wave_multi_prefix_bit_or)
      return EmitIntrinsicCall(
          CGM.getHLSLRuntime().getWaveMultiPrefixBitOrIntrinsic(),
          {ValueOp->getType()}, Args, "hlsl.wave.multi.prefix.bit.or");
    return EmitIntrinsicCall(
        CGM.getHLSLRuntime().getWaveMultiPrefixBitXorIntrinsic(),
        {ValueOp->getType()}, Args, "hlsl.wave.multi.prefix.bit.xor");
  }
  case Builtin::BI__builtin_hlsl_wave_prefix_product: {
    Value *OpExpr = EmitScalarExpr(E->getArg(0));
    Intrinsic::ID IID = getWavePrefixProductIntrinsic(
        getTarget().getTriple().getArch(), E->getArg(0)->getType());
    return EmitIntrinsicCall(IID, {OpExpr->getType()}, ArrayRef{OpExpr},
                             "hlsl.wave.prefix.product");
  }
  case Builtin::BI__builtin_hlsl_quad_all: {
    Value *Op = EmitScalarExpr(E->getArg(0));
    Intrinsic::ID ID = CGM.getHLSLRuntime().getQuadAllIntrinsic();
    return EmitIntrinsicCall(ID, {Op});
  }
  case Builtin::BI__builtin_hlsl_quad_read_across_x: {
    Value *OpExpr = EmitScalarExpr(E->getArg(0));
    Intrinsic::ID ID = CGM.getHLSLRuntime().getQuadReadAcrossXIntrinsic();
    return EmitIntrinsicCall(ID, {OpExpr->getType()}, ArrayRef{OpExpr},
                             "hlsl.quad.read.across.x");
  }
  case Builtin::BI__builtin_hlsl_quad_read_across_y: {
    Value *OpExpr = EmitScalarExpr(E->getArg(0));
    Intrinsic::ID ID = CGM.getHLSLRuntime().getQuadReadAcrossYIntrinsic();
    return EmitIntrinsicCall(ID, {OpExpr->getType()}, ArrayRef{OpExpr},
                             "hlsl.quad.read.across.y");
  }
  case Builtin::BI__builtin_hlsl_quad_read_across_diagonal: {
    Value *OpExpr = EmitScalarExpr(E->getArg(0));
    Intrinsic::ID ID =
        CGM.getHLSLRuntime().getQuadReadAcrossDiagonalIntrinsic();
    return EmitIntrinsicCall(ID, {OpExpr->getType()}, ArrayRef{OpExpr},
                             "hlsl.quad.read.across.diagonal");
  }
  case Builtin::BI__builtin_hlsl_elementwise_sign: {
    auto *Arg0 = E->getArg(0);
    Value *Op0 = EmitScalarExpr(Arg0);
    llvm::Type *Xty = Op0->getType();
    llvm::Type *retType = getAggregateType(
        llvm::Type::getInt32Ty(this->getLLVMContext()), Arg0->getType());
    assert((Arg0->getType()->hasFloatingRepresentation() ||
            Arg0->getType()->hasIntegerRepresentation()) &&
           "sign operand must have a float or int representation");

    if (Arg0->getType()->hasUnsignedIntegerRepresentation()) {
      Value *Cmp = Builder.CreateICmpEQ(Op0, ConstantInt::get(Xty, 0));
      return Builder.CreateSelect(Cmp, ConstantInt::get(retType, 0),
                                  ConstantInt::get(retType, 1), "hlsl.sign");
    }

    return Builder.CreateIntrinsic(
        retType, CGM.getHLSLRuntime().getSignIntrinsic(),
        ArrayRef<Value *>{Op0}, nullptr, "hlsl.sign");
  }
  case Builtin::BI__builtin_hlsl_buffer_update_counter: {
    Value *ResHandle = EmitScalarExpr(E->getArg(0));
    Value *Offset = EmitScalarExpr(E->getArg(1));
    Value *OffsetI8 = Builder.CreateIntCast(Offset, Int8Ty, true);
    return Builder.CreateIntrinsic(
        /*ReturnType=*/Offset->getType(),
        CGM.getHLSLRuntime().getBufferUpdateCounterIntrinsic(),
        ArrayRef<Value *>{ResHandle, OffsetI8}, nullptr);
  }
  case Builtin::BI__builtin_hlsl_elementwise_splitdouble: {

    assert((E->getArg(0)->getType()->hasFloatingRepresentation() &&
            E->getArg(1)->getType()->hasUnsignedIntegerRepresentation() &&
            E->getArg(2)->getType()->hasUnsignedIntegerRepresentation()) &&
           "asuint operands types mismatch");
    return handleHlslSplitdouble(E, this);
  }
  case Builtin::BI__builtin_hlsl_elementwise_clip:
    assert(E->getArg(0)->getType()->hasFloatingRepresentation() &&
           "clip operands types mismatch");
    return handleHlslClip(E, this);
  case Builtin::BI__builtin_hlsl_all_memory_barrier: {
    Intrinsic::ID ID = CGM.getHLSLRuntime().getAllMemoryBarrierIntrinsic();
    return EmitIntrinsicCall(ID);
  }
  case Builtin::BI__builtin_hlsl_all_memory_barrier_with_group_sync: {
    Intrinsic::ID ID =
        CGM.getHLSLRuntime().getAllMemoryBarrierWithGroupSyncIntrinsic();
    return EmitIntrinsicCall(ID);
  }
  case Builtin::BI__builtin_hlsl_device_memory_barrier: {
    Intrinsic::ID ID = CGM.getHLSLRuntime().getDeviceMemoryBarrierIntrinsic();
    return EmitIntrinsicCall(ID);
  }
  case Builtin::BI__builtin_hlsl_device_memory_barrier_with_group_sync: {
    Intrinsic::ID ID =
        CGM.getHLSLRuntime().getDeviceMemoryBarrierWithGroupSyncIntrinsic();
    return EmitIntrinsicCall(ID);
  }
  case Builtin::BI__builtin_hlsl_group_memory_barrier: {
    Intrinsic::ID ID = CGM.getHLSLRuntime().getGroupMemoryBarrierIntrinsic();
    return EmitIntrinsicCall(ID);
  }
  case Builtin::BI__builtin_hlsl_group_memory_barrier_with_group_sync: {
    Intrinsic::ID ID =
        CGM.getHLSLRuntime().getGroupMemoryBarrierWithGroupSyncIntrinsic();
    return EmitIntrinsicCall(ID);
  }
  case Builtin::BI__builtin_hlsl_barrier: {
    std::optional<llvm::APSInt> SemanticFlagsConstant =
        E->getArg(1)->getIntegerConstantExpr(getContext());
    assert(SemanticFlagsConstant && "expected constant semantic flags");
    constexpr uint64_t GroupScope =
        llvm::to_underlying(llvm::dxil::BarrierSemanticFlag::GroupScope);
    constexpr uint64_t DeviceScope =
        llvm::to_underlying(llvm::dxil::BarrierSemanticFlag::DeviceScope);
    constexpr uint64_t ScopeMask = GroupScope | DeviceScope;
    uint64_t SemanticFlagsValue = SemanticFlagsConstant->getZExtValue();
    // DEVICE_SCOPE includes GROUP_SCOPE. Remove GROUP_SCOPE when both are
    // set.
    if ((SemanticFlagsValue & ScopeMask) == ScopeMask)
      SemanticFlagsValue &= ~GroupScope;
    Value *SemanticFlags = llvm::ConstantInt::get(
        ConvertType(E->getArg(1)->getType()), SemanticFlagsValue);

    if (E->getArg(0)->getType()->isUnsignedIntegerType()) {
      std::optional<llvm::APSInt> MemoryFlagsConstant =
          E->getArg(0)->getIntegerConstantExpr(getContext());
      assert(MemoryFlagsConstant && "expected constant memory flags");
      uint64_t MemoryFlagsValue = MemoryFlagsConstant->getZExtValue();
      llvm::Triple::EnvironmentType Stage =
          getTarget().getTriple().getEnvironment();
      if (Stage == llvm::Triple::Library)
        if (const auto *FD = dyn_cast_or_null<FunctionDecl>(CurFuncDecl))
          if (const auto *ShaderAttr = FD->getAttr<HLSLShaderAttr>())
            Stage = ShaderAttr->getType();
      MemoryFlagsValue =
          getEffectiveBarrierMemoryFlags(MemoryFlagsValue, Stage);
      Value *MemoryFlags = llvm::ConstantInt::get(
          ConvertType(E->getArg(0)->getType()), MemoryFlagsValue);
      Intrinsic::ID ID = CGM.getHLSLRuntime().getBarrierByMemoryTypeIntrinsic();
      return EmitIntrinsicCall(ID, {},
                               ArrayRef<Value *>{MemoryFlags, SemanticFlags});
    }

    const FieldDecl *HandleField =
        getResourceHandleField(E->getArg(0)->getType());
    LValue Resource = EmitLValue(E->getArg(0));
    LValue Handle = EmitLValueForField(Resource, HandleField);
    Value *HandleValue =
        EmitLoadOfLValue(Handle, E->getArg(0)->getExprLoc()).getScalarVal();
    Intrinsic::ID ID = CGM.getHLSLRuntime().getBarrierByMemoryHandleIntrinsic();
    return EmitIntrinsicCall(ID, ArrayRef<llvm::Type *>{HandleValue->getType()},
                             ArrayRef<Value *>{HandleValue, SemanticFlags});
  }
  case Builtin::BI__builtin_hlsl_elementwise_ddx_coarse: {
    Value *Op0 = EmitScalarExpr(E->getArg(0));
    if (!E->getArg(0)->getType()->hasFloatingRepresentation())
      llvm_unreachable("ddx_coarse operand must have a float representation");
    Intrinsic::ID ID = CGM.getHLSLRuntime().getDdxCoarseIntrinsic();
    return Builder.CreateIntrinsic(/*ReturnType=*/Op0->getType(), ID,
                                   ArrayRef<Value *>{Op0}, nullptr,
                                   "hlsl.ddx.coarse");
  }
  case Builtin::BI__builtin_hlsl_elementwise_ddy_coarse: {
    Value *Op0 = EmitScalarExpr(E->getArg(0));
    if (!E->getArg(0)->getType()->hasFloatingRepresentation())
      llvm_unreachable("ddy_coarse operand must have a float representation");
    Intrinsic::ID ID = CGM.getHLSLRuntime().getDdyCoarseIntrinsic();
    return Builder.CreateIntrinsic(/*ReturnType=*/Op0->getType(), ID,
                                   ArrayRef<Value *>{Op0}, nullptr,
                                   "hlsl.ddy.coarse");
  }
  case Builtin::BI__builtin_hlsl_elementwise_ddx_fine: {
    Value *Op0 = EmitScalarExpr(E->getArg(0));
    if (!E->getArg(0)->getType()->hasFloatingRepresentation())
      llvm_unreachable("ddx_fine operand must have a float representation");
    Intrinsic::ID ID = CGM.getHLSLRuntime().getDdxFineIntrinsic();
    return Builder.CreateIntrinsic(/*ReturnType=*/Op0->getType(), ID,
                                   ArrayRef<Value *>{Op0}, nullptr,
                                   "hlsl.ddx.fine");
  }
  case Builtin::BI__builtin_hlsl_elementwise_ddy_fine: {
    Value *Op0 = EmitScalarExpr(E->getArg(0));
    if (!E->getArg(0)->getType()->hasFloatingRepresentation())
      llvm_unreachable("ddy_fine operand must have a float representation");
    Intrinsic::ID ID = CGM.getHLSLRuntime().getDdyFineIntrinsic();
    return Builder.CreateIntrinsic(/*ReturnType=*/Op0->getType(), ID,
                                   ArrayRef<Value *>{Op0}, nullptr,
                                   "hlsl.ddy.fine");
  }
  case Builtin::BI__builtin_hlsl_isdebuggingenabled: {
    assert(CGM.getTarget().getTriple().isDXIL() &&
           "hlsl.isdebuggingenabled is only supported on DXIL");
    return Builder.CreateIntrinsic(
        Builder.getInt1Ty(), Intrinsic::dx_isdebuggingenabled,
        ArrayRef<Value *>{}, nullptr, "hlsl.isdebuggingenabled");
  }
  case Builtin::BI__builtin_get_spirv_spec_constant_bool:
  case Builtin::BI__builtin_get_spirv_spec_constant_short:
  case Builtin::BI__builtin_get_spirv_spec_constant_ushort:
  case Builtin::BI__builtin_get_spirv_spec_constant_int:
  case Builtin::BI__builtin_get_spirv_spec_constant_uint:
  case Builtin::BI__builtin_get_spirv_spec_constant_longlong:
  case Builtin::BI__builtin_get_spirv_spec_constant_ulonglong:
  case Builtin::BI__builtin_get_spirv_spec_constant_half:
  case Builtin::BI__builtin_get_spirv_spec_constant_float:
  case Builtin::BI__builtin_get_spirv_spec_constant_double: {
    llvm::Function *SpecConstantFn = getSpecConstantFunction(E->getType());
    llvm::Value *SpecId = EmitScalarExpr(E->getArg(0));
    llvm::Value *DefaultVal = EmitScalarExpr(E->getArg(1));
    llvm::Value *Args[] = {SpecId, DefaultVal};
    return Builder.CreateCall(SpecConstantFn, Args);
  }
  case Builtin::BI__builtin_hlsl_resource_load_rawbuffer: {
    Value *Handle = EmitScalarExpr(E->getArg(0));
    Value *Offset = EmitScalarExpr(E->getArg(1));
    bool IsAggregate = hasAggregateEvaluationKind(E->getType());
    llvm::Type *Ty =
        IsAggregate
            ? ConvertTypeForMem(E->getType())
            : convertTypeForLoadStore(E->getType(), ConvertType(E->getType()));
    Align Alignment = getRawBufferAlignment(CGM.getDataLayout(), Ty);
    Value *Loaded = emitRawBufferAccess(*this, Ty, Handle, Offset, Alignment);
    if (IsAggregate)
      Builder.CreateStore(Loaded, ReturnValue.getAddress());
    return IsAggregate ? Loaded : EmitFromMemory(Loaded, E->getType());
  }
  case Builtin::BI__builtin_hlsl_resource_store_rawbuffer: {
    Value *Handle = EmitScalarExpr(E->getArg(0));
    Value *Offset = EmitScalarExpr(E->getArg(1));
    const Expr *ValueExpr = E->getArg(2);
    RValue Stored = EmitAnyExpr(ValueExpr);
    Value *Data =
        Stored.isAggregate()
            ? Builder.CreateLoad(Stored.getAggregateAddress())
            : EmitToMemory(Stored.getScalarVal(), ValueExpr->getType());
    Align Alignment =
        getRawBufferAlignment(CGM.getDataLayout(), Data->getType());
    return emitRawBufferAccess(*this, Data->getType(), Handle, Offset,
                               Alignment, Data);
  }
  }
  return nullptr;
}

llvm::Function *clang::CodeGen::CodeGenFunction::getSpecConstantFunction(
    const clang::QualType &SpecConstantType) {

  // Find or create the declaration for the function.
  llvm::Module *M = &CGM.getModule();
  std::string MangledName =
      getSpecConstantFunctionName(SpecConstantType, getContext());
  llvm::Function *SpecConstantFn = M->getFunction(MangledName);

  if (!SpecConstantFn) {
    llvm::Type *IntType = ConvertType(getContext().IntTy);
    llvm::Type *RetTy = ConvertType(SpecConstantType);
    llvm::Type *ArgTypes[] = {IntType, RetTy};
    llvm::FunctionType *FnTy = llvm::FunctionType::get(RetTy, ArgTypes, false);
    SpecConstantFn = llvm::Function::Create(
        FnTy, llvm::GlobalValue::ExternalLinkage, MangledName, M);
  }
  return SpecConstantFn;
}
