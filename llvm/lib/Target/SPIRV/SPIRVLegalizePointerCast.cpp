//===-- SPIRVLegalizePointerCast.cpp ----------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The LLVM IR has multiple legal patterns we cannot lower to Logical SPIR-V.
// This pass modifies such loads to have an IR we can directly lower to valid
// logical SPIR-V.
// OpenCL can avoid this because they rely on ptrcast, which is not supported
// by logical SPIR-V.
//
// This pass relies on the assign_ptr_type intrinsic to deduce the type of the
// pointed values, must replace all occurences of `ptrcast`. This is why
// unhandled cases are reported as unreachable: we MUST cover all cases.
//
// 1. Loading the first element of an array
//
//        %array = [10 x i32]
//        %value = load i32, ptr %array
//
//    LLVM can skip the GEP instruction, and only request loading the first 4
//    bytes. In logical SPIR-V, we need an OpAccessChain to access the first
//    element. This pass will add a getelementptr instruction before the load.
//
//
// 2. Implicit downcast from load
//
//        %1 = getelementptr <4 x i32>, ptr %vec4, i64 0
//        %2 = load <3 x i32>, ptr %1
//
//    The pointer in the GEP instruction is only used for offset computations,
//    but it doesn't NEED to match the pointed type. OpAccessChain however
//    requires this. Also, LLVM loads define the bitwidth of the load, not the
//    pointer. In this example, we can guess %vec4 is a vec4 thanks to the GEP
//    instruction basetype, but we only want to load the first 3 elements, hence
//    do a partial load. In logical SPIR-V, this is not legal. What we must do
//    is load the full vector (basetype), extract 3 elements, and recombine them
//    to form a 3-element vector.
//
//===----------------------------------------------------------------------===//

#include "SPIRV.h"
#include "SPIRVSubtarget.h"
#include "SPIRVTargetMachine.h"
#include "SPIRVUtils.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/IntrinsicsSPIRV.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/Transforms/Utils/LowerMemIntrinsics.h"

using namespace llvm;

namespace {
class SPIRVLegalizePointerCastImpl {

  // Builds the `spv_assign_type` assigning |Ty| to |Value| at the current
  // builder position.
  void buildAssignType(IRBuilder<> &B, Type *Ty, Value *Arg) {
    Value *OfType = PoisonValue::get(Ty);
    CallInst *AssignCI = buildIntrWithMD(Intrinsic::spv_assign_type,
                                         {Arg->getType()}, OfType, Arg, {}, B);
    GR->addAssignPtrTypeInstr(Arg, AssignCI);
  }

  static FixedVectorType *makeVectorFromTotalBits(Type *ElemTy,
                                                  TypeSize TotalBits) {
    unsigned ElemBits = ElemTy->getScalarSizeInBits();
    assert(ElemBits && TotalBits % ElemBits == 0 &&
           "TotalBits must be divisible by element bit size");
    return FixedVectorType::get(ElemTy, TotalBits / ElemBits);
  }

  Value *resizeVectorBitsWithShuffle(IRBuilder<> &B, Value *V,
                                     FixedVectorType *DstTy) {
    auto *SrcTy = cast<FixedVectorType>(V->getType());
    assert(SrcTy->getElementType() == DstTy->getElementType() &&
           "shuffle resize expects identical element types");

    const unsigned NumNeeded = DstTy->getNumElements();
    const unsigned NumSource = SrcTy->getNumElements();

    SmallVector<int> Mask(NumNeeded);
    for (unsigned I = 0; I < NumNeeded; ++I)
      Mask[I] = (I < NumSource) ? static_cast<int>(I) : -1;

    Value *Resized = B.CreateShuffleVector(V, V, Mask);
    buildAssignType(B, DstTy, Resized);
    return Resized;
  }

  // Loads parts of the vector of type |SourceType| from the pointer |Source|
  // and create a new vector of type |TargetType|. |TargetType| must be a vector
  // type.
  // Returns the loaded value.
  Value *loadVectorFromVector(IRBuilder<> &B, FixedVectorType *SourceType,
                              FixedVectorType *TargetType, Value *Source,
                              Align OriginalAlign) {
    LoadInst *NewLoad = B.CreateLoad(SourceType, Source);
    NewLoad->setAlignment(OriginalAlign);
    buildAssignType(B, SourceType, NewLoad);
    Value *AssignValue = NewLoad;
    if (TargetType->getElementType() != SourceType->getElementType()) {
      const DataLayout &DL = B.getDataLayout();
      TypeSize TargetTypeSize = DL.getTypeSizeInBits(TargetType);
      TypeSize SourceTypeSize = DL.getTypeSizeInBits(SourceType);

      Value *BitcastSrcVal = NewLoad;
      FixedVectorType *BitcastSrcTy =
          cast<FixedVectorType>(BitcastSrcVal->getType());
      FixedVectorType *BitcastDstTy = TargetType;

      if (TargetTypeSize != SourceTypeSize) {
        unsigned TargetElemBits =
            TargetType->getElementType()->getScalarSizeInBits();
        if (SourceTypeSize % TargetElemBits == 0) {
          // No Resize needed. Same total bits as source, but use target element
          // type.
          BitcastDstTy = makeVectorFromTotalBits(TargetType->getElementType(),
                                                 SourceTypeSize);
        } else {
          // Resize source to target total bitwidth using source element type.
          BitcastSrcTy = makeVectorFromTotalBits(SourceType->getElementType(),
                                                 TargetTypeSize);
          BitcastSrcVal = resizeVectorBitsWithShuffle(B, NewLoad, BitcastSrcTy);
        }
      }
      AssignValue =
          B.CreateIntrinsic(Intrinsic::spv_bitcast,
                            {BitcastDstTy, BitcastSrcTy}, {BitcastSrcVal});
      buildAssignType(B, BitcastDstTy, AssignValue);
      if (BitcastDstTy == TargetType)
        return AssignValue;
    }

    auto *AssignVecTy = cast<FixedVectorType>(AssignValue->getType());
    const unsigned NumTarget = TargetType->getNumElements();
    const unsigned NumSource = AssignVecTy->getNumElements();

    // Optimizations may widen a narrow load to cover padding (e.g., loading a
    // <1 x float> column as <4 x float>). Since extra lanes read trailing
    // padding, insert only the valid lanes into a poison vector to avoid poison
    // scalars.
    if (NumTarget > NumSource) {
      Value *Result = PoisonValue::get(TargetType);
      buildAssignType(B, TargetType, Result);
      for (unsigned I = 0; I < NumSource; ++I) {
        Value *Scalar = extractScalarFromVector(B, AssignValue, I);
        Result = makeInsertElement(B, Result, Scalar, I);
      }
      return Result;
    }

    assert(NumTarget < NumSource);
    SmallVector<int> Mask(/* Size= */ NumTarget);
    for (unsigned I = 0; I < NumTarget; ++I)
      Mask[I] = I;
    Value *Output = B.CreateShuffleVector(AssignValue, AssignValue, Mask);
    buildAssignType(B, TargetType, Output);
    return Output;
  }

  // Returns true if |FromTy| has a memory layout compatible with loading or
  // storing |ToTy|. Loads allow scalar widening by inserting the scalar into
  // a vector with the same element types.
  bool isCompatibleMemoryLayout(Type *ToTy, Type *FromTy,
                                bool AllowScalarWidening = false) {
    if (ToTy == FromTy)
      return true;
    auto *SVT = dyn_cast<FixedVectorType>(FromTy);
    auto *DVT = dyn_cast<FixedVectorType>(ToTy);
    if (SVT && DVT)
      return true;
    if (SVT && (ToTy->isIntegerTy() || ToTy->isFloatingPointTy()) &&
        ToTy->getPrimitiveSizeInBits() == SVT->getPrimitiveSizeInBits())
      return true;
    // If AllowScalarWidening is set, a scalar FromTy is also
    // compatible with a vector ToTy of that scalar type.
    if (AllowScalarWidening && DVT && DVT->getElementType() == FromTy)
      return true;
    auto *SAT = dyn_cast<ArrayType>(FromTy);
    if (SAT && DVT) {
      if (SAT->getElementType() == DVT->getElementType())
        return true;
      if (auto *MAT = dyn_cast<FixedVectorType>(SAT->getElementType()))
        if (MAT->getElementType() == DVT->getElementType())
          return true;
    }
    return false;
  }

  // Traverses the aggregate type to find the first sub-type that matches
  // the TargetElemType's memory layout, optionally emitting a GEP intrinsic.
  std::optional<std::pair<Value *, Type *>> getPointerToFirstCompatibleType(
      IRBuilder<> &B, Value *BasePtr, Type *PointerType, Type *TargetElemType,
      bool IsInBounds, bool AllowScalarWidening = false) {
    Type *CurrentTy = GR->findDeducedElementType(BasePtr);
    assert(CurrentTy && "Could not deduce aggregate type");
    SmallVector<Value *, 8> Args{/* isInBounds= */ B.getInt1(IsInBounds),
                                 BasePtr};
    Args.push_back(B.getInt32(0)); // Pointer offset

    while (!isCompatibleMemoryLayout(TargetElemType, CurrentTy,
                                     AllowScalarWidening)) {
      if (auto *ST = dyn_cast<StructType>(CurrentTy)) {
        if (ST->getNumElements() == 0)
          return std::nullopt;
        CurrentTy = ST->getTypeAtIndex(0u);
      } else if (auto *AT = dyn_cast<ArrayType>(CurrentTy)) {
        CurrentTy = AT->getElementType();
      } else if (auto *VT = dyn_cast<FixedVectorType>(CurrentTy)) {
        CurrentTy = VT->getElementType();
      } else {
        return std::nullopt;
      }
      Args.push_back(B.getInt32(0));
    }

    Value *GEP = BasePtr;
    if (Args.size() > 3) {
      std::array<Type *, 2> Types = {PointerType, BasePtr->getType()};
      GEP = B.CreateIntrinsic(Intrinsic::spv_gep, {Types}, {Args});
      GR->buildAssignPtr(B, CurrentTy, GEP);
    }

    return std::make_pair(GEP, CurrentTy);
  }

  static IntrinsicInst *getResourceGetPointer(Value *Ptr) {
    if (auto *II = dyn_cast<IntrinsicInst>(Ptr))
      if (II->getIntrinsicID() == Intrinsic::spv_resource_getpointer)
        return II;
    return nullptr;
  }

  Value *gepByteOffset(IRBuilder<> &B, Value *BasePtr, unsigned ByteOffset) {
    if (ByteOffset == 0)
      return BasePtr;

    if (IntrinsicInst *ResourcePtr = getResourceGetPointer(BasePtr)) {
      Value *Handle = ResourcePtr->getOperand(0);
      Value *BaseOffset = ResourcePtr->getOperand(1);
      Value *NewOffset;
      if (auto *CI = dyn_cast<ConstantInt>(BaseOffset)) {
        NewOffset =
            ConstantInt::get(CI->getType(), CI->getZExtValue() + ByteOffset);
      } else {
        NewOffset = B.CreateAdd(
            BaseOffset, ConstantInt::get(BaseOffset->getType(), ByteOffset));
        buildAssignType(B, NewOffset->getType(), NewOffset);
      }
      SmallVector<OperandBundleDef> OpBundles;
      ResourcePtr->getOperandBundlesAsDefs(OpBundles);
      CallInst *ResourcePtrAtOffset = B.CreateCall(
          ResourcePtr->getFunctionType(), ResourcePtr->getCalledOperand(),
          {Handle, NewOffset}, OpBundles);
      ResourcePtrAtOffset->setAttributes(ResourcePtr->getAttributes());
      ResourcePtrAtOffset->setCallingConv(ResourcePtr->getCallingConv());
      Type *I8Ty = Type::getInt8Ty(B.getContext());
      GR->buildAssignPtr(B, I8Ty, ResourcePtrAtOffset);
      return ResourcePtrAtOffset;
    }
    llvm_unreachable(
        "byte layout pointer must come from spv.resource.getpointer");
  }

  Value *scalarToStoreInt(IRBuilder<> &B, Value *Scalar) {
    Type *Ty = Scalar->getType();
    const DataLayout &DL = B.getDataLayout();
    Type *IntTy =
        IntegerType::get(B.getContext(), DL.getTypeStoreSizeInBits(Ty));
    if (Ty == IntTy)
      return Scalar;
    if (Ty->isIntOrIntVectorTy())
      return B.CreateIntCast(Scalar, IntTy, /*isSigned=*/false);
    return B.CreateIntrinsic(Intrinsic::spv_bitcast, {IntTy, Ty}, {Scalar});
  }

  Value *storeIntToScalar(IRBuilder<> &B, Value *IntVal, Type *ScalarTy) {
    if (IntVal->getType() == ScalarTy)
      return IntVal;
    if (ScalarTy->isIntOrIntVectorTy())
      return B.CreateIntCast(IntVal, ScalarTy, /*isSigned=*/false);
    return B.CreateIntrinsic(Intrinsic::spv_bitcast,
                             {ScalarTy, IntVal->getType()}, {IntVal});
  }

  void storeScalarToByteLayout(IRBuilder<> &B, Value *Src, Value *Dst,
                               Align Alignment) {
    LLVMContext &Ctx = B.getContext();
    Type *I8Ty = Type::getInt8Ty(Ctx);
    const DataLayout &DL = B.getDataLayout();
    Value *IntVal = scalarToStoreInt(B, Src);
    if (IntVal != Src)
      buildAssignType(B, IntVal->getType(), IntVal);
    unsigned NumBytes = DL.getTypeStoreSize(Src->getType());

    auto StoreByte = [&](unsigned I, Value *Shifted) {
      Value *Byte = B.CreateTrunc(Shifted, I8Ty);
      buildAssignType(B, I8Ty, Byte);
      Value *Ptr = gepByteOffset(B, Dst, I);
      StoreInst *SI = B.CreateStore(Byte, Ptr);
      SI->setAlignment(commonAlignment(Alignment, I));
    };

    if (NumBytes > 0)
      StoreByte(0, IntVal);

    for (unsigned I = 1; I < NumBytes; ++I) {
      Value *Shifted =
          B.CreateLShr(IntVal, ConstantInt::get(IntVal->getType(), 8 * I));
      StoreByte(I, Shifted);
    }
  }

  Value *loadScalarFromByteLayout(IRBuilder<> &B, Type *AccessTy, Value *Src,
                                  Align Alignment) {
    LLVMContext &Ctx = B.getContext();
    Type *I8Ty = Type::getInt8Ty(Ctx);
    const DataLayout &DL = B.getDataLayout();
    unsigned NumBytes = DL.getTypeStoreSize(AccessTy);
    Type *IntTy = IntegerType::get(Ctx, DL.getTypeStoreSizeInBits(AccessTy));
    Value *IntVal = ConstantInt::get(IntTy, 0);

    for (unsigned I = 0; I < NumBytes; ++I) {
      Value *Ptr = gepByteOffset(B, Src, I);
      LoadInst *LI = B.CreateLoad(I8Ty, Ptr);
      LI->setAlignment(commonAlignment(Alignment, I));
      buildAssignType(B, I8Ty, LI);
      Value *Extended = B.CreateZExt(LI, IntTy);
      buildAssignType(B, IntTy, Extended);

      if (I == 0) {
        IntVal = Extended;
      } else {
        Value *Shifted = B.CreateShl(Extended, ConstantInt::get(IntTy, 8 * I));
        buildAssignType(B, IntTy, Shifted);
        IntVal = B.CreateOr(IntVal, Shifted);
      }
      buildAssignType(B, IntTy, IntVal);
    }

    Value *Result = storeIntToScalar(B, IntVal, AccessTy);
    if (Result != IntVal)
      buildAssignType(B, AccessTy, Result);
    return Result;
  }

  // Classifies a ptrcast reinterpretation: casted pointee matches the access
  // type but differs from the original storage layout (e.g. i8 byte buffer as
  // i32). ByteWise means multi-byte access must use per-byte i8 load/store.
  bool shouldReinterpretByteWise(IRBuilder<> &B, Type *AccessTy,
                                 Value *OriginalPtr) {
    Type *OriginalElemTy = GR->findDeducedElementType(OriginalPtr);
    const DataLayout &DL = B.getDataLayout();
    if (getResourceGetPointer(OriginalPtr) &&
        OriginalElemTy == Type::getInt8Ty(B.getContext()) &&
        AccessTy->isSingleValueType() && DL.getTypeStoreSize(AccessTy) > 1)
      return true;

    return false;
  }

  static bool canReinterpretType(Type *FromTy, Type *ToTy) {
    return FromTy && ToTy && CastInst::isBitCastable(FromTy, ToTy);
  }

  bool tryReinterpretLoad(IRBuilder<> &B, Type *AccessTy, Value *OriginalPtr,
                          Value *CastedPtr, LoadInst *IllegalLoad) {
    Type *CastedElemTy = GR->findDeducedElementType(CastedPtr);
    if (!CastedElemTy || CastedElemTy != AccessTy)
      return false;

    Align Alignment = IllegalLoad->getAlign();
    if (shouldReinterpretByteWise(B, AccessTy, OriginalPtr)) {
      const DataLayout &DL = B.getDataLayout();
      Value *Loaded;
      if (auto *VT = dyn_cast<FixedVectorType>(AccessTy)) {
        unsigned ElemSize = DL.getTypeStoreSize(VT->getElementType());
        SmallVector<Value *, 4> LoadedElements;
        for (unsigned I = 0; I < VT->getNumElements(); ++I) {
          Value *ElemPtr = gepByteOffset(B, OriginalPtr, I * ElemSize);
          LoadedElements.push_back(loadScalarFromByteLayout(
              B, VT->getElementType(), ElemPtr,
              commonAlignment(Alignment, I * ElemSize)));
        }
        Loaded = buildVectorFromLoadedElements(B, VT, LoadedElements);
      } else {
        Loaded = loadScalarFromByteLayout(B, AccessTy, OriginalPtr, Alignment);
        buildAssignType(B, AccessTy, Loaded);
      }
      GR->replaceAllUsesWith(IllegalLoad, Loaded, /* DeleteOld= */ true);
      DeadInstructions.push_back(IllegalLoad);
      return true;
    }

    Type *OriginalTy = GR->findDeducedElementType(OriginalPtr);
    if (!canReinterpretType(OriginalTy, AccessTy))
      report_fatal_error(
          "Cannot lower a pointer cast without equal-width numeric types for "
          "Logical SPIR-V",
          false);
    LoadInst *LI = B.CreateLoad(OriginalTy, OriginalPtr);
    LI->setAlignment(Alignment);
    LI->setVolatile(IllegalLoad->isVolatile());
    LI->setAtomic(IllegalLoad->getOrdering(), IllegalLoad->getSyncScopeID());
    buildAssignType(B, OriginalTy, LI);
    Value *Loaded =
        B.CreateIntrinsic(Intrinsic::spv_bitcast, {AccessTy, OriginalTy}, {LI});
    buildAssignType(B, AccessTy, Loaded);
    GR->replaceAllUsesWith(IllegalLoad, Loaded, /* DeleteOld= */ true);
    DeadInstructions.push_back(IllegalLoad);
    return true;
  }

  bool tryReinterpretStore(IRBuilder<> &B, Type *AccessTy, Value *OriginalPtr,
                           Value *CastedPtr, Value *StoreSrc, Align Alignment,
                           Instruction *IllegalStore) {
    Type *CastedElemTy = GR->findDeducedElementType(CastedPtr);
    if (!CastedElemTy || CastedElemTy != AccessTy)
      return false;

    if (shouldReinterpretByteWise(B, AccessTy, OriginalPtr)) {
      const DataLayout &DL = B.getDataLayout();
      if (auto *VT = dyn_cast<FixedVectorType>(StoreSrc->getType())) {
        unsigned ElemSize = DL.getTypeStoreSize(VT->getElementType());
        for (unsigned I = 0; I < VT->getNumElements(); ++I) {
          Value *Elem = extractScalarFromVector(B, StoreSrc, I);
          Value *ElemPtr = gepByteOffset(B, OriginalPtr, I * ElemSize);
          storeScalarToByteLayout(B, Elem, ElemPtr,
                                  commonAlignment(Alignment, I * ElemSize));
        }
      } else {
        storeScalarToByteLayout(B, StoreSrc, OriginalPtr, Alignment);
      }
      return true;
    }

    Type *OriginalTy = GR->findDeducedElementType(OriginalPtr);
    if (!canReinterpretType(AccessTy, OriginalTy))
      report_fatal_error(
          "Cannot lower a pointer cast without equal-width numeric types for "
          "Logical SPIR-V",
          false);
    Value *Stored = B.CreateIntrinsic(Intrinsic::spv_bitcast,
                                      {OriginalTy, AccessTy}, {StoreSrc});
    buildAssignType(B, OriginalTy, Stored);
    StoreInst *SI = B.CreateStore(Stored, OriginalPtr);
    SI->setAlignment(Alignment);
    if (auto *OldSI = dyn_cast<StoreInst>(IllegalStore)) {
      SI->setVolatile(OldSI->isVolatile());
      SI->setAtomic(OldSI->getOrdering(), OldSI->getSyncScopeID());
    }
    return true;
  }

  // Returns either the extractelement or spv.extractelt() Instruction if valid
  // nullptr otherwise.
  Instruction *getExtractElement(Value *V) {
    if (auto *II = dyn_cast<IntrinsicInst>(V))
      if (II->getIntrinsicID() == Intrinsic::spv_extractelt)
        return II;

    return dyn_cast<ExtractElementInst>(V);
  }

  // Loads the scalar pointed to by |Source| and places it in element 0 of a
  // vector of type |TargetType| leaving the other elements as undefs.
  // This can result from optimizations such as
  // VectorCombine that widen the load of a scalar to a vector load when only
  // element 0 is used. The other elements would be populated using whatever
  // was loaded past the scalar. Valid SPIR-V cannot have such a change in type
  // at load. Produces an error when elements beyond 0 are used.
  Value *loadVectorFromScalar(IRBuilder<> &B, FixedVectorType *TargetType,
                              Value *Source, LoadInst *OriginalLoad) {
    // Verify supported usage of loaded vector or produce errors.

    // Reject if load is not simple (atomic or volatile).
    if (!OriginalLoad->isSimple())
      report_fatal_error("Cannot lower vector loaded"
                         " from scalar with volatile or atomic load.",
                         false);

    // Reject if any elements but the first could be used by supported ops.
    for (User *U : OriginalLoad->users()) {
      if (auto EE = getExtractElement(U)) {
        if (auto *Idx = dyn_cast<ConstantInt>(EE->getOperand(1)))
          if (!Idx->isZero())
            report_fatal_error("Cannot lower vector loaded"
                               " from scalar location with extract element "
                               "usage of any but the first"
                               " element.",
                               false);
      } else if (auto *SVI = dyn_cast<ShuffleVectorInst>(U)) {
        for (int M : SVI->getShuffleMask())
          if (M != PoisonMaskElem && M != 0)
            report_fatal_error("Cannot lower vector loaded"
                               " from scalar location with shufflevector usage "
                               "of any but index 0"
                               " or poison.",
                               false);
      }
    }

    Align OriginalAlign = OriginalLoad->getAlign();
    Type *ScalarTy = TargetType->getElementType();
    LoadInst *Load = B.CreateLoad(ScalarTy, Source);
    Load->setAlignment(OriginalAlign);
    buildAssignType(B, ScalarTy, Load);

    // If target is vec1, use utility function to only emit vector if supported.
    SmallVector<Value *, 4> LoadedElements{Load};
    if (TargetType->getNumElements() == 1)
      return buildVectorFromLoadedElements(B, TargetType, LoadedElements);

    Value *Result = PoisonValue::get(TargetType);
    buildAssignType(B, TargetType, Result);
    return makeInsertElement(B, Result, Load, 0);
  }

  // Builds a legalized load from a pointer, drilling down through
  // memory layouts to find a compatible type. Load flags will be
  // copied from |IllegalLoad|, which should be the load being legalized.
  Value *buildLegalizedLoad(IRBuilder<> &B, Type *ElementType, Value *Source,
                            LoadInst *IllegalLoad, Value *CastedPtr) {
    auto ResultOpt = getPointerToFirstCompatibleType(
        B, Source, IllegalLoad->getPointerOperandType(), ElementType, false,
        /* AllowScalarWidening */ true);
    if (!ResultOpt) {
      if (tryReinterpretLoad(B, ElementType, Source, CastedPtr, IllegalLoad))
        return nullptr;
      llvm_unreachable("Failed to load from aggregate: "
                       "Could not find compatible memory layout.");
    }
    auto [GEP, CurrentTy] = *ResultOpt;

    auto *SAT = dyn_cast<ArrayType>(CurrentTy);
    auto *SVT = dyn_cast<FixedVectorType>(CurrentTy);
    auto *DVT = dyn_cast<FixedVectorType>(ElementType);
    auto *MAT =
        SAT ? dyn_cast<FixedVectorType>(SAT->getElementType()) : nullptr;

    if (ElementType == CurrentTy) {
      LoadInst *LI = B.CreateLoad(ElementType, GEP);
      LI->setAlignment(IllegalLoad->getAlign());
      buildAssignType(B, ElementType, LI);
      return LI;
    }
    if (SVT && !DVT) {
      LoadInst *LI = B.CreateLoad(CurrentTy, GEP);
      LI->setAlignment(IllegalLoad->getAlign());
      buildAssignType(B, CurrentTy, LI);
      Value *Result = B.CreateIntrinsic(Intrinsic::spv_bitcast,
                                        {ElementType, CurrentTy}, {LI});
      buildAssignType(B, ElementType, Result);
      return Result;
    }
    if (SVT && DVT)
      return loadVectorFromVector(B, SVT, DVT, GEP, IllegalLoad->getAlign());
    if (DVT && CurrentTy == DVT->getElementType())
      return loadVectorFromScalar(B, DVT, GEP, IllegalLoad);
    if (SAT && DVT && SAT->getElementType() == DVT->getElementType())
      return loadVectorFromArray(B, DVT, GEP, IllegalLoad->getAlign());
    if (MAT && DVT && MAT->getElementType() == DVT->getElementType())
      return loadVectorFromMatrixArray(B, DVT, GEP, MAT,
                                       IllegalLoad->getAlign());

    llvm_unreachable("Failed to load from aggregate.");
  }

  Value *
  buildVectorFromLoadedElements(IRBuilder<> &B, FixedVectorType *TargetType,
                                SmallVector<Value *, 4> &LoadedElements) {
    // <1 x T> shares the SPIR-V type with T, so emitting OpCompositeInsert on
    // a scalar would be invalid. Bridge with spv_bitcast instead unless
    // SPV_EXT_long_vector is available.
    bool CanUseAnyVectorRank = TM.getSubtargetImpl()->canUseExtension(
        SPIRV::Extension::SPV_EXT_long_vector);
    if (TargetType->getNumElements() == 1 && !CanUseAnyVectorRank) {
      Value *Scalar = LoadedElements[0];
      Value *NewVector = B.CreateIntrinsic(
          Intrinsic::spv_bitcast, {TargetType, Scalar->getType()}, {Scalar});
      buildAssignType(B, TargetType, NewVector);
      return NewVector;
    }

    // Build the vector from the loaded elements.
    Value *NewVector = PoisonValue::get(TargetType);
    buildAssignType(B, TargetType, NewVector);

    for (unsigned I = 0, E = TargetType->getNumElements(); I < E; ++I) {
      Value *Index = B.getInt32(I);
      SmallVector<Type *, 4> Types = {TargetType, TargetType,
                                      TargetType->getElementType(),
                                      Index->getType()};
      SmallVector<Value *> Args = {NewVector, LoadedElements[I], Index};
      NewVector = B.CreateIntrinsic(Intrinsic::spv_insertelt, {Types}, {Args});
      buildAssignType(B, TargetType, NewVector);
    }
    return NewVector;
  }

  // Loads elements from a matrix with an array of vector memory layout and
  // constructs a vector.
  Value *loadVectorFromMatrixArray(IRBuilder<> &B, FixedVectorType *TargetType,
                                   Value *Source, FixedVectorType *ArrElemVecTy,
                                   Align OriginalAlign) {
    Type *TargetElemTy = TargetType->getElementType();
    unsigned ScalarsPerArrayElement = ArrElemVecTy->getNumElements();
    const DataLayout &DL = B.getDataLayout();
    uint64_t ArrElemVecSize = DL.getTypeAllocSize(ArrElemVecTy);
    // Load each element of the array.
    SmallVector<Value *, 4> LoadedElements;
    std::array<Type *, 2> Types = {Source->getType(), Source->getType()};
    for (unsigned I = 0, E = TargetType->getNumElements(); I < E; ++I) {
      unsigned ArrayIndex = I / ScalarsPerArrayElement;
      unsigned ElementIndexInArrayElem = I % ScalarsPerArrayElement;
      // Create a GEP to access the i-th element of the array.
      std::array<Value *, 4> Args = {
          B.getInt1(/*Inbounds=*/false), Source, B.getInt32(0),
          ConstantInt::get(B.getInt32Ty(), ArrayIndex)};
      auto *ElementPtr = B.CreateIntrinsic(Intrinsic::spv_gep, {Types}, {Args});
      GR->buildAssignPtr(B, ArrElemVecTy, ElementPtr);
      LoadInst *LoadVec = B.CreateLoad(ArrElemVecTy, ElementPtr);
      LoadVec->setAlignment(
          commonAlignment(OriginalAlign, ArrayIndex * ArrElemVecSize));
      buildAssignType(B, ArrElemVecTy, LoadVec);
      LoadedElements.push_back(makeExtractElement(B, TargetElemTy, LoadVec,
                                                  ElementIndexInArrayElem));
    }
    return buildVectorFromLoadedElements(B, TargetType, LoadedElements);
  }

  // Loads elements from an array and constructs a vector.
  Value *loadVectorFromArray(IRBuilder<> &B, FixedVectorType *TargetType,
                             Value *Source, Align OriginalAlign) {
    // Load each element of the array.
    SmallVector<Value *, 4> LoadedElements;
    std::array<Type *, 2> Types = {Source->getType(), Source->getType()};
    const DataLayout &DL = B.getDataLayout();
    uint64_t ElemSize = DL.getTypeAllocSize(TargetType->getElementType());
    for (unsigned I = 0, E = TargetType->getNumElements(); I < E; ++I) {
      // Create a GEP to access the i-th element of the array.
      std::array<Value *, 4> Args = {B.getInt1(/*Inbounds=*/false), Source,
                                     B.getInt32(0),
                                     ConstantInt::get(B.getInt32Ty(), I)};
      auto *ElementPtr = B.CreateIntrinsic(Intrinsic::spv_gep, {Types}, {Args});
      GR->buildAssignPtr(B, TargetType->getElementType(), ElementPtr);

      // Load the value from the element pointer.
      LoadInst *Load = B.CreateLoad(TargetType->getElementType(), ElementPtr);
      Load->setAlignment(commonAlignment(OriginalAlign, I * ElemSize));
      buildAssignType(B, TargetType->getElementType(), Load);
      LoadedElements.push_back(Load);
    }
    return buildVectorFromLoadedElements(B, TargetType, LoadedElements);
  }

  // Stores elements from a vector into a matrix (an array of vectors).
  void storeMatrixArrayFromVector(IRBuilder<> &B, Value *SrcVector,
                                  Value *DstArrayPtr, ArrayType *ArrTy,
                                  Align Alignment) {
    auto *SrcVecTy = cast<FixedVectorType>(SrcVector->getType());
    auto *ArrElemVecTy = cast<FixedVectorType>(ArrTy->getElementType());
    Type *ElemTy = ArrElemVecTy->getElementType();
    unsigned ScalarsPerArrayElement = ArrElemVecTy->getNumElements();
    unsigned SrcNumElements = SrcVecTy->getNumElements();
    assert(
        SrcNumElements % ScalarsPerArrayElement == 0 &&
        "Source vector size must be a multiple of array element vector size");

    std::array<Type *, 2> Types = {DstArrayPtr->getType(),
                                   DstArrayPtr->getType()};
    const DataLayout &DL = B.getDataLayout();
    uint64_t ArrElemVecSize = DL.getTypeAllocSize(ArrElemVecTy);

    for (unsigned I = 0; I < SrcNumElements; I += ScalarsPerArrayElement) {
      unsigned ArrayIndex = I / ScalarsPerArrayElement;
      // Create a GEP to access the array element.
      std::array<Value *, 4> Args = {
          B.getInt1(/*Inbounds=*/false), DstArrayPtr, B.getInt32(0),
          ConstantInt::get(B.getInt32Ty(), ArrayIndex)};
      auto *ElementPtr = B.CreateIntrinsic(Intrinsic::spv_gep, {Types}, {Args});
      GR->buildAssignPtr(B, ArrElemVecTy, ElementPtr);

      // Extract scalar elements from the source vector for this array slot.
      SmallVector<Value *, 4> Elements;
      for (unsigned J = 0; J < ScalarsPerArrayElement; ++J)
        Elements.push_back(makeExtractElement(B, ElemTy, SrcVector, I + J));

      // Build a vector from the extracted elements and store it.
      Value *Vec = buildVectorFromLoadedElements(B, ArrElemVecTy, Elements);
      StoreInst *SI = B.CreateStore(Vec, ElementPtr);
      SI->setAlignment(commonAlignment(Alignment, ArrayIndex * ArrElemVecSize));
    }
  }

  // Stores elements from a vector into an array.
  void storeArrayFromVector(IRBuilder<> &B, Value *SrcVector,
                            Value *DstArrayPtr, ArrayType *ArrTy,
                            Align Alignment) {
    auto *VecTy = cast<FixedVectorType>(SrcVector->getType());
    Type *ElemTy = ArrTy->getElementType();

    // Ensure the element types of the array and vector are the same.
    assert(VecTy->getElementType() == ElemTy &&
           "Element types of array and vector must be the same.");
    std::array<Type *, 2> Types = {DstArrayPtr->getType(),
                                   DstArrayPtr->getType()};
    const DataLayout &DL = B.getDataLayout();
    uint64_t ElemSize = DL.getTypeAllocSize(ElemTy);

    for (unsigned I = 0, E = VecTy->getNumElements(); I < E; ++I) {
      // Create a GEP to access the i-th element of the array.
      std::array<Value *, 4> Args = {B.getInt1(/*Inbounds=*/false), DstArrayPtr,
                                     B.getInt32(0),
                                     ConstantInt::get(B.getInt32Ty(), I)};
      auto *ElementPtr = B.CreateIntrinsic(Intrinsic::spv_gep, {Types}, {Args});
      GR->buildAssignPtr(B, ElemTy, ElementPtr);

      // Extract the element from the vector and store it.
      bool CanUseAnyVectorRank = TM.getSubtargetImpl()->canUseExtension(
          SPIRV::Extension::SPV_EXT_long_vector);
      Value *Element = (E == 1 && !CanUseAnyVectorRank)
                           ? SrcVector
                           : makeExtractElement(B, ElemTy, SrcVector, I);
      StoreInst *SI = B.CreateStore(Element, ElementPtr);
      SI->setAlignment(commonAlignment(Alignment, I * ElemSize));
    }
  }

  // Replaces the load instruction to get rid of the ptrcast used as source
  // operand.
  void transformLoad(IRBuilder<> &B, LoadInst *LI, Value *CastedOperand,
                     Value *OriginalOperand) {
    Type *ToTy = GR->findDeducedElementType(CastedOperand);
    B.SetInsertPoint(LI);

    Value *Output =
        buildLegalizedLoad(B, ToTy, OriginalOperand, LI, CastedOperand);
    if (!Output)
      return;

    GR->replaceAllUsesWith(LI, Output, /* DeleteOld= */ true);
    DeadInstructions.push_back(LI);
  }

  // Creates an spv_insertelt instruction (equivalent to llvm's insertelement).
  Value *makeInsertElement(IRBuilder<> &B, Value *Vector, Value *Element,
                           unsigned Index) {
    Type *Int32Ty = Type::getInt32Ty(B.getContext());
    SmallVector<Type *, 4> Types = {Vector->getType(), Vector->getType(),
                                    Element->getType(), Int32Ty};
    SmallVector<Value *> Args = {Vector, Element, B.getInt32(Index)};
    Value *NewI = B.CreateIntrinsic(Intrinsic::spv_insertelt, {Types}, {Args});
    buildAssignType(B, Vector->getType(), NewI);
    return NewI;
  }

  // Creates an spv_extractelt instruction (equivalent to llvm's
  // extractelement).
  Value *makeExtractElement(IRBuilder<> &B, Type *ElementType, Value *Vector,
                            unsigned Index) {
    Type *Int32Ty = Type::getInt32Ty(B.getContext());
    SmallVector<Type *, 3> Types = {ElementType, Vector->getType(), Int32Ty};
    SmallVector<Value *> Args = {Vector, B.getInt32(Index)};
    Value *NewI = B.CreateIntrinsic(Intrinsic::spv_extractelt, {Types}, {Args});
    buildAssignType(B, ElementType, NewI);
    return NewI;
  }

  // Extracts scalar element |Index| from |Vector|. A <1 x T> vector shares its
  // SPIR-V type with the scalar T, so a plain extractelement would be invalid;
  // bridge it with spv_bitcast instead.
  Value *extractScalarFromVector(IRBuilder<> &B, Value *Vector,
                                 unsigned Index) {
    auto *VecTy = cast<FixedVectorType>(Vector->getType());
    Type *ElemTy = VecTy->getElementType();
    if (VecTy->getNumElements() == 1) {
      Value *Scalar =
          B.CreateIntrinsic(Intrinsic::spv_bitcast, {ElemTy, VecTy}, {Vector});
      buildAssignType(B, ElemTy, Scalar);
      return Scalar;
    }
    return makeExtractElement(B, ElemTy, Vector, Index);
  }

  // Stores the given Src vector operand into the Dst vector, adjusting the size
  // if required.
  Value *storeVectorFromVector(IRBuilder<> &B, Value *Src, Value *Dst,
                               Align Alignment) {
    FixedVectorType *SrcType = cast<FixedVectorType>(Src->getType());
    FixedVectorType *DstType =
        cast<FixedVectorType>(GR->findDeducedElementType(Dst));
    auto dstNumElements = DstType->getNumElements();
    auto srcNumElements = SrcType->getNumElements();

    // if the element type differs, it is a bitcast.
    if (DstType->getElementType() != SrcType->getElementType()) {
      // Support bitcast between vectors of different sizes only if
      // the total bitwidth is the same.
      [[maybe_unused]] auto dstBitWidth =
          DstType->getElementType()->getScalarSizeInBits() * dstNumElements;
      [[maybe_unused]] auto srcBitWidth =
          SrcType->getElementType()->getScalarSizeInBits() * srcNumElements;
      assert(dstBitWidth == srcBitWidth &&
             "Unsupported bitcast between vectors of different sizes.");

      Src =
          B.CreateIntrinsic(Intrinsic::spv_bitcast, {DstType, SrcType}, {Src});
      buildAssignType(B, DstType, Src);

      StoreInst *SI = B.CreateStore(Src, Dst);
      SI->setAlignment(Alignment);
      return SI;
    }

    assert(DstType->getNumElements() >= SrcType->getNumElements());
    LoadInst *LI = B.CreateLoad(DstType, Dst);
    LI->setAlignment(Alignment);
    Value *OldValues = LI;
    buildAssignType(B, OldValues->getType(), OldValues);

    for (unsigned I = 0; I < SrcType->getNumElements(); ++I) {
      Value *Element = extractScalarFromVector(B, Src, I);
      OldValues = makeInsertElement(B, OldValues, Element, I);
    }

    StoreInst *SI = B.CreateStore(OldValues, Dst);
    SI->setAlignment(Alignment);
    return SI;
  }

  // Builds a legalized store to a pointer, drilling down through
  // memory layouts to find a compatible type.
  void buildLegalizedStore(IRBuilder<> &B, Value *Src, Value *Dst,
                           Align Alignment, Value *CastedPtr,
                           Instruction *IllegalStore) {
    auto ResultOpt = getPointerToFirstCompatibleType(B, Dst, Dst->getType(),
                                                     Src->getType(), true);
    if (!ResultOpt) {
      if (tryReinterpretStore(B, Src->getType(), Dst, CastedPtr, Src, Alignment,
                              IllegalStore))
        return;
      llvm_unreachable("Failed to store to aggregate: "
                       "Could not find compatible memory layout.");
    }
    auto [GEP, CurrentTy] = *ResultOpt;

    auto *DAT = dyn_cast<ArrayType>(CurrentTy);
    auto *DVT = dyn_cast<FixedVectorType>(CurrentTy);
    auto *SVT = dyn_cast<FixedVectorType>(Src->getType());
    auto *DMAT =
        DAT ? dyn_cast<FixedVectorType>(DAT->getElementType()) : nullptr;

    if (Src->getType() == CurrentTy) {
      StoreInst *SI = B.CreateStore(Src, GEP);
      SI->setAlignment(Alignment);
      return;
    }
    if (DVT && !SVT) {
      Value *Result = B.CreateIntrinsic(Intrinsic::spv_bitcast,
                                        {CurrentTy, Src->getType()}, {Src});
      buildAssignType(B, CurrentTy, Result);
      StoreInst *SI = B.CreateStore(Result, GEP);
      SI->setAlignment(Alignment);
      return;
    }
    if (DVT && SVT) {
      storeVectorFromVector(B, Src, GEP, Alignment);
      return;
    }
    if (DAT && SVT && SVT->getElementType() == DAT->getElementType()) {
      storeArrayFromVector(B, Src, GEP, DAT, Alignment);
      return;
    }
    if (DMAT && SVT && DMAT->getElementType() == SVT->getElementType()) {
      storeMatrixArrayFromVector(B, Src, GEP, DAT, Alignment);
      return;
    }

    llvm_unreachable("Failed to store to aggregate.");
  }

  // Transforms a store instruction (or SPV intrinsic) using a ptrcast as
  // operand into a valid logical SPIR-V store with no ptrcast.
  void transformStore(IRBuilder<> &B, Instruction *IllegalStore, Value *Src,
                      Value *Dst, Value *CastedOperand, Align Alignment) {
    B.SetInsertPoint(IllegalStore);
    buildLegalizedStore(B, Src, Dst, Alignment, CastedOperand, IllegalStore);
    DeadInstructions.push_back(IllegalStore);
  }

  void legalizePointerCast(IntrinsicInst *II) {
    Value *CastedOperand = II;
    Value *OriginalOperand = II->getOperand(0);

    IRBuilder<> B(*II->getModule());
    SmallVector<Instruction *> Users(II->users());
    for (Instruction *User : Users) {
      if (LoadInst *LI = dyn_cast<LoadInst>(User)) {
        transformLoad(B, LI, CastedOperand, OriginalOperand);
        continue;
      }

      if (StoreInst *SI = dyn_cast<StoreInst>(User)) {
        transformStore(B, SI, SI->getValueOperand(), OriginalOperand,
                       CastedOperand, SI->getAlign());
        continue;
      }

      if (IntrinsicInst *Intrin = dyn_cast<IntrinsicInst>(User)) {
        if (Intrin->getIntrinsicID() == Intrinsic::spv_assign_ptr_type) {
          DeadInstructions.push_back(Intrin);
          continue;
        }

        if (Intrin->getIntrinsicID() == Intrinsic::spv_gep) {
          GR->replaceAllUsesWith(CastedOperand, OriginalOperand,
                                 /* DeleteOld= */ false);
          continue;
        }

        if (Intrin->getIntrinsicID() == Intrinsic::spv_store) {
          Align Alignment;
          if (ConstantInt *C = dyn_cast<ConstantInt>(Intrin->getOperand(3)))
            Alignment = Align(C->getZExtValue());
          transformStore(B, Intrin, Intrin->getArgOperand(0), OriginalOperand,
                         CastedOperand, Alignment);
          continue;
        }
      }

      llvm_unreachable("Unsupported ptrcast user. Please fix.");
    }

    DeadInstructions.push_back(II);
  }

public:
  SPIRVLegalizePointerCastImpl(const SPIRVTargetMachine &TM) : TM(TM) {}

  bool run(Function &F) {
    const SPIRVSubtarget &ST = TM.getSubtarget<SPIRVSubtarget>(F);
    GR = ST.getSPIRVGlobalRegistry();
    DeadInstructions.clear();

    std::vector<IntrinsicInst *> WorkList;
    for (auto &BB : F) {
      for (auto &I : BB) {
        auto *II = dyn_cast<IntrinsicInst>(&I);
        if (II && II->getIntrinsicID() == Intrinsic::spv_ptrcast)
          WorkList.push_back(II);
      }
    }

    for (IntrinsicInst *II : WorkList)
      legalizePointerCast(II);

    for (Instruction *I : DeadInstructions) {
      GR->removeAssignPtrTypeInstr(I);
      I->eraseFromParent();
    }

    return DeadInstructions.size() != 0;
  }

private:
  const SPIRVTargetMachine &TM;
  SPIRVGlobalRegistry *GR = nullptr;
  std::vector<Instruction *> DeadInstructions;
};

class SPIRVLegalizePointerCastLegacy : public FunctionPass {
public:
  static char ID;
  SPIRVLegalizePointerCastLegacy(const SPIRVTargetMachine &TM)
      : FunctionPass(ID), TM(TM) {}

  bool runOnFunction(Function &F) override {
    return SPIRVLegalizePointerCastImpl(TM).run(F);
  }

private:
  const SPIRVTargetMachine &TM;
};
} // namespace

PreservedAnalyses
SPIRVLegalizePointerCastPass::run(Function &F, FunctionAnalysisManager &AM) {
  return SPIRVLegalizePointerCastImpl(TM).run(F) ? PreservedAnalyses::none()
                                                 : PreservedAnalyses::all();
}

char SPIRVLegalizePointerCastLegacy::ID = 0;
INITIALIZE_PASS(SPIRVLegalizePointerCastLegacy, "spirv-legalize-pointer-cast",
                "SPIRV legalize pointer cast pass", false, false)

FunctionPass *llvm::createSPIRVLegalizePointerCastPass(SPIRVTargetMachine *TM) {
  return new SPIRVLegalizePointerCastLegacy(*TM);
}
