//===- SPIRVLowerByteAddressBuffer.cpp - Lower raw buffer accesses --------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Lower typed raw-buffer accesses to load/stores. If SPIRV untyped pointers are
// supported, emit them directly at the specified byte offset.
//
// With typed pointers, create a view of the binding as a runtime array of
// the accessed type when the offset's alignment permits. Scalarize vectors
// as we can't necessarilly prove the offset is a multiple of the vector size.
//
// As a side note, since Byte address buffers lower to logical pointers
// in StorageBuffer storage class in SPIRV, we interpret "alignment" as
// relative to the buffer base.
// For example, in Vulkan, the minimum alignment of the buffer base is
// implementation dependent.
//
//===----------------------------------------------------------------------===//

#include "MCTargetDesc/SPIRVBaseInfo.h"
#include "SPIRV.h"
#include "SPIRVSubtarget.h"
#include "SPIRVTargetMachine.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/IntrinsicsSPIRV.h"
#include "llvm/IR/Metadata.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Transforms/Utils/Local.h"

using namespace llvm;

#define DEBUG_TYPE "spirv-lower-byte-address-buffer"

namespace {
class LowerByteAddressBuffer {
  Module &M;
  const DataLayout &DL;
  bool UseUntypedPointers;
  DenseMap<std::pair<IntrinsicInst *, Type *>, Value *> Views;

  Value *getPointer(IRBuilder<> &B, IntrinsicInst &Access, Type *Ty,
                    Value *Offset, Align Alignment) {
    Value *Handle = Access.getArgOperand(0);
    auto *HandleFromBinding = dyn_cast<IntrinsicInst>(Handle);
    if (!UseUntypedPointers && HandleFromBinding &&
        HandleFromBinding->getIntrinsicID() ==
            Intrinsic::spv_resource_handlefrombinding_mdname &&
        Alignment >= DL.getABITypeAlign(Ty)) {
      Value *&View = Views[{HandleFromBinding, Ty}];
      if (!View) {
        LLVMContext &Ctx = M.getContext();
        auto *NameMD = cast<MDNode>(
            cast<MetadataAsValue>(HandleFromBinding->getArgOperand(4))
                ->getMetadata());
        StringRef Name = cast<MDString>(NameMD->getOperand(0))->getString();
        auto *HandleTy = cast<TargetExtType>(Handle->getType());
        auto *ViewTy = TargetExtType::get(
            Ctx, "spirv.VulkanBuffer", {ArrayType::get(Ty, 0)},
            {SPIRV::StorageClass::StorageBuffer, HandleTy->getIntParameter(1)});
        std::string TypeName;
        raw_string_ostream OS(TypeName);
        Ty->print(OS);
        std::string ViewName =
            (Twine(".resource.view.") +
             Twine(cast<ConstantInt>(HandleFromBinding->getArgOperand(0))
                       ->getZExtValue()) +
             "." +
             Twine(cast<ConstantInt>(HandleFromBinding->getArgOperand(1))
                       ->getZExtValue()) +
             "." + TypeName + "." +
             (HandleTy->getIntParameter(1) ? "rw." : "ro.") + Name)
                .str();
        IRBuilder<> ViewBuilder(HandleFromBinding);
        SmallVector<Value *> Args(HandleFromBinding->args());
        Args[4] = MetadataAsValue::get(
            Ctx, MDNode::get(Ctx, MDString::get(Ctx, ViewName)));
        View = ViewBuilder.CreateIntrinsic(
            Intrinsic::spv_resource_handlefrombinding_mdname, {ViewTy}, Args);
      }
      Handle = View;
      uint64_t Size = DL.getTypeAllocSize(Ty).getFixedValue();
      assert(isPowerOf2_64(Size) && "Expected a power-of-two scalar size");
      Offset = B.CreateLShr(Offset, Log2_64(Size));
    }
    Type *PtrTy = PointerType::get(M.getContext(), 11);
    return B.CreateIntrinsic(Intrinsic::spv_resource_getpointer,
                             {PtrTy, Handle->getType(), Offset->getType()},
                             {Handle, Offset});
  }

  Value *lowerAccess(IRBuilder<> &B, IntrinsicInst &Access, Type *Ty,
                     Value *Offset, Align Alignment, Value *Stored = nullptr) {
    assert(!Ty->isAggregateType() &&
           "Raw buffer accesses must be scalar or vector");
    auto *VT = dyn_cast<FixedVectorType>(Ty);
    if (VT && !UseUntypedPointers) {
      Value *Result = PoisonValue::get(Ty);
      Type *ElementTy = VT->getElementType();
      uint64_t Stride = DL.getTypeAllocSize(ElementTy).getFixedValue();
      for (unsigned I = 0; I != VT->getNumElements(); ++I) {
        uint64_t ByteOffset = I * Stride;
        Value *ElementOffset = B.CreateAdd(Offset, B.getInt32(ByteOffset));
        Value *Element = Stored ? B.CreateExtractElement(Stored, I) : nullptr;
        Element = lowerAccess(B, Access, ElementTy, ElementOffset,
                              commonAlignment(Alignment, ByteOffset), Element);
        if (!Stored)
          Result = B.CreateInsertElement(Result, Element, I);
      }
      return Result;
    }
    Value *Pointer = getPointer(B, Access, Ty, Offset, Alignment);
    if (Stored)
      return B.CreateAlignedStore(Stored, Pointer, Alignment);
    return B.CreateAlignedLoad(Ty, Pointer, Alignment);
  }

public:
  LowerByteAddressBuffer(Module &M, bool UseUntypedPointers)
      : M(M), DL(M.getDataLayout()), UseUntypedPointers(UseUntypedPointers) {}

  bool run() {
    bool Changed = false;
    for (Function &F : M) {
      Views.clear();
      // TODO: Handle BAB atomics separately, preserving their full scalar
      // width.
      SmallVector<IntrinsicInst *> Accesses;
      for (Instruction &I : instructions(F))
        if (auto *II = dyn_cast<IntrinsicInst>(&I))
          if (II->getIntrinsicID() == Intrinsic::spv_resource_load_rawbuffer ||
              II->getIntrinsicID() == Intrinsic::spv_resource_store_rawbuffer)
            Accesses.push_back(II);
      Changed |= !Accesses.empty();
      for (IntrinsicInst *Access : Accesses) {
        bool IsLoad =
            Access->getIntrinsicID() == Intrinsic::spv_resource_load_rawbuffer;
        Value *Stored = IsLoad ? nullptr : Access->getArgOperand(2);
        Type *Ty = IsLoad ? Access->getType() : Stored->getType();
        // Vulkan storage buffer pointers are logical, and the minimum buffer
        // base alignment is implementation-dependent. We can therefore emit
        // native 64-bit accesses given a suitably aligned byte offset.
        // Other environments may provide weaker guarantees and require
        // splitting 64-bit accesses, tbd.
        assert((Ty->getScalarSizeInBits() <= 32 ||
                M.getTargetTriple().isVulkanOS()) &&
               "Native 64-bit raw buffer accesses require a Vulkan target");
        Align Alignment(cast<ConstantInt>(Access->getArgOperand(IsLoad ? 2 : 3))
                            ->getZExtValue());
        IRBuilder<> B(Access);
        Value *Handle = Access->getArgOperand(0);
        Value *Result = lowerAccess(B, *Access, Ty, Access->getArgOperand(1),
                                    Alignment, Stored);
        if (IsLoad)
          Access->replaceAllUsesWith(Result);
        Access->eraseFromParent();
        RecursivelyDeleteTriviallyDeadInstructions(Handle);
      }
    }
    return Changed;
  }
};
} // namespace

static bool useUntypedPointers(const SPIRVTargetMachine &TM) {
  return TM.getSubtargetImpl()->canUseUntypedPointers(
      SPIRV::StorageClass::StorageBuffer);
}

PreservedAnalyses
SPIRVLowerByteAddressBufferPass::run(Module &M, ModuleAnalysisManager &) {
  return LowerByteAddressBuffer(M, useUntypedPointers(TM)).run()
             ? PreservedAnalyses::none()
             : PreservedAnalyses::all();
}

namespace {
class SPIRVLowerByteAddressBufferLegacy : public ModulePass {
  const SPIRVTargetMachine *TM = nullptr;

public:
  static char ID;
  SPIRVLowerByteAddressBufferLegacy(const SPIRVTargetMachine *TM = nullptr)
      : ModulePass(ID), TM(TM) {}
  bool runOnModule(Module &M) override {
    return LowerByteAddressBuffer(M, useUntypedPointers(*TM)).run();
  }
};
char SPIRVLowerByteAddressBufferLegacy::ID = 0;
} // namespace

INITIALIZE_PASS(SPIRVLowerByteAddressBufferLegacy, DEBUG_TYPE,
                "SPIRV Lower ByteAddressBuffer", false, false)

ModulePass *llvm::createSPIRVLowerByteAddressBufferLegacyPass(
    const SPIRVTargetMachine *TM) {
  return new SPIRVLowerByteAddressBufferLegacy(TM);
}
