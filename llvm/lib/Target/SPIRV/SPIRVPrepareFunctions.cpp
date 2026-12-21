//===-- SPIRVPrepareFunctions.cpp - modify function signatures --*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This pass modifies function signatures containing aggregate arguments
// and/or return value before IRTranslator. Information about the original
// signatures is stored in metadata. It is used during call lowering to
// restore correct SPIR-V types of function arguments and return values.
// This pass also substitutes some llvm intrinsic calls with calls to newly
// generated functions (as the Khronos LLVM/SPIR-V Translator does).
//
// NOTE: this pass is a module-level one due to the necessity to modify
// GVs/functions.
//
//===----------------------------------------------------------------------===//

#include "SPIRV.h"
#include "SPIRVBuiltins.h"
#include "SPIRVSubtarget.h"
#include "SPIRVTargetMachine.h"
#include "SPIRVUtils.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Analysis/ConstantFolding.h"
#include "llvm/Analysis/TargetTransformInfo.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/CodeGen/IntrinsicLowering.h"
#include "llvm/IR/AttributeMask.h"
#include "llvm/IR/DiagnosticInfo.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/IntrinsicsSPIRV.h"
#include "llvm/InitializePasses.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/Transforms/Utils/Local.h"
#include "llvm/Transforms/Utils/LowerMemIntrinsics.h"
#include "llvm/Transforms/Utils/MetadataUtils.h"
#include <regex>

using namespace llvm;

namespace {

class SPIRVPrepareFunctionsImpl {
  const SPIRVTargetMachine &TM;
  function_ref<const TargetTransformInfo &(Function &)> GetTTI;
  bool substituteIntrinsicCalls(Function *F);
  bool substituteAbortKHRCalls(Function *F);
  bool terminateBlocksAfterTrap(Module &M, Intrinsic::ID IID);
  Function *removeAggregateTypesFromSignature(Function *F);
  bool removeAggregateTypesFromCalls(Function *F);

public:
  SPIRVPrepareFunctionsImpl(
      const SPIRVTargetMachine &TM,
      function_ref<const TargetTransformInfo &(Function &)> GetTTI)
      : TM(TM), GetTTI(GetTTI) {}
  bool runOnModule(Module &M);
};

class SPIRVPrepareFunctionsLegacy : public ModulePass {
  const SPIRVTargetMachine &TM;

public:
  static char ID;
  SPIRVPrepareFunctionsLegacy(const SPIRVTargetMachine &TM)
      : ModulePass(ID), TM(TM) {}

  bool runOnModule(Module &M) override {
    auto GetTTI = [this](Function &F) -> const TargetTransformInfo & {
      return getAnalysis<TargetTransformInfoWrapperPass>().getTTI(F);
    };
    return SPIRVPrepareFunctionsImpl(TM, GetTTI).runOnModule(M);
  }

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.addRequired<TargetTransformInfoWrapperPass>();
  }

  StringRef getPassName() const override { return "SPIRV prepare functions"; }
};
} // namespace

char SPIRVPrepareFunctionsLegacy::ID = 0;

INITIALIZE_PASS_BEGIN(SPIRVPrepareFunctionsLegacy, "spirv-prepare-functions",
                      "SPIRV prepare functions", false, false)
INITIALIZE_PASS_DEPENDENCY(TargetTransformInfoWrapperPass)
INITIALIZE_PASS_END(SPIRVPrepareFunctionsLegacy, "spirv-prepare-functions",
                    "SPIRV prepare functions", false, false)

static std::string lowerLLVMIntrinsicName(IntrinsicInst *II) {
  Function *IntrinsicFunc = II->getCalledFunction();
  assert(IntrinsicFunc && "Missing function");
  std::string FuncName = IntrinsicFunc->getName().str();
  llvm::replace(FuncName, '.', '_');
  FuncName = "spirv." + FuncName;
  return FuncName;
}

static Function *getOrCreateFunction(Module *M, Type *RetTy,
                                     ArrayRef<Type *> ArgTypes,
                                     StringRef Name) {
  FunctionType *FT = FunctionType::get(RetTy, ArgTypes, false);
  Function *F = M->getFunction(Name);
  if (F && F->getFunctionType() == FT)
    return F;
  Function *NewF = Function::Create(FT, GlobalValue::ExternalLinkage, Name, M);
  if (F)
    NewF->setDSOLocal(F->isDSOLocal());
  NewF->setCallingConv(CallingConv::SPIR_FUNC);
  return NewF;
}

// Rewrites a memset with constant value and length as a copy from a constant
// global array.
static bool lowerConstantMemSet(MemSetInst *MSI, const SPIRVSubtarget &STI) {
  auto *Val = dyn_cast<Constant>(MSI->getValue());
  auto *Len = dyn_cast<ConstantInt>(MSI->getLength());
  if (!Val || !Len)
    return false;
  if (Len->isZero() || (isa<UndefValue>(Val) && !MSI->isVolatile())) {
    MSI->eraseFromParent();
    return true;
  }
  // Undef bytes may be refined to zeros.
  if (isa<UndefValue>(Val))
    Val = Constant::getNullValue(Val->getType());
  uint64_t Num = Len->getZExtValue();
  auto *ArrTy = ArrayType::get(Val->getType(), Num);
  Constant *Init =
      Val->isNullValue()
          ? Constant::getNullValue(ArrTy)
          : ConstantArray::get(ArrTy, SmallVector<Constant *>(Num, Val));
  // Vulkan rejects initializers on UniformConstant variables.
  unsigned AS = STI.isShader() ? SPIRVAS::Private : SPIRVAS::UniformConstant;
  auto *GV = new GlobalVariable(*MSI->getModule(), ArrTy, /*isConstant=*/true,
                                GlobalValue::InternalLinkage, Init, "", nullptr,
                                GlobalValue::NotThreadLocal, AS);
  MaybeAlign Align = MSI->getDestAlign();
  GV->setAlignment(Align);
  IRBuilder<> IRB(MSI);
  IRB.CreateMemTransferInst(MSI->getIntrinsicID() == Intrinsic::memset_inline
                                ? Intrinsic::memcpy_inline
                                : Intrinsic::memcpy,
                            MSI->getDest(), Align, GV, Align, Len,
                            MSI->isVolatile(), MSI->getAAMetadata());
  MSI->eraseFromParent();
  return true;
}

static bool lowerIntrinsicToFunction(IntrinsicInst *Intrinsic,
                                     const TargetTransformInfo &TTI) {
  // An intrinsic with a metadata argument has no SPIR-V lowering and can't be
  // turned into a function.
  if (any_of(Intrinsic->args(), IsaPred<MetadataAsValue>)) {
    const Function *F = Intrinsic->getFunction();
    F->getContext().diagnose(DiagnosticInfoUnsupported(
        *F,
        "cannot lower the intrinsic '" +
            Intrinsic->getCalledFunction()->getName() +
            "' that takes a metadata argument",
        Intrinsic->getDebugLoc()));
    if (!Intrinsic->getType()->isVoidTy())
      Intrinsic->replaceAllUsesWith(PoisonValue::get(Intrinsic->getType()));
    Intrinsic->eraseFromParent();
    return true;
  }

  Module *M = Intrinsic->getModule();
  std::string FuncName = lowerLLVMIntrinsicName(Intrinsic);
  if (Intrinsic->isVolatile())
    FuncName += ".volatile";
  // Redirect @llvm.intrinsic.* call to @spirv.llvm_intrinsic_*
  Function *F = M->getFunction(FuncName);
  if (F) {
    Intrinsic->setCalledFunction(F);
    return true;
  }
  FunctionCallee FC =
      M->getOrInsertFunction(FuncName, Intrinsic->getFunctionType());
  auto IntrinsicID = Intrinsic->getIntrinsicID();
  Intrinsic->setCalledFunction(FC);
  F = cast<Function>(FC.getCallee());
  F->setAttributes(Intrinsic->getAttributes());

  switch (IntrinsicID) {
  case Intrinsic::memset: {
    auto *MSI = static_cast<MemSetInst *>(Intrinsic);
    Argument *Dest = F->getArg(0);
    Argument *Val = F->getArg(1);
    Argument *Len = F->getArg(2);
    Argument *IsVolatile = F->getArg(3);
    Dest->setName("dest");
    Val->setName("val");
    Len->setName("len");
    IsVolatile->setName("isvolatile");
    BasicBlock *EntryBB = BasicBlock::Create(M->getContext(), "entry", F);
    IRBuilder<> IRB(EntryBB);
    auto *MemSet = IRB.CreateMemSet(Dest, Val, Len, MSI->getDestAlign(),
                                    MSI->isVolatile());
    IRB.CreateRetVoid();
    expandMemSetAsLoop(cast<MemSetInst>(MemSet), TTI);
    MemSet->eraseFromParent();
    break;
  }
  case Intrinsic::bswap: {
    BasicBlock *EntryBB = BasicBlock::Create(M->getContext(), "entry", F);
    IRBuilder<> IRB(EntryBB);
    CallInst *BSwap = IRB.CreateIntrinsicWithoutFolding(
        Intrinsic::bswap, Intrinsic->getType(), F->getArg(0));
    IRB.CreateRet(BSwap);
    IntrinsicLowering IL(M->getDataLayout());
    IL.LowerIntrinsicCall(BSwap);
    break;
  }
  default:
    break;
  }
  return true;
}

static std::string getAnnotation(Value *AnnoVal, Value *OptAnnoVal) {
  if (auto *Ref = dyn_cast_or_null<GetElementPtrInst>(AnnoVal))
    AnnoVal = Ref->getOperand(0);
  if (auto *Ref = dyn_cast_or_null<BitCastInst>(OptAnnoVal))
    OptAnnoVal = Ref->getOperand(0);

  std::string Anno;
  if (auto *C = dyn_cast_or_null<Constant>(AnnoVal)) {
    StringRef Str;
    if (getConstantStringInfo(C, Str))
      Anno = Str;
  }
  // handle optional annotation parameter in a way that Khronos Translator do
  // (collect integers wrapped in a struct)
  if (auto *C = dyn_cast_or_null<Constant>(OptAnnoVal);
      C && C->getNumOperands()) {
    Value *MaybeStruct = C->getOperand(0);
    if (auto *Struct = dyn_cast<ConstantStruct>(MaybeStruct)) {
      for (unsigned I = 0, E = Struct->getNumOperands(); I != E; ++I) {
        if (auto *CInt = dyn_cast<ConstantInt>(Struct->getOperand(I)))
          Anno += (I == 0 ? ": " : ", ") +
                  std::to_string(CInt->getType()->getIntegerBitWidth() == 1
                                     ? CInt->getZExtValue()
                                     : CInt->getSExtValue());
      }
    } else if (auto *Struct = dyn_cast<ConstantAggregateZero>(MaybeStruct)) {
      // { i32 i32 ... } zeroinitializer
      for (unsigned I = 0, E = Struct->getType()->getStructNumElements();
           I != E; ++I)
        Anno += I == 0 ? ": 0" : ", 0";
    }
  }
  return Anno;
}

static SmallVector<Metadata *> parseAnnotation(Value *I,
                                               const std::string &Anno,
                                               LLVMContext &Ctx,
                                               Type *Int32Ty) {
  // Try to parse the annotation string according to the following rules:
  // annotation := ({kind} | {kind:value,value,...})+
  // kind := number
  // value := number | string
  static const std::regex R(
      "\\{(\\d+)(?:[:,](\\d+|\"[^\"]*\")(?:,(\\d+|\"[^\"]*\"))*)?\\}");
  SmallVector<Metadata *> MDs;
  int Pos = 0;
  for (std::sregex_iterator
           It = std::sregex_iterator(Anno.begin(), Anno.end(), R),
           ItEnd = std::sregex_iterator();
       It != ItEnd; ++It) {
    if (It->position() != Pos)
      return SmallVector<Metadata *>{};
    Pos = It->position() + It->length();
    std::smatch Match = *It;
    SmallVector<Metadata *> MDsItem;
    for (std::size_t i = 1; i < Match.size(); ++i) {
      std::ssub_match SMatch = Match[i];
      std::string Item = SMatch.str();
      if (Item.length() == 0)
        break;
      if (Item[0] == '"') {
        Item = Item.substr(1, Item.length() - 2);
        // Acceptable format of the string snippet is:
        static const std::regex RStr("^(\\d+)(?:,(\\d+))*$");
        if (std::smatch MatchStr; std::regex_match(Item, MatchStr, RStr)) {
          for (std::size_t SubIdx = 1; SubIdx < MatchStr.size(); ++SubIdx)
            if (std::string SubStr = MatchStr[SubIdx].str(); SubStr.length())
              MDsItem.push_back(ConstantAsMetadata::get(
                  ConstantInt::get(Int32Ty, std::stoi(SubStr))));
        } else {
          MDsItem.push_back(MDString::get(Ctx, Item));
        }
      } else if (int32_t Num; llvm::to_integer(StringRef(Item), Num, 10)) {
        MDsItem.push_back(
            ConstantAsMetadata::get(ConstantInt::get(Int32Ty, Num)));
      } else {
        MDsItem.push_back(MDString::get(Ctx, Item));
      }
    }
    if (MDsItem.size() == 0)
      return SmallVector<Metadata *>{};
    MDs.push_back(MDNode::get(Ctx, MDsItem));
  }
  return Pos == static_cast<int>(Anno.length()) ? std::move(MDs)
                                                : SmallVector<Metadata *>{};
}

static void lowerPtrAnnotation(IntrinsicInst *II) {
  LLVMContext &Ctx = II->getContext();
  Type *Int32Ty = Type::getInt32Ty(Ctx);

  // Retrieve an annotation string from arguments.
  Value *PtrArg = nullptr;
  if (auto *BI = dyn_cast<BitCastInst>(II->getArgOperand(0)))
    PtrArg = BI->getOperand(0);
  else
    PtrArg = II->getOperand(0);
  std::string Anno =
      getAnnotation(II->getArgOperand(1),
                    4 < II->arg_size() ? II->getArgOperand(4) : nullptr);

  // Parse the annotation.
  SmallVector<Metadata *> MDs = parseAnnotation(II, Anno, Ctx, Int32Ty);

  // If the annotation string is not parsed successfully we don't know the
  // format used and output it as a general UserSemantic decoration.
  // Otherwise MDs is a Metadata tuple (a decoration list) in the format
  // expected by `spirv.Decorations`.
  if (MDs.size() == 0) {
    auto UserSemantic = ConstantAsMetadata::get(ConstantInt::get(
        Int32Ty, static_cast<uint32_t>(SPIRV::Decoration::UserSemantic)));
    MDs.push_back(MDNode::get(Ctx, {UserSemantic, MDString::get(Ctx, Anno)}));
  }

  // Build the internal intrinsic function.
  IRBuilder<> IRB(II->getParent());
  IRB.SetInsertPoint(II);
  IRB.CreateIntrinsic(
      Intrinsic::spv_assign_decoration, {PtrArg->getType()},
      {PtrArg, MetadataAsValue::get(Ctx, MDNode::get(Ctx, MDs))});
  II->replaceAllUsesWith(II->getOperand(0));
}

static void lowerFunnelShifts(IntrinsicInst *FSHIntrinsic) {
  // Get a separate function - otherwise, we'd have to rework the CFG of the
  // current one. Then simply replace the intrinsic uses with a call to the new
  // function.
  // Generate LLVM IR for  i* @spirv.llvm_fsh?_i* (i* %a, i* %b, i* %c)
  Module *M = FSHIntrinsic->getModule();
  FunctionType *FSHFuncTy = FSHIntrinsic->getFunctionType();
  Type *FSHRetTy = FSHFuncTy->getReturnType();
  const std::string FuncName = lowerLLVMIntrinsicName(FSHIntrinsic);
  Function *FSHFunc =
      getOrCreateFunction(M, FSHRetTy, FSHFuncTy->params(), FuncName);

  if (!FSHFunc->empty()) {
    FSHIntrinsic->setCalledFunction(FSHFunc);
    return;
  }
  BasicBlock *RotateBB = BasicBlock::Create(M->getContext(), "rotate", FSHFunc);
  IRBuilder<> IRB(RotateBB);
  Type *Ty = FSHFunc->getReturnType();
  // Build the actual funnel shift rotate logic.
  // In the comments, "int" is used interchangeably with "vector of int
  // elements".
  FixedVectorType *VectorTy = dyn_cast<FixedVectorType>(Ty);
  Type *IntTy = VectorTy ? VectorTy->getElementType() : Ty;
  unsigned BitWidth = IntTy->getIntegerBitWidth();
  ConstantInt *BitWidthConstant = IRB.getInt({BitWidth, BitWidth});
  Value *BitWidthForInsts =
      VectorTy
          ? IRB.CreateVectorSplat(VectorTy->getNumElements(), BitWidthConstant)
          : BitWidthConstant;
  Value *RotateModVal =
      IRB.CreateURem(/*Rotate*/ FSHFunc->getArg(2), BitWidthForInsts);
  Value *FirstShift = nullptr, *SecShift = nullptr;
  if (FSHIntrinsic->getIntrinsicID() == Intrinsic::fshr) {
    // Shift the less significant number right, the "rotate" number of bits
    // will be 0-filled on the left as a result of this regular shift.
    FirstShift = IRB.CreateLShr(FSHFunc->getArg(1), RotateModVal);
  } else {
    // Shift the more significant number left, the "rotate" number of bits
    // will be 0-filled on the right as a result of this regular shift.
    FirstShift = IRB.CreateShl(FSHFunc->getArg(0), RotateModVal);
  }
  // We want the "rotate" number of the more significant int's LSBs (MSBs) to
  // occupy the leftmost (rightmost) "0 space" left by the previous operation.
  // Therefore, subtract the "rotate" number from the integer bitsize...
  Value *SubRotateVal = IRB.CreateSub(BitWidthForInsts, RotateModVal);
  if (FSHIntrinsic->getIntrinsicID() == Intrinsic::fshr) {
    // ...and left-shift the more significant int by this number, zero-filling
    // the LSBs.
    SecShift = IRB.CreateShl(FSHFunc->getArg(0), SubRotateVal);
  } else {
    // ...and right-shift the less significant int by this number, zero-filling
    // the MSBs.
    SecShift = IRB.CreateLShr(FSHFunc->getArg(1), SubRotateVal);
  }
  // A simple binary addition of the shifted ints yields the final result.
  IRB.CreateRet(IRB.CreateOr(FirstShift, SecShift));

  FSHIntrinsic->setCalledFunction(FSHFunc);
}

static void lowerConstrainedFPCmpIntrinsic(
    ConstrainedFPCmpIntrinsic *ConstrainedCmpIntrinsic,
    SmallVector<Instruction *> &EraseFromParent) {
  if (!ConstrainedCmpIntrinsic)
    return;
  // Extract the floating-point values being compared
  Value *LHS = ConstrainedCmpIntrinsic->getArgOperand(0);
  Value *RHS = ConstrainedCmpIntrinsic->getArgOperand(1);
  FCmpInst::Predicate Pred = ConstrainedCmpIntrinsic->getPredicate();
  IRBuilder<> Builder(ConstrainedCmpIntrinsic);
  Value *FCmp = Builder.CreateFCmp(Pred, LHS, RHS);
  ConstrainedCmpIntrinsic->replaceAllUsesWith(FCmp);
  EraseFromParent.push_back(dyn_cast<Instruction>(ConstrainedCmpIntrinsic));
}

static void lowerExpectAssume(IntrinsicInst *II) {
  // If we cannot use the SPV_KHR_expect_assume extension, then we need to
  // ignore the intrinsic and move on. It should be removed later on by LLVM.
  // Otherwise we should lower the intrinsic to the corresponding SPIR-V
  // instruction.
  // For @llvm.assume we have OpAssumeTrueKHR.
  // For @llvm.expect and @llvm.expect.with.probability we have OpExpectKHR.
  //
  // We need to lower this into a builtin and then the builtin into a SPIR-V
  // instruction.
  if (II->getIntrinsicID() == Intrinsic::assume) {
    Function *F = Intrinsic::getOrInsertDeclaration(
        II->getModule(), Intrinsic::SPVIntrinsics::spv_assume);
    II->setCalledFunction(F);
  } else if (II->getIntrinsicID() == Intrinsic::expect) {
    Function *F = Intrinsic::getOrInsertDeclaration(
        II->getModule(), Intrinsic::SPVIntrinsics::spv_expect,
        {II->getOperand(0)->getType()});
    II->setCalledFunction(F);
  } else if (II->getIntrinsicID() == Intrinsic::expect_with_probability) {
    // OpExpectKHR has no probability operand. Keep the hint only if the
    // expected value is likely, as LowerExpectIntrinsic does for PHIs.
    Value *Res = II->getArgOperand(0);
    double Prob =
        cast<ConstantFP>(II->getArgOperand(2))->getValueAPF().convertToDouble();
    if (Prob > 0.5)
      Res = IRBuilder<>(II).CreateIntrinsic(
          Intrinsic::SPVIntrinsics::spv_expect, {II->getType()},
          {II->getArgOperand(0), II->getArgOperand(1)});
    BasicBlock::iterator BI = II->getIterator();
    ReplaceInstWithValue(BI, Res);
  } else {
    llvm_unreachable("Unknown intrinsic");
  }
}

static bool toSpvLifetimeIntrinsic(IntrinsicInst *II, Intrinsic::ID NewID) {
  auto *LifetimeArg0 = II->getArgOperand(0);

  // If the lifetime argument is a poison value, the intrinsic has no effect.
  if (isa<PoisonValue>(LifetimeArg0)) {
    II->eraseFromParent();
    return true;
  }

  auto *Alloca = dyn_cast<AllocaInst>(LifetimeArg0);
  if (!Alloca || !Alloca->isStaticAlloca()) {
    II->eraseFromParent();
    return true;
  }

  IRBuilder<> Builder(II);
  std::optional<TypeSize> Size =
      Alloca->getAllocationSize(Alloca->getDataLayout());
  Value *SizeVal = Builder.getInt64(Size ? *Size : -1);
  Builder.CreateIntrinsic(NewID, Alloca->getType(), {SizeVal, LifetimeArg0});
  II->eraseFromParent();
  return true;
}

static void
lowerConstrainedFmuladd(IntrinsicInst *II,
                        SmallVector<Instruction *> &EraseFromParent) {
  auto *FPI = cast<ConstrainedFPIntrinsic>(II);
  Value *A = FPI->getArgOperand(0);
  Value *Mul = FPI->getArgOperand(1);
  Value *Add = FPI->getArgOperand(2);
  IRBuilder<> Builder(II->getParent());
  Builder.SetInsertPoint(II);
  std::optional<RoundingMode> Rounding = FPI->getRoundingMode();
  Value *Product = Builder.CreateFMul(A, Mul, II->getName() + ".mul");
  Value *Result = Builder.CreateConstrainedFPBinOp(
      Intrinsic::experimental_constrained_fadd, Product, Add, {},
      II->getName() + ".add", nullptr, Rounding);
  II->replaceAllUsesWith(Result);
  EraseFromParent.push_back(II);
}

// Give a zero minnum/maxnum result the sign llvm.minimum/maximum(num) require.
static Value *fixZeroSign(IRBuilderBase &Builder, bool IsMax, Value *Res,
                          Value *X, Value *Y) {
  Type *Ty = X->getType();
  Value *XSign = Builder.CreateCopySign(ConstantFP::get(Ty, 1.0), X);
  Value *XNeg = Builder.CreateFCmpOLT(XSign, ConstantFP::getZero(Ty));
  Value *Sign = IsMax ? Builder.CreateSelect(XNeg, Y, X)
                      : Builder.CreateSelect(XNeg, X, Y);
  return Builder.CreateCopySign(Res, Sign);
}

// llvm.minimum/llvm.maximum return NaN if either operand is NaN and order -0.0
// before +0.0, whereas OpenCL.std fmin/fmax and GLSL.std.450 NMin/NMax return
// the other operand for a NaN and may return either zero. Expand them like
// SPIRV-LLVM-Translator does, so that both produce the same OpenCL SPIR-V. For
// llvm.minimum (llvm.maximum is symmetrical):
//   %m = call @llvm.minnum(%x, %y)
//   ; unless nsz: for non-NaN operands, the result has the sign of %x if that
//   ; is set (maximum: clear), and the sign of %y otherwise. This only changes
//   ; %m if it is a zero of the wrong sign.
//   %xsign = call @llvm.copysign(1.0, %x)
//   %xneg = fcmp olt %xsign, 0.0
//   %s = select %xneg, %x, %y
//   %m.s = call @llvm.copysign(%m, %s)
//   ; unless nnan
//   %uno = fcmp uno %x, %y
//   %res = select %uno, NaN, %m.s
static Value *expandFMinimumMaximum(IRBuilderBase &Builder, bool IsMax,
                                    Value *X, Value *Y, FastMathFlags FMF) {
  Type *Ty = X->getType();
  Value *Res = Builder.CreateIntrinsic(
      IsMax ? Intrinsic::maxnum : Intrinsic::minnum, {Ty}, {X, Y}, FMF);
  if (!FMF.noSignedZeros())
    Res = fixZeroSign(Builder, IsMax, Res, X, Y);
  if (!FMF.noNaNs()) {
    Value *Uno = Builder.CreateFCmpUNO(X, Y);
    Res = Builder.CreateSelect(Uno, ConstantFP::getQNaN(Ty), Res);
  }
  return Res;
}

static void lowerFMinimumMaximum(IntrinsicInst *II,
                                 SmallVector<Instruction *> &EraseFromParent) {
  IRBuilder<> Builder(II);
  Value *Res = expandFMinimumMaximum(
      Builder, II->getIntrinsicID() == Intrinsic::maximum, II->getArgOperand(0),
      II->getArgOperand(1), II->getFastMathFlags());
  Res->takeName(II);
  II->replaceAllUsesWith(Res);
  EraseFromParent.push_back(II);
}

// The SPIR-V fmin/fmax and NMin/NMax that minnum/maxnum lower to may return NaN
// for an sNaN input and either zero for -0.0 vs +0.0; minimumnum/maximumnum
// may not.
static void
lowerFMinimumMaximumNum(IntrinsicInst *II,
                        SmallVector<Instruction *> &EraseFromParent) {
  IRBuilder<> Builder(II);
  bool IsMax = II->getIntrinsicID() == Intrinsic::maximumnum;
  Value *X = II->getArgOperand(0), *Y = II->getArgOperand(1);
  Type *Ty = X->getType();
  FastMathFlags FMF = II->getFastMathFlags();
  if (!FMF.noNaNs()) {
    X = Builder.CreateSelect(Builder.CreateFCmpUNO(X, X), Y, X);
    Y = Builder.CreateSelect(Builder.CreateFCmpUNO(Y, Y), X, Y);
  }
  // Don't forward flags: SPIR-V NSZ and Fast would also drop the sign of
  // same-sign zeros.
  Value *Res = Builder.CreateIntrinsic(
      IsMax ? Intrinsic::maxnum : Intrinsic::minnum, {Ty}, {X, Y});
  if (!FMF.noSignedZeros())
    Res = fixZeroSign(Builder, IsMax, Res, X, Y);
  Res->takeName(II);
  II->replaceAllUsesWith(Res);
  EraseFromParent.push_back(II);
}

// ExpandReductions only expands llvm.vector.reduce.fminimum/fmaximum on vectors
// with a power-of-two number of elements. Expand the others into a chain of
// llvm.minimum/llvm.maximum, expanded as above.
static void
lowerVectorReduceFMinimumMaximum(IntrinsicInst *II,
                                 SmallVector<Instruction *> &EraseFromParent) {
  bool IsMax = II->getIntrinsicID() == Intrinsic::vector_reduce_fmaximum;
  Value *Vec = II->getArgOperand(0);
  unsigned NumElts = cast<FixedVectorType>(Vec->getType())->getNumElements();
  IRBuilder<> Builder(II);
  SmallVector<Value *> Elts;
  for (unsigned I = 0; I < NumElts; ++I)
    Elts.push_back(Builder.CreateExtractElement(Vec, I));
  Value *Res = Elts[0];
  for (Value *Elt : drop_begin(Elts))
    Res =
        expandFMinimumMaximum(Builder, IsMax, Res, Elt, II->getFastMathFlags());
  Res->takeName(II);
  II->replaceAllUsesWith(Res);
  EraseFromParent.push_back(II);
}

static StringRef getMDStringArg(IntrinsicInst *II, unsigned ArgNo) {
  return cast<MDString>(
             cast<MetadataAsValue>(II->getArgOperand(ArgNo))->getMetadata())
      ->getString();
}

// Integer types whose width SPIR-V supports without extensions.
static bool hasStandardIntWidth(Type *Ty) {
  unsigned Width = Ty->getScalarSizeInBits();
  return Ty->isIntOrIntVectorTy() &&
         (Width == 8 || Width == 16 || Width == 32 || Width == 64);
}

// Returns V if it is a bitcast that unpacks a standard-width integer into
// elements of another width, e.g. i8 to <2 x i4>.
static BitCastInst *getUnpackingCast(Value *V) {
  auto *Cast = dyn_cast<BitCastInst>(V);
  if (Cast && hasStandardIntWidth(Cast->getSrcTy()) &&
      !hasStandardIntWidth(Cast->getDestTy()))
    return Cast;
  return nullptr;
}

// Returns an integer or i8 vector of the same size as Ty, or null if Ty is not
// a whole number of bytes.
static Type *getPackingIntType(Type *Ty) {
  unsigned Bits = Ty->getPrimitiveSizeInBits().getFixedValue();
  LLVMContext &Ctx = Ty->getContext();
  if (Bits == 8 || Bits == 16 || Bits == 32 || Bits == 64)
    return IntegerType::get(Ctx, Bits);
  if (Bits % 8 != 0)
    return nullptr;
  return FixedVectorType::get(Type::getInt8Ty(Ctx), Bits / 8);
}

// IRTranslator cannot lower metadata operands, so replace
// llvm.convert.{to,from}.arbitrary.fp with SPIR-V intrinsics that carry the
// format, rounding mode and saturation as immediates.
//
// 4-bit formats come as i4 vectors, usually packed in a wider integer through a
// bitcast, load, store or constant. The SPIR-V intrinsics take the packing
// integer instead, which is exact: the sizes match and SPIR-V is little-endian.
// MaybeDead and EraseFromParent never share an instruction: only the latter
// gets bitcasts from a non-standard type.
static void
lowerConvertArbitraryFP(IntrinsicInst *II, const SPIRVSubtarget &STI,
                        SmallVector<Instruction *> &EraseFromParent,
                        SmallSetVector<Instruction *, 4> &MaybeDead) {
  bool IsFrom = II->getIntrinsicID() == Intrinsic::convert_from_arbitrary_fp;
  auto DiagnoseUnsupported = [&](const Twine &Msg) {
    const Function *F = II->getFunction();
    F->getContext().diagnose(DiagnosticInfoUnsupported(
        *F, Msg + " in " + II->getCalledFunction()->getName(),
        II->getDebugLoc()));
    // Drop the bitcasts around a 4-bit carrier too: they would need a 4-bit
    // integer type.
    if (BitCastInst *Cast = getUnpackingCast(II->getArgOperand(0)))
      MaybeDead.insert(Cast);
    if (!IsFrom && !hasStandardIntWidth(II->getType())) {
      for (User *U : II->users()) {
        if (auto *Cast = dyn_cast<BitCastInst>(U)) {
          Cast->replaceAllUsesWith(PoisonValue::get(Cast->getType()));
          EraseFromParent.push_back(Cast);
        }
      }
    }
    II->replaceAllUsesWith(PoisonValue::get(II->getType()));
    EraseFromParent.push_back(II);
  };

  StringRef Format = getMDStringArg(II, 1);
  std::optional<SPIRV::FPEncoding::FPEncoding> Encoding =
      StringSwitch<std::optional<SPIRV::FPEncoding::FPEncoding>>(Format)
          .Case("Float8E4M3FN", SPIRV::FPEncoding::Float8E4M3EXT)
          .Case("Float8E5M2", SPIRV::FPEncoding::Float8E5M2EXT)
          .Case("Float4E2M1FN", SPIRV::FPEncoding::Float4E2M1EXT)
          .Default(std::nullopt);
  if (!Encoding)
    return DiagnoseUnsupported("unsupported floating-point format '" + Format +
                               "'");

  std::optional<SPIRV::FPRoundingMode::FPRoundingMode> RoundingMode;
  if (!IsFrom) {
    StringRef Rounding = getMDStringArg(II, 2);
    RoundingMode =
        StringSwitch<std::optional<SPIRV::FPRoundingMode::FPRoundingMode>>(
            Rounding)
            .Case("round.tonearest", SPIRV::FPRoundingMode::RTE)
            .Case("round.towardzero", SPIRV::FPRoundingMode::RTZ)
            .Case("round.upward", SPIRV::FPRoundingMode::RTP)
            .Case("round.downward", SPIRV::FPRoundingMode::RTN)
            .Default(std::nullopt);
    if (!RoundingMode)
      return DiagnoseUnsupported("unsupported rounding mode '" + Rounding +
                                 "'");
  }

  Value *Src = II->getArgOperand(0);
  Type *CarrierTy = IsFrom ? Src->getType() : II->getType();
  SmallVector<BitCastInst *> ResultCasts;
  if (!hasStandardIntWidth(CarrierTy)) {
    if (IsFrom) {
      if (Type *PackTy = getPackingIntType(CarrierTy)) {
        if (auto *C = dyn_cast<Constant>(Src)) {
          Src = ConstantFoldCastOperand(Instruction::BitCast, C, PackTy,
                                        II->getDataLayout());
          CarrierTy = PackTy;
        } else if (auto *Load = dyn_cast<LoadInst>(Src);
                   Load && Load->isSimple() &&
                   all_of(Load->users(), [](User *U) {
                     auto *Call = dyn_cast<IntrinsicInst>(U);
                     return Call && Call->getIntrinsicID() ==
                                        Intrinsic::convert_from_arbitrary_fp;
                   })) {
          // Load the packing integer; the unpacking bitcast is looked through
          // below.
          IRBuilder<> LB(Load);
          LoadInst *PackedLoad = LB.CreateAlignedLoad(
              PackTy, Load->getPointerOperand(), Load->getAlign());
          copyMetadataForLoad(*PackedLoad, *Load);
          PackedLoad->takeName(Load);
          Load->replaceAllUsesWith(LB.CreateBitCast(PackedLoad, CarrierTy));
          EraseFromParent.push_back(Load);
          Src = II->getArgOperand(0);
        }
      }
      if (BitCastInst *Cast = getUnpackingCast(Src)) {
        Src = Cast->getOperand(0);
        CarrierTy = Src->getType();
        MaybeDead.insert(Cast);
      }
    } else if (II->use_empty()) {
      EraseFromParent.push_back(II);
      return;
    } else {
      // The result may be bitcast to a packing integer, stored, or converted
      // back.
      Type *PackTy = getPackingIntType(CarrierTy);
      for (User *U : II->users()) {
        auto *Cast = dyn_cast<BitCastInst>(U);
        if (Cast && hasStandardIntWidth(Cast->getDestTy())) {
          PackTy = Cast->getDestTy();
          break;
        }
      }
      auto IsPackable = [&](User *U) {
        if (auto *Cast = dyn_cast<BitCastInst>(U))
          return Cast->getDestTy() == PackTy;
        if (auto *Call = dyn_cast<IntrinsicInst>(U))
          return Call->getIntrinsicID() == Intrinsic::convert_from_arbitrary_fp;
        auto *Store = dyn_cast<StoreInst>(U);
        return Store && Store->isSimple() && Store->getValueOperand() == II;
      };
      if (PackTy && all_of(II->users(), IsPackable)) {
        CarrierTy = PackTy;
        SmallVector<User *> Users(II->users());
        for (User *U : Users) {
          auto *Cast = dyn_cast<BitCastInst>(U);
          if (!Cast) {
            // Store or convert the packing integer instead.
            IRBuilder<> UB(cast<Instruction>(U));
            Cast = cast<BitCastInst>(UB.CreateBitCast(II, PackTy));
            if (isa<StoreInst>(U))
              U->setOperand(0, Cast);
            else
              U->setOperand(0, UB.CreateBitCast(Cast, II->getType()));
          }
          ResultCasts.push_back(Cast);
        }
      }
    }
  }
  if (CarrierTy->getScalarSizeInBits() == 4 &&
      !STI.canUseExtension(SPIRV::Extension::SPV_INTEL_int4) &&
      !STI.canUseExtension(
          SPIRV::Extension::SPV_ALTERA_arbitrary_precision_integers))
    return DiagnoseUnsupported(
        "4-bit integer operand that is not packed in a wider integer "
        "requires SPV_INTEL_int4 or SPV_ALTERA_arbitrary_precision_integers");

  IRBuilder<> B(II);
  Value *Res;
  if (IsFrom)
    Res = B.CreateIntrinsic(Intrinsic::spv_convert_from_arbitrary_fp,
                            {II->getType(), CarrierTy},
                            {Src, B.getInt32(*Encoding)});
  else
    Res = B.CreateIntrinsic(Intrinsic::spv_convert_to_arbitrary_fp,
                            {CarrierTy, Src->getType()},
                            {Src, B.getInt32(*Encoding),
                             B.getInt32(*RoundingMode), II->getArgOperand(3)});
  if (ResultCasts.empty()) {
    Res->takeName(II);
    II->replaceAllUsesWith(Res);
  }
  // The casts use II, so erase them first.
  for (BitCastInst *Cast : ResultCasts) {
    Cast->replaceAllUsesWith(Res);
    EraseFromParent.push_back(Cast);
  }
  EraseFromParent.push_back(II);
}

// Substitutes calls to LLVM intrinsics with either calls to SPIR-V intrinsics
// or calls to proper generated functions. Returns True if F was modified.
bool SPIRVPrepareFunctionsImpl::substituteIntrinsicCalls(Function *F) {
  if (F->isDeclaration())
    return false;

  bool Changed = false;
  const SPIRVSubtarget &STI = TM.getSubtarget<SPIRVSubtarget>(*F);
  SmallVector<Instruction *> EraseFromParent;
  SmallSetVector<Instruction *, 4> MaybeDead;
  const TargetTransformInfo &TTI = GetTTI(*F);
  for (BasicBlock &BB : *F) {
    for (Instruction &I : make_early_inc_range(BB)) {
      auto Call = dyn_cast<CallInst>(&I);
      if (!Call)
        continue;
      Function *CF = Call->getCalledFunction();
      if (!CF || !CF->isIntrinsic())
        continue;
      auto *II = cast<IntrinsicInst>(Call);
      if (Intrinsic::isTargetIntrinsic(II->getIntrinsicID()) &&
          II->getCalledOperand()->getName().starts_with("llvm.spv"))
        continue;
      if (auto *MSI = dyn_cast<MemSetInst>(II);
          MSI && lowerConstantMemSet(MSI, STI)) {
        Changed = true;
        continue;
      }
      switch (II->getIntrinsicID()) {
      case Intrinsic::memset:
      case Intrinsic::bswap:
        Changed |= lowerIntrinsicToFunction(II, TTI);
        break;
      case Intrinsic::fshl:
      case Intrinsic::fshr:
        lowerFunnelShifts(II);
        Changed = true;
        break;
      case Intrinsic::minimum:
      case Intrinsic::maximum:
        lowerFMinimumMaximum(II, EraseFromParent);
        Changed = true;
        break;
      case Intrinsic::minimumnum:
      case Intrinsic::maximumnum:
        lowerFMinimumMaximumNum(II, EraseFromParent);
        Changed = true;
        break;
      case Intrinsic::vector_reduce_fminimum:
      case Intrinsic::vector_reduce_fmaximum:
        lowerVectorReduceFMinimumMaximum(II, EraseFromParent);
        Changed = true;
        break;
      case Intrinsic::assume:
      case Intrinsic::expect:
      case Intrinsic::expect_with_probability:
        if (STI.canUseExtension(SPIRV::Extension::SPV_KHR_expect_assume))
          lowerExpectAssume(II);
        Changed = true;
        break;
      case Intrinsic::lifetime_start:
        if (!STI.isShader()) {
          Changed |= toSpvLifetimeIntrinsic(
              II, Intrinsic::SPVIntrinsics::spv_lifetime_start);
        } else {
          II->eraseFromParent();
          Changed = true;
        }
        break;
      case Intrinsic::lifetime_end:
        if (!STI.isShader()) {
          Changed |= toSpvLifetimeIntrinsic(
              II, Intrinsic::SPVIntrinsics::spv_lifetime_end);
        } else {
          II->eraseFromParent();
          Changed = true;
        }
        break;
      case Intrinsic::ptr_annotation:
        lowerPtrAnnotation(II);
        Changed = true;
        break;
      case Intrinsic::experimental_constrained_fmuladd:
        lowerConstrainedFmuladd(II, EraseFromParent);
        Changed = true;
        break;
      case Intrinsic::experimental_constrained_fcmp:
      case Intrinsic::experimental_constrained_fcmps:
        lowerConstrainedFPCmpIntrinsic(dyn_cast<ConstrainedFPCmpIntrinsic>(II),
                                       EraseFromParent);
        Changed = true;
        break;
      case Intrinsic::convert_to_arbitrary_fp:
      case Intrinsic::convert_from_arbitrary_fp:
        lowerConvertArbitraryFP(II, STI, EraseFromParent, MaybeDead);
        Changed = true;
        break;
      default:
        // Drop assume-like intrinsics that have no SPIR-V representation.
        if (II->isAssumeLikeIntrinsic()) {
          if (!II->getType()->isVoidTy())
            II->replaceAllUsesWith(PoisonValue::get(II->getType()));
          II->eraseFromParent();
          Changed = true;
          break;
        }
        if (STI.getTargetTriple().getVendor() == Triple::AMD ||
            any_of(STI.getCLOpts().allow_unknown_intrinsics,
                   [II](StringRef Prefix) {
                     if (Prefix.empty())
                       return false;
                     return II->getCalledFunction()->getName().starts_with(
                         Prefix);
                   }))
          Changed |= lowerIntrinsicToFunction(II, TTI);
        break;
      }
    }
  }
  for (auto *I : EraseFromParent)
    I->eraseFromParent();
  for (auto *I : MaybeDead)
    if (I->use_empty())
      I->eraseFromParent();
  return Changed;
}

static void
addFunctionTypeMutation(NamedMDNode *NMD,
                        SmallVector<std::pair<int, Type *>> ChangedTys,
                        StringRef Name, StringRef AsmConstraints = "") {

  LLVMContext &Ctx = NMD->getParent()->getContext();
  Type *I32Ty = IntegerType::getInt32Ty(Ctx);

  SmallVector<Metadata *> MDArgs;
  MDArgs.push_back(MDString::get(Ctx, Name));
  transform(ChangedTys, std::back_inserter(MDArgs), [=, &Ctx](auto &&CTy) {
    return MDNode::get(
        Ctx, {ConstantAsMetadata::get(ConstantInt::get(I32Ty, CTy.first, true)),
              ValueAsMetadata::get(Constant::getNullValue(CTy.second))});
  });
  if (!AsmConstraints.empty())
    MDArgs.push_back(MDNode::get(Ctx, MDString::get(Ctx, AsmConstraints)));
  NMD->addOperand(MDNode::get(Ctx, MDArgs));
}

// Drops attributes that are invalid on the i32 placeholders in the type of V.
template <typename T> static void removeIncompatibleAttrs(T *V) {
  FunctionType *FTy = V->getFunctionType();
  AttributeList Attrs = V->getAttributes();
  V->removeRetAttrs(AttributeFuncs::typeIncompatible(FTy->getReturnType(),
                                                     Attrs.getRetAttrs()));
  for (auto [I, Ty] : enumerate(FTy->params()))
    V->removeParamAttrs(
        I, AttributeFuncs::typeIncompatible(Ty, Attrs.getParamAttrs(I)));
}

// Returns F if aggregate argument/return types are not present or cloned F
// function with the types replaced by i32 types. The change in types is
// noted in 'spv.cloned_funcs' metadata for later restoration.
Function *
SPIRVPrepareFunctionsImpl::removeAggregateTypesFromSignature(Function *F) {
  bool IsRetAggr = F->getReturnType()->isAggregateType();
  // Allow intrinsics with aggregate return/argument types to reach GlobalISel.
  // Renaming/mutating the signature of an intrinsic would desync its name from
  // its argument types and break the IR verifier.
  if (F->isIntrinsic())
    return F;

  IRBuilder<> B(*F->getParent());

  bool HasAggrArg = llvm::any_of(F->args(), [](Argument &Arg) {
    return Arg.getType()->isAggregateType();
  });
  bool DoClone = IsRetAggr || HasAggrArg;
  if (!DoClone)
    return F;
  SmallVector<std::pair<int, Type *>, 4> ChangedTypes;
  Type *RetType = IsRetAggr ? B.getInt32Ty() : F->getReturnType();
  if (IsRetAggr)
    ChangedTypes.push_back(std::pair<int, Type *>(-1, F->getReturnType()));
  SmallVector<Type *, 4> ArgTypes;
  for (const auto &Arg : F->args()) {
    if (Arg.getType()->isAggregateType()) {
      ArgTypes.push_back(B.getInt32Ty());
      ChangedTypes.push_back(
          std::pair<int, Type *>(Arg.getArgNo(), Arg.getType()));
    } else
      ArgTypes.push_back(Arg.getType());
  }
  FunctionType *NewFTy =
      FunctionType::get(RetType, ArgTypes, F->getFunctionType()->isVarArg());
  Function *NewF =
      Function::Create(NewFTy, F->getLinkage(), F->getAddressSpace(),
                       F->getName(), F->getParent());

  ValueToValueMapTy VMap;
  auto NewFArgIt = NewF->arg_begin();
  for (auto &Arg : F->args()) {
    StringRef ArgName = Arg.getName();
    NewFArgIt->setName(ArgName);
    VMap[&Arg] = &(*NewFArgIt++);
  }
  SmallVector<ReturnInst *, 8> Returns;

  CloneFunctionInto(NewF, F, VMap, CloneFunctionChangeType::LocalChangesOnly,
                    Returns);
  NewF->takeName(F);
  NewF->setComdat(F->getComdat());
  removeIncompatibleAttrs(NewF);

  addFunctionTypeMutation(
      NewF->getParent()->getOrInsertNamedMetadata("spv.cloned_funcs"),
      std::move(ChangedTypes), NewF->getName());

  for (User *U : F->users()) {
    if (auto *CB = dyn_cast<CallBase>(U); CB && CB->getCalledFunction() == F) {
      CB->mutateFunctionType(NewF->getFunctionType());
      removeIncompatibleAttrs(CB);
    }
  }
  // NewF keeps F's address space, so their pointer types match and
  // RAUW is safe despite the differing signatures.
  assert(F->getType() == NewF->getType() &&
         "RAUW requires F and NewF to share the same pointer type");
  F->replaceAllUsesWith(NewF);

  // register the mutation
  if (RetType != F->getReturnType())
    TM.getSubtarget<SPIRVSubtarget>(*F).getSPIRVGlobalRegistry()->addMutated(
        NewF, F->getReturnType());
  return NewF;
}

// Returns true iff `F`'s name resolves (after OpenCL/SPIR-V demangling and
// builtin-name lookup) to the SPIR-V friendly built-in `__spirv_AbortKHR`.
static bool isAbortKHRBuiltin(const Function &F) {
  if (F.isIntrinsic())
    return false;
  StringRef Name = F.getName();
  // Quick reject: the mangled or unmangled name must contain the substring.
  if (!Name.contains("__spirv_AbortKHR"))
    return false;
  std::string Demangled = getOclOrSpirvBuiltinDemangledName(Name);
  if (Demangled.empty())
    return false;
  return SPIRV::lookupBuiltinNameHelper(Demangled) == "__spirv_AbortKHR";
}

// Rewrites a single call to `__spirv_AbortKHR` into a call to the
// `llvm.spv.abort` target intrinsic, then re-terminates the block with
// `unreachable`. OpAbortKHR is itself a SPIR-V function-termination
// instruction and must be the last instruction in its block, so any trailing
// stores/lifetime intrinsics/`ret` emitted by the OpenCL ABI are dropped.
// `changeToUnreachable` cleans up any successor PHI predecessor entries.
static void rewriteAbortKHRCall(CallInst *CI) {
  IRBuilder<> B(CI);
  Value *Msg = CI->getArgOperand(0);
  // The OpenCL C ABI may pass aggregate arguments by pointer (byval). In that
  // case load the underlying value so that OpAbortKHR receives the composite
  // itself, as required by the SPV_KHR_abort spec ("Message Type must be a
  // concrete type").
  if (CI->isByValArgument(0)) {
    Type *AggTy = CI->getParamByValType(0);
    Msg = B.CreateLoad(AggTy, Msg);
  }
  B.CreateIntrinsic(Intrinsic::spv_abort, {Msg->getType()}, {Msg});
  changeToUnreachable(CI);
}

// Replace OpenCL/SPIR-V style calls to `__spirv_AbortKHR(message)` (i.e.
// calls to `F` when `F` is the `__spirv_AbortKHR` built-in) with calls to the
// `llvm.spv.abort` target intrinsic.
bool SPIRVPrepareFunctionsImpl::substituteAbortKHRCalls(Function *F) {
  if (!isAbortKHRBuiltin(*F))
    return false;

  bool Changed = false;
  for (User *U : make_early_inc_range(F->users())) {
    auto *CI = dyn_cast<CallInst>(U);
    if (!CI || CI->getCalledFunction() != F)
      continue;
    if (CI->arg_size() != 1)
      continue;
    rewriteAbortKHRCall(CI);
    Changed = true;
  }

  return Changed;
}

// When the SPV_KHR_abort extension is enabled, `llvm.trap` and
// `llvm.ubsantrap` are lowered to `OpAbortKHR` during instruction selection.
// `OpAbortKHR` is itself a SPIR-V block terminator, so any instructions that
// follow the trap call within the same basic block (e.g. `ret`, lifetime
// markers) would produce SPIR-V ops after `OpAbortKHR` and break validation.
// Terminate the block right after each call to the trap intrinsics by replacing
// the next instruction with `unreachable`.
bool SPIRVPrepareFunctionsImpl::terminateBlocksAfterTrap(Module &M,
                                                         Intrinsic::ID IID) {
  assert((IID == Intrinsic::trap || IID == Intrinsic::ubsantrap) &&
         "Expected trap intrinsic ID");

  Function *F = Intrinsic::getDeclarationIfExists(&M, IID);
  if (!F)
    return false;

  // If the target doesn't support SPV_KHR_abort, we won't be able to lower
  // the trap intrinsic to OpAbortKHR, so we can skip the block-terminating
  // transformation.
  const auto &ST = TM.getSubtarget<SPIRVSubtarget>(*F);
  if (!ST.canUseExtension(SPIRV::Extension::SPV_KHR_abort))
    return false;

  bool Changed = false;
  for (User *U : make_early_inc_range(F->users())) {
    auto *CI = dyn_cast<CallInst>(U);
    if (!CI || CI->getCalledFunction() != F)
      continue;
    Instruction *Next = CI->getNextNode();
    if (!Next || isa<UnreachableInst>(Next))
      continue;
    changeToUnreachable(Next);
    Changed = true;
  }
  return Changed;
}

static std::string fixMultiOutputConstraintString(StringRef Constraints) {
  // We should only have one =r return for the made up ASM type.
  SmallVector<StringRef> Tmp;
  SplitString(Constraints, Tmp, ",");
  std::string SafeConstraints("=r,");
  for (unsigned I = 0u; I != Tmp.size() - 1; ++I) {
    if (Tmp[I].starts_with('=') && (Tmp[I][1] == '&' || isalnum(Tmp[I][1])))
      continue;
    SafeConstraints.append(Tmp[I]).append({','});
  }
  SafeConstraints.append(Tmp.back());

  return SafeConstraints;
}

// Mutates indirect and inline ASM callsites iff aggregate argument/return types
// are present with the types replaced by i32 types. The change in types is
// noted in 'spv.mutated_callsites' metadata for later restoration. For ASM we
// also have to mutate the constraint string as IRTranslator tries to handle
// multiple outputs and expects an aggregate return type in their presence.
bool SPIRVPrepareFunctionsImpl::removeAggregateTypesFromCalls(Function *F) {
  if (F->isDeclaration() || F->isIntrinsic())
    return false;

  SmallVector<std::pair<CallBase *, FunctionType *>> Calls;
  for (auto &&I : instructions(F)) {
    if (auto *CB = dyn_cast<CallBase>(&I)) {
      if (!CB->getCalledOperand() || CB->getCalledFunction())
        continue;
      if (CB->getType()->isAggregateType() ||
          any_of(CB->args(),
                 [](auto &&Arg) { return Arg->getType()->isAggregateType(); }))
        Calls.emplace_back(CB, nullptr);
    }
  }

  if (Calls.empty())
    return false;

  IRBuilder<> B(*F->getParent());

  unsigned MutatedCallIdx = 0;
  for (auto &&[CB, NewFnTy] : Calls) {
    SmallVector<std::pair<int, Type *>> ChangedTypes;
    SmallVector<Type *> NewArgTypes;

    Type *RetTy = CB->getType();
    if (RetTy->isAggregateType()) {
      ChangedTypes.emplace_back(-1, RetTy);
      RetTy = B.getInt32Ty();
    }

    for (auto &&Arg : CB->args()) {
      if (Arg->getType()->isAggregateType()) {
        NewArgTypes.push_back(B.getInt32Ty());
        ChangedTypes.emplace_back(Arg.getOperandNo(), Arg->getType());
      } else {
        NewArgTypes.push_back(Arg->getType());
      }
    }
    NewFnTy = FunctionType::get(RetTy, NewArgTypes,
                                CB->getFunctionType()->isVarArg());

    // Keyed via instruction metadata, not a name.
    std::string Key =
        ("spv.mutated_callsite." + F->getName() + "." + Twine(MutatedCallIdx++))
            .str();
    CB->setMetadata(
        "spv.mutated_callsite",
        MDNode::get(F->getContext(), MDString::get(F->getContext(), Key)));

    std::string Constraints;
    if (auto *ASM = dyn_cast<InlineAsm>(CB->getCalledOperand())) {
      Constraints = ASM->getConstraintString();

      CB->setCalledOperand(InlineAsm::get(
          NewFnTy, ASM->getAsmString(),
          fixMultiOutputConstraintString(Constraints), ASM->hasSideEffects(),
          ASM->isAlignStack(), ASM->getDialect(), ASM->canThrow()));
    }

    addFunctionTypeMutation(
        F->getParent()->getOrInsertNamedMetadata("spv.mutated_callsites"),
        std::move(ChangedTypes), Key, Constraints);
  }

  for (auto &&[CB, NewFTy] : Calls) {
    if (NewFTy->getReturnType() != CB->getType())
      TM.getSubtarget<SPIRVSubtarget>(*F).getSPIRVGlobalRegistry()->addMutated(
          CB, CB->getType());
    CB->mutateFunctionType(NewFTy);
    removeIncompatibleAttrs(CB);
  }

  return true;
}

bool SPIRVPrepareFunctionsImpl::runOnModule(Module &M) {
  // Resolve the SPIR-V environment from module content before any
  // function-level processing. This must happen before legalization so that
  // isShader()/isKernel() return correct values.
  const_cast<SPIRVTargetMachine &>(TM)
      .getMutableSubtargetImpl()
      ->resolveEnvFromModule(M);

  bool Changed = false;
  if (M.getFunctionDefs().empty()) {
    // If there are no function definitions, insert a service
    // function so that the global/constant tracking intrinsics
    // will be created. Without these intrinsics the generated SPIR-V
    // will be empty. The service function itself is not emitted.
    Function *SF = getOrCreateBackendServiceFunction(M);
    BasicBlock *BB = BasicBlock::Create(M.getContext(), "entry", SF);
    IRBuilder<> IRB(BB);
    IRB.CreateRetVoid();
    Changed = true;
  }

  Changed |= terminateBlocksAfterTrap(M, Intrinsic::trap);
  Changed |= terminateBlocksAfterTrap(M, Intrinsic::ubsantrap);

  for (GlobalVariable &GV : M.globals()) {
    // Strip + tag available_externally globals so AuxData can re-emit the
    // original linkage as NonSemantic.AuxData::Linkage.
    if (GV.hasAvailableExternallyLinkage() && !GV.isDeclaration()) {
      GV.addAttribute(SPIRV_WAS_AVAILABLE_EXTERNALLY_ATTR);
      GV.setLinkage(GlobalValue::ExternalLinkage);
      Changed = true;
    }
  }

  std::vector<Function *> FuncsWorklist;
  for (Function &F : M) {
    // MachineFunctionPass skips available_externally; strip + tag so AuxData
    // can re-emit the original linkage as NonSemantic.AuxData::Linkage.
    if (F.hasAvailableExternallyLinkage() && !F.isDeclaration()) {
      F.addFnAttr(SPIRV_WAS_AVAILABLE_EXTERNALLY_ATTR);
      F.setLinkage(GlobalValue::ExternalLinkage);
      Changed = true;
    }
    Changed |= substituteAbortKHRCalls(&F);
    Changed |= substituteIntrinsicCalls(&F);
    Changed |= sortBlocks(F);
    Changed |= removeAggregateTypesFromCalls(&F);
    FuncsWorklist.push_back(&F);
  }

  for (auto *F : FuncsWorklist) {
    Function *NewF = removeAggregateTypesFromSignature(F);

    if (NewF != F) {
      F->eraseFromParent();
      Changed = true;
    }
  }
  return Changed;
}

PreservedAnalyses SPIRVPrepareFunctionsPass::run(Module &M,
                                                 ModuleAnalysisManager &AM) {
  FunctionAnalysisManager &FAM =
      AM.getResult<FunctionAnalysisManagerModuleProxy>(M).getManager();
  auto GetTTI = [&FAM](Function &F) -> const TargetTransformInfo & {
    return FAM.getResult<TargetIRAnalysis>(F);
  };
  return SPIRVPrepareFunctionsImpl(TM, GetTTI).runOnModule(M)
             ? PreservedAnalyses::none()
             : PreservedAnalyses::all();
}

ModulePass *
llvm::createSPIRVPrepareFunctionsPass(const SPIRVTargetMachine &TM) {
  return new SPIRVPrepareFunctionsLegacy(TM);
}
