//===-- SPIRVGlobalRegistry.cpp - SPIR-V Global Registry --------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file contains the implementation of the SPIRVGlobalRegistry class,
// which is used to maintain rich type information required for SPIR-V even
// after lowering from LLVM IR to GMIR. It can convert an llvm::Type into
// an OpTypeXXX instruction, and map it to a virtual register. Also it builds
// and supports consistency of constants and global variables.
//
//===----------------------------------------------------------------------===//

#include "SPIRVGlobalRegistry.h"
#include "SPIRV.h"
#include "SPIRVBuiltins.h"
#include "SPIRVSubtarget.h"
#include "SPIRVUtils.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/PointerIntPair.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DiagnosticInfo.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/IntrinsicsSPIRV.h"
#include "llvm/IR/Type.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/MathExtras.h"
#include <cassert>
#include <functional>

using namespace llvm;

static bool allowEmitFakeUse(const Value *Arg) {
  if (isSpvIntrinsic(Arg))
    return false;
  if (isa<AtomicCmpXchgInst, InsertValueInst, UndefValue>(Arg))
    return false;
  if (const auto *LI = dyn_cast<LoadInst>(Arg))
    if (LI->getType()->isAggregateType())
      return false;
  return true;
}

static unsigned typeToAddressSpace(const Type *Ty) {
  if (auto PType = dyn_cast<TypedPointerType>(Ty))
    return PType->getAddressSpace();
  if (auto PType = dyn_cast<PointerType>(Ty))
    return PType->getAddressSpace();
  if (auto *ExtTy = dyn_cast<TargetExtType>(Ty);
      ExtTy && isTypedPointerWrapper(ExtTy))
    return ExtTy->getIntParameter(0);
  reportFatalInternalError("Unable to convert LLVM type to SPIRVType");
}

static bool
storageClassRequiresExplicitLayout(SPIRV::StorageClass::StorageClass SC) {
  switch (SC) {
  case SPIRV::StorageClass::Uniform:
  case SPIRV::StorageClass::PushConstant:
  case SPIRV::StorageClass::StorageBuffer:
  case SPIRV::StorageClass::PhysicalStorageBufferEXT:
    return true;
  case SPIRV::StorageClass::UniformConstant:
  case SPIRV::StorageClass::Input:
  case SPIRV::StorageClass::Output:
  case SPIRV::StorageClass::Workgroup:
  case SPIRV::StorageClass::CrossWorkgroup:
  case SPIRV::StorageClass::Private:
  case SPIRV::StorageClass::Function:
  case SPIRV::StorageClass::Generic:
  case SPIRV::StorageClass::AtomicCounter:
  case SPIRV::StorageClass::Image:
  case SPIRV::StorageClass::CallableDataNV:
  case SPIRV::StorageClass::IncomingCallableDataNV:
  case SPIRV::StorageClass::RayPayloadNV:
  case SPIRV::StorageClass::HitAttributeNV:
  case SPIRV::StorageClass::IncomingRayPayloadNV:
  case SPIRV::StorageClass::ShaderRecordBufferNV:
  case SPIRV::StorageClass::CodeSectionINTEL:
  case SPIRV::StorageClass::DeviceOnlyINTEL:
  case SPIRV::StorageClass::HostOnlyINTEL:
    return false;
  }
  llvm_unreachable("Unknown SPIRV::StorageClass enum");
}

SPIRVGlobalRegistry::SPIRVGlobalRegistry(DataLayout DL)
    : DL(DL), Bound(0), CurMF(nullptr) {}

void SPIRVGlobalRegistry::constrainSelectedInstRegOperands(
    MachineInstrBuilder &MIB) const {
  const auto &ST = CurMF->getSubtarget();
  MIB.constrainAllUses(*ST.getInstrInfo(), *ST.getRegisterInfo(),
                       *ST.getRegBankInfo());
}

SPIRVTypeInst
SPIRVGlobalRegistry::assignIntTypeToVReg(unsigned BitWidth, Register VReg,
                                         MachineInstr &I,
                                         const SPIRVInstrInfo &TII) {
  SPIRVTypeInst SpirvType = getOrCreateSPIRVIntegerType(BitWidth, I, TII);
  assignSPIRVTypeToVReg(SpirvType, VReg, *CurMF);
  return SpirvType;
}

SPIRVTypeInst SPIRVGlobalRegistry::assignTypeToVReg(
    const Type *Type, Register VReg, MachineIRBuilder &MIRBuilder,
    SPIRV::AccessQualifier::AccessQualifier AccessQual, bool EmitIR) {
  SPIRVTypeInst SpirvType =
      getOrCreateSPIRVType(Type, MIRBuilder, AccessQual, EmitIR);
  assignSPIRVTypeToVReg(SpirvType, VReg, MIRBuilder.getMF());
  return SpirvType;
}

void SPIRVGlobalRegistry::assignSPIRVTypeToVReg(SPIRVTypeInst SpirvType,
                                                Register VReg,
                                                const MachineFunction &MF) {
  VRegToTypeMap[&MF][VReg] = SpirvType;
}

static Register createTypeVReg(MachineRegisterInfo &MRI) {
  auto Res = MRI.createGenericVirtualRegister(LLT::scalar(64));
  MRI.setRegClass(Res, &SPIRV::TYPERegClass);
  return Res;
}

inline Register createTypeVReg(MachineIRBuilder &MIRBuilder) {
  return createTypeVReg(MIRBuilder.getMF().getRegInfo());
}

SPIRVTypeInst SPIRVGlobalRegistry::getOpTypeBool(MachineIRBuilder &MIRBuilder) {
  return createConstOrTypeAtFunctionEntry(
      MIRBuilder, [&](MachineIRBuilder &MIRBuilder) {
        return MIRBuilder.buildInstr(SPIRV::OpTypeBool)
            .addDef(createTypeVReg(MIRBuilder));
      });
}

unsigned SPIRVGlobalRegistry::adjustOpTypeIntWidth(unsigned Width) const {
  const SPIRVSubtarget &ST = cast<SPIRVSubtarget>(CurMF->getSubtarget());
  if (ST.canUseExtension(
          SPIRV::Extension::SPV_ALTERA_arbitrary_precision_integers) ||
      (Width == 4 && ST.canUseExtension(SPIRV::Extension::SPV_INTEL_int4)))
    return Width;
  if (Width <= 8)
    return 8;
  else if (Width <= 16)
    return 16;
  else if (Width <= 32)
    return 32;
  else if (Width <= 64)
    return 64;
  else if (Width <= 128)
    return 128;
  reportFatalUsageError("Unsupported Integer width!");
}

SPIRVTypeInst SPIRVGlobalRegistry::getOpTypeInt(unsigned Width,
                                                MachineIRBuilder &MIRBuilder,
                                                bool IsSigned) {
  Width = adjustOpTypeIntWidth(Width);
  const SPIRVSubtarget &ST =
      cast<SPIRVSubtarget>(MIRBuilder.getMF().getSubtarget());
  return createConstOrTypeAtFunctionEntry(MIRBuilder, [&](MachineIRBuilder
                                                              &MIRBuilder) {
    if (Width == 4 && ST.canUseExtension(SPIRV::Extension::SPV_INTEL_int4)) {
      MIRBuilder.buildInstr(SPIRV::OpExtension)
          .addImm(SPIRV::Extension::SPV_INTEL_int4);
      MIRBuilder.buildInstr(SPIRV::OpCapability)
          .addImm(SPIRV::Capability::Int4TypeINTEL);
    } else if ((!isPowerOf2_32(Width) || Width < 8) &&
               ST.canUseExtension(
                   SPIRV::Extension::SPV_ALTERA_arbitrary_precision_integers)) {
      MIRBuilder.buildInstr(SPIRV::OpExtension)
          .addImm(SPIRV::Extension::SPV_ALTERA_arbitrary_precision_integers);
      MIRBuilder.buildInstr(SPIRV::OpCapability)
          .addImm(SPIRV::Capability::ArbitraryPrecisionIntegersALTERA);
    }
    return MIRBuilder.buildInstr(SPIRV::OpTypeInt)
        .addDef(createTypeVReg(MIRBuilder))
        .addImm(Width)
        .addImm(IsSigned ? 1 : 0);
  });
}

SPIRVTypeInst
SPIRVGlobalRegistry::getOpTypeFloat(uint32_t Width,
                                    MachineIRBuilder &MIRBuilder) {
  return createConstOrTypeAtFunctionEntry(MIRBuilder, [&](MachineIRBuilder
                                                              &MIRBuilder) {
    return MIRBuilder.buildInstr(SPIRV::OpTypeFloat)
        .addDef(createTypeVReg(MIRBuilder))
        .addImm(Width);
  });
}

SPIRVTypeInst
SPIRVGlobalRegistry::getOpTypeFloat(uint32_t Width,
                                    MachineIRBuilder &MIRBuilder,
                                    SPIRV::FPEncoding::FPEncoding FPEncode) {
  return createConstOrTypeAtFunctionEntry(MIRBuilder, [&](MachineIRBuilder
                                                              &MIRBuilder) {
    return MIRBuilder.buildInstr(SPIRV::OpTypeFloat)
        .addDef(createTypeVReg(MIRBuilder))
        .addImm(Width)
        .addImm(FPEncode);
  });
}

SPIRVTypeInst SPIRVGlobalRegistry::getOpTypeVoid(MachineIRBuilder &MIRBuilder) {
  return createConstOrTypeAtFunctionEntry(
      MIRBuilder, [&](MachineIRBuilder &MIRBuilder) {
        return MIRBuilder.buildInstr(SPIRV::OpTypeVoid)
            .addDef(createTypeVReg(MIRBuilder));
      });
}

void SPIRVGlobalRegistry::invalidateMachineInstr(MachineInstr *MI) {
  // Other maps that may hold MachineInstr*:
  // - VRegToTypeMap: We cannot remove the definitions of `MI` from
  // VRegToTypeMap because some calls to invalidateMachineInstr are replacing MI
  // with another instruction defining the same register. We expect that if MI
  // is a type instruction, and it is still referenced in VRegToTypeMap, then
  // those registers are dead or the VRegToTypeMap is out-of-date. We do not
  // expect passes to ask for the SPIR-V type of a dead register. If the
  // VRegToTypeMap is out-of-date already, then there was an error before. We
  // cannot add an assert to verify this because the VRegToTypeMap can be
  // out-of-date.
  // - FunctionToInstr & FunctionToInstrRev: At this point, we should not be
  // deleting functions. No need to update.
  // - AliasInstMDMap: Would require a linear search, and the Intel Alias
  // instruction are not instructions instruction selection will be able to
  // remove.

  const SPIRVSubtarget &ST = MI->getMF()->getSubtarget<SPIRVSubtarget>();
  [[maybe_unused]] const SPIRVInstrInfo *TII = ST.getInstrInfo();
  assert(!TII->isAliasingInstr(*MI) &&
         "Cannot invalidate aliasing instructions.");
  assert(MI->getOpcode() != SPIRV::OpFunction &&
         "Cannot invalidate OpFunction.");

  if (MI->getOpcode() == SPIRV::OpFunctionCall) {
    if (const auto *F = dyn_cast<Function>(MI->getOperand(2).getGlobal())) {
      auto It = ForwardCalls.find(F);
      if (It != ForwardCalls.end()) {
        It->second.erase(MI);
        if (It->second.empty())
          ForwardCalls.erase(It);
      }
    }
  }

  const MachineFunction *MF = MI->getMF();
  auto It = LastInsertedTypeMap.find(MF);
  if (It != LastInsertedTypeMap.end() && It->second == MI)
    LastInsertedTypeMap.erase(MF);
  // remove from the duplicate tracker to avoid incorrect reuse
  erase(MI);
}

static SmallVector<const MachineInstr *>
getTypeDecls(const MachineFunction &MF) {
  const SPIRVInstrInfo &TII = *MF.getSubtarget<SPIRVSubtarget>().getInstrInfo();
  SmallVector<const MachineInstr *> Res;
  for (const MachineBasicBlock &MBB : MF)
    for (const MachineInstr &MI : MBB)
      if (MI.getNumDefs() && TII.isTypeDeclInstr(MI))
        Res.push_back(&MI);
  return Res;
}

inline unsigned getAS(SPIRVTypeInst SpvType) {
  return storageClassToAddressSpace(
      static_cast<SPIRV::StorageClass::StorageClass>(
          SpvType->getOperand(1).getImm()));
}

// Inverse of addNumImm, 32-bit words, low word first.
static APInt decodeNumImm(const MachineInstr &MI) {
  unsigned NumWords = MI.getNumExplicitOperands() - 2;
  APInt Val = APInt::getZero(NumWords * 32);
  for (unsigned I = 0; I < NumWords; ++I)
    Val.insertBits(static_cast<uint32_t>(MI.getOperand(I + 2).getImm()), I * 32,
                   32);
  return Val;
}

namespace {
// Derives the LLVM types the registry keys OpType* instructions by.
struct LLVMTypeRestorer {
  const MachineRegisterInfo &MRI;
  const DataLayout &DL;
  LLVMContext &Ctx;
  DenseMap<const MachineInstr *, Type *> Types;
  // Struct types handed out so far, paired with their layout flag.
  DenseSet<PointerIntPair<Type *, 1, bool>> StructTypes;

  LLVMTypeRestorer(const MachineFunction &MF)
      : MRI(MF.getRegInfo()), DL(MF.getDataLayout()),
        Ctx(MF.getFunction().getContext()) {}

  bool hasDecoration(const MachineInstr &MI,
                     SPIRV::Decoration::Decoration Dec) const {
    for (const MachineInstr &Use :
         MRI.use_nodbg_instructions(MI.getOperand(0).getReg())) {
      if ((Use.getOpcode() == SPIRV::OpDecorate &&
           Use.getOperand(1).getImm() == Dec) ||
          (Use.getOpcode() == SPIRV::OpMemberDecorate &&
           Use.getOperand(2).getImm() == Dec))
        return true;
    }
    return false;
  }

  bool isPushConstantBlock(const MachineInstr &MI) const {
    if (!hasDecoration(MI, SPIRV::Decoration::Block))
      return false;
    for (const MachineInstr &Use :
         MRI.use_nodbg_instructions(MI.getOperand(0).getReg()))
      if (Use.getOpcode() == SPIRV::OpTypePointer &&
          Use.getOperand(1).getImm() == SPIRV::StorageClass::PushConstant)
        return true;
    return false;
  }

  // Matches the decorations ExplicitLayoutRequired makes the registry emit.
  bool hasExplicitLayout(const MachineInstr &MI) const {
    return hasDecoration(MI, SPIRV::Decoration::Offset) ||
           hasDecoration(MI, SPIRV::Decoration::ArrayStride);
  }

  bool matchesOffsets(const MachineInstr &MI, StructType *STy) const {
    if (!STy->isSized())
      return true;
    const StructLayout *SL = DL.getStructLayout(STy);
    for (const MachineInstr &Use :
         MRI.use_nodbg_instructions(MI.getOperand(0).getReg())) {
      if (Use.getOpcode() != SPIRV::OpMemberDecorate ||
          Use.getOperand(2).getImm() != SPIRV::Decoration::Offset)
        continue;
      uint64_t Idx = Use.getOperand(1).getImm();
      if (Idx < STy->getNumElements() &&
          SL->getElementOffset(Idx) != uint64_t(Use.getOperand(3).getImm()))
        return false;
    }
    return true;
  }

  // Shaders get no CPacked, so the offsets pick the layout. Returns nullopt if
  // neither layout matches them.
  std::optional<bool> isPacked(const MachineInstr &MI,
                               ArrayRef<Type *> Elems) const {
    if (hasDecoration(MI, SPIRV::Decoration::CPacked))
      return true;
    if (matchesOffsets(MI, StructType::get(Ctx, Elems, /*isPacked=*/false)))
      return false;
    if (matchesOffsets(MI, StructType::get(Ctx, Elems, /*isPacked=*/true)))
      return true;
    return std::nullopt;
  }

  std::string getName(const MachineInstr &MI) const {
    for (const MachineInstr &Use :
         MRI.use_nodbg_instructions(MI.getOperand(0).getReg()))
      if (Use.getOpcode() == SPIRV::OpName)
        return getStringImm(Use, 1);
    return "";
  }

  // Named structs are keyed by their IR type, which the embedded module keeps.
  // spirv.Layout structs reuse the name with their own offsets.
  StructType *getNamedStruct(const MachineInstr &MI, size_t NumElems) const {
    StructType *STy = StructType::getTypeByName(Ctx, getName(MI));
    return STy && !STy->isOpaque() && STy->getNumElements() == NumElems &&
                   matchesOffsets(MI, STy)
               ? STy
               : nullptr;
  }

  Type *getOperandType(const MachineOperand &MO) {
    const MachineInstr *Def = MRI.getVRegDef(MO.getReg());
    return Def ? get(*Def) : nullptr;
  }

  // i8 pointees were opaque pointers, others typed pointer wrappers.
  Type *getComponentType(const MachineOperand &MO) {
    Type *Ty = getOperandType(MO);
    auto *PtrTy = dyn_cast_or_null<TypedPointerType>(Ty);
    if (!PtrTy)
      return Ty;
    Type *ElemTy = PtrTy->getElementType();
    unsigned AS = PtrTy->getAddressSpace();
    return ElemTy->isIntegerTy(8) ? PointerType::get(Ctx, AS)
                                  : getTypedPointerWrapper(ElemTy, AS);
  }

  std::optional<uint64_t> getArrayLength(const MachineOperand &MO) {
    // A zero built with EmitIR=false is OpConstantNull and may be reused.
    const MachineInstr *Def = getDef(MO, &MRI);
    if (Def && Def->getOpcode() == SPIRV::OpConstantNull)
      return 0;
    Def = getImm(MO, &MRI);
    if (!Def)
      return std::nullopt;
    APInt V = Def->getOpcode() == TargetOpcode::G_CONSTANT
                  ? Def->getOperand(1).getCImm()->getValue()
                  : decodeNumImm(*Def);
    // getOpTypeArray encodes AMD runtime arrays as UINT64_MAX.
    if (V.isMaxValue() && V.getBitWidth() == 64)
      return 0;
    if (V.getActiveBits() > 64)
      return std::nullopt;
    return V.getZExtValue();
  }

  Type *create(const MachineInstr &MI) {
    switch (MI.getOpcode()) {
    case SPIRV::OpTypeVoid:
      return Type::getVoidTy(Ctx);
    case SPIRV::OpTypeBool:
      return Type::getInt1Ty(Ctx);
    case SPIRV::OpTypeInt: {
      // The registry only creates unsigned integer types.
      int64_t Width = MI.getOperand(1).getImm();
      if (MI.getOperand(2).getImm() || Width < IntegerType::MIN_INT_BITS ||
          Width > IntegerType::MAX_INT_BITS)
        return nullptr;
      return IntegerType::get(Ctx, Width);
    }
    case SPIRV::OpTypeFloat: {
      int64_t Width = MI.getOperand(1).getImm();
      if (MI.getNumOperands() > 2)
        return Width == 16 && MI.getOperand(2).getImm() ==
                                  SPIRV::FPEncoding::BFloat16KHR
                   ? Type::getBFloatTy(Ctx)
                   : nullptr;
      if (Width == 16)
        return Type::getHalfTy(Ctx);
      if (Width == 32)
        return Type::getFloatTy(Ctx);
      if (Width == 64)
        return Type::getDoubleTy(Ctx);
      return nullptr;
    }
    case SPIRV::OpTypeVector:
    case SPIRV::OpTypeVectorIdEXT: {
      Type *ElemTy = getComponentType(MI.getOperand(1));
      std::optional<uint64_t> N = MI.getOpcode() == SPIRV::OpTypeVector
                                      ? MI.getOperand(2).getImm()
                                      : getArrayLength(MI.getOperand(2));
      if (!ElemTy || !VectorType::isValidElementType(ElemTy) || !N || !*N ||
          *N > std::numeric_limits<unsigned>::max())
        return nullptr;
      return FixedVectorType::get(ElemTy, *N);
    }
    case SPIRV::OpTypeArray:
    case SPIRV::OpTypeRuntimeArray: {
      Type *ElemTy = getComponentType(MI.getOperand(1));
      if (!ElemTy || !ArrayType::isValidElementType(ElemTy))
        return nullptr;
      if (MI.getOpcode() == SPIRV::OpTypeRuntimeArray)
        return ArrayType::get(ElemTy, 0);
      std::optional<uint64_t> N = getArrayLength(MI.getOperand(2));
      return N ? ArrayType::get(ElemTy, *N) : nullptr;
    }
    case SPIRV::OpTypeStruct: {
      SmallVector<Type *> Elems;
      for (const MachineInstr *I = &MI; I; I = I->getNextNode()) {
        if (I != &MI && I->getOpcode() != SPIRV::OpTypeStructContinuedINTEL)
          break;
        for (const MachineOperand &MO : I->explicit_uses()) {
          Elems.push_back(getComponentType(MO));
          if (!Elems.back() || !StructType::isValidElementType(Elems.back()))
            return nullptr;
        }
      }
      std::optional<bool> Packed = isPacked(MI, Elems);
      // Buffer blocks wrap their element in StructType::create, so type
      // lookups never reach them. Push constant blocks keep the IR struct.
      bool IsPushConstant = isPushConstantBlock(MI);
      Type *STy = nullptr;
      if (IsPushConstant || !hasDecoration(MI, SPIRV::Decoration::Block)) {
        if (StructType *Named = getNamedStruct(MI, Elems.size()))
          STy = Named;
        else if (Packed)
          STy = StructType::get(Ctx, Elems, *Packed);
      }
      // The push constant block has a vkbuffer key and takes no type key.
      if (IsPushConstant)
        return TargetExtType::get(
            Ctx, "spirv.PushConstant",
            STy ? STy
                : StructType::create(Ctx, Elems, "", Packed.value_or(true)));
      // Distinct OpTypeStructs may share members, keep their keys apart.
      if (!STy || !StructTypes.insert({STy, hasExplicitLayout(MI)}).second)
        STy = StructType::create(Ctx, Elems, "", Packed.value_or(true));
      return STy;
    }
    case SPIRV::OpTypeFunction: {
      Type *RetTy = getOperandType(MI.getOperand(1));
      if (!RetTy || !FunctionType::isValidReturnType(RetTy))
        return nullptr;
      SmallVector<Type *> Params;
      for (const MachineOperand &MO : drop_begin(MI.explicit_uses())) {
        Params.push_back(getOperandType(MO));
        if (!Params.back() || !FunctionType::isValidArgumentType(Params.back()))
          return nullptr;
      }
      return FunctionType::get(RetTy, Params, /*isVarArg=*/false);
    }
    case SPIRV::OpTypePointer: {
      Type *ElemTy = getOperandType(MI.getOperand(2));
      if (!ElemTy || !TypedPointerType::isValidElementType(ElemTy))
        return nullptr;
      return TypedPointerType::get(ElemTy, getAS(MI));
    }
    case SPIRV::OpTypeUntypedPointerKHR:
      return PointerType::get(Ctx, getAS(MI));
    case SPIRV::OpTypeOpaque: {
      std::string Name = getStringImm(MI, 1);
      StructType *STy = StructType::getTypeByName(Ctx, Name);
      return STy && STy->isOpaque() ? STy : StructType::create(Ctx, Name);
    }
    case SPIRV::OpTypeImage: {
      Type *SampledTy = getOperandType(MI.getOperand(1));
      if (!SampledTy)
        return nullptr;
      SmallVector<unsigned> Params;
      for (const MachineOperand &MO : drop_begin(MI.explicit_uses())) {
        if (!MO.isImm())
          return nullptr;
        Params.push_back(MO.getImm());
      }
      if (Params.size() < 6)
        return nullptr;
      // Only the OpName tells signed integer images apart.
      StringRef Name = getName(MI) == "spirv.SignedImage" ? "spirv.SignedImage"
                                                          : "spirv.Image";
      return TargetExtType::get(Ctx, Name, SampledTy, Params);
    }
    case SPIRV::OpTypeSampledImage: {
      const MachineInstr *ImageDef = MRI.getVRegDef(MI.getOperand(1).getReg());
      if (!ImageDef || ImageDef->getOpcode() != SPIRV::OpTypeImage)
        return nullptr;
      auto *ImageTy = cast_or_null<TargetExtType>(get(*ImageDef));
      if (!ImageTy)
        return nullptr;
      return TargetExtType::get(Ctx, "spirv.SampledImage",
                                ImageTy->type_params(), ImageTy->int_params());
    }
    case SPIRV::OpTypeSampler:
      return TargetExtType::get(Ctx, "spirv.Sampler");
    case SPIRV::OpTypeEvent:
      return TargetExtType::get(Ctx, "spirv.Event");
    case SPIRV::OpTypeDeviceEvent:
      return TargetExtType::get(Ctx, "spirv.DeviceEvent");
    case SPIRV::OpTypeQueue:
      return TargetExtType::get(Ctx, "spirv.Queue");
    case SPIRV::OpTypePipe:
      return TargetExtType::get(Ctx, "spirv.Pipe", {},
                                {unsigned(MI.getOperand(1).getImm())});
    case SPIRV::OpTypeReserveId:
      return TargetExtType::get(Ctx, "spirv.ReserveId");
    case SPIRV::OpTypePipeStorage:
      return TargetExtType::get(Ctx, "spirv.PipeStorage");
    case SPIRV::OpTypeCooperativeMatrixKHR: {
      Type *ElemTy = getOperandType(MI.getOperand(1));
      if (!ElemTy)
        return nullptr;
      // Scope, rows, columns, and use.
      SmallVector<unsigned> Params;
      for (const MachineOperand &MO : drop_begin(MI.explicit_uses())) {
        std::optional<uint64_t> V = getArrayLength(MO);
        if (!V || *V > std::numeric_limits<unsigned>::max())
          return nullptr;
        Params.push_back(*V);
      }
      return TargetExtType::get(Ctx, "spirv.CooperativeMatrixKHR", ElemTy,
                                Params);
    }
    default:
      return nullptr;
    }
  }

  // A null entry marks MI in progress, breaking cycles.
  Type *get(const MachineInstr &MI) {
    if (auto [It, Inserted] = Types.try_emplace(&MI, nullptr); !Inserted)
      return It->second;
    Type *Ty = create(MI);
    if (Ty)
      Ty = const_cast<Type *>(unifyPtrType(Ty));
    Types[&MI] = Ty;
    return Ty;
  }
};
} // namespace

// As keyed by createConstInt and createConstFP.
static const Constant *getScalarConstant(const MachineInstr &MI, Type *Ty) {
  unsigned Opc = MI.getOpcode();
  if (Opc == SPIRV::OpConstantNull &&
      (Ty->isIntegerTy() || Ty->isFloatingPointTy()))
    return Constant::getNullValue(Ty);
  unsigned Bits = Ty->getScalarSizeInBits();
  if (Opc == SPIRV::OpConstantI && Ty->isIntegerTy())
    return ConstantInt::get(Ty, decodeNumImm(MI).zextOrTrunc(Bits));
  if (Opc == SPIRV::OpConstantF && Ty->isFloatingPointTy())
    return ConstantFP::get(
        Ty, APFloat(Ty->getFltSemantics(), decodeNumImm(MI).zextOrTrunc(Bits)));
  return nullptr;
}

void SPIRVGlobalRegistry::restoreFromMIR(const MachineFunction &MF) {
  LLVMTypeRestorer Restorer(MF);
  for (const MachineInstr *MI : getTypeDecls(MF)) {
    assignSPIRVTypeToVReg(MI, getSPIRVTypeID(MI), MF);
    if (MI->getOpcode() == SPIRV::OpTypeStruct &&
        Restorer.hasDecoration(*MI, SPIRV::Decoration::Block))
      BlockDecoratedTypes.insert(MI);
    const Type *Ty = Restorer.get(*MI);
    if (!Ty)
      continue;
    SPIRVToLLVMType[MI] = Ty;
    // Match the keys of the getOrCreateOpType* functions.
    switch (MI->getOpcode()) {
    case SPIRV::OpTypeImage:
      add(SPIRV::irhandle_image(cast<TargetExtType>(Ty)->getTypeParameter(0),
                                MI),
          MI);
      break;
    case SPIRV::OpTypeSampledImage:
      add(SPIRV::irhandle_sampled_image(
              cast<TargetExtType>(Ty)->getTypeParameter(0),
              MF.getRegInfo().getVRegDef(MI->getOperand(1).getReg())),
          MI);
      break;
    case SPIRV::OpTypeSampler:
      add(SPIRV::irhandle_sampler(), MI);
      break;
    case SPIRV::OpTypeDeviceEvent:
      add(SPIRV::irhandle_event(), MI);
      break;
    case SPIRV::OpTypePipe:
      add(SPIRV::irhandle_pipe(MI->getOperand(1).getImm()), MI);
      break;
    case SPIRV::OpTypeUntypedPointerKHR:
      add(SPIRV::irhandle_untyped_pointer(getAS(MI)), MI);
      break;
    // The vkbuffer key replaces the type key, as add keeps one key per MI.
    case SPIRV::OpTypeStruct:
      if (auto *PushConstantTy = dyn_cast<TargetExtType>(Ty))
        add(SPIRV::irhandle_vkbuffer(PushConstantTy->getTypeParameter(0),
                                     SPIRV::StorageClass::PushConstant,
                                     /*IsWriteable=*/false),
            MI);
      else
        addTypeKey(Ty, Restorer.hasExplicitLayout(*MI), MI, MF);
      break;
    case SPIRV::OpTypePointer: {
      const MachineInstr *Block =
          MF.getRegInfo().getVRegDef(MI->getOperand(2).getReg());
      auto *BlockTy =
          dyn_cast<StructType>(cast<TypedPointerType>(Ty)->getElementType());
      if (BlockTy && BlockTy->getNumElements() == 1 &&
          Restorer.hasDecoration(*Block, SPIRV::Decoration::Block))
        add(SPIRV::irhandle_vkbuffer(
                BlockTy->getElementType(0), getPointerStorageClass(MI),
                !Restorer.hasDecoration(*Block,
                                        SPIRV::Decoration::NonWritable)),
            MI);
      else
        addTypeKey(Ty, Restorer.hasExplicitLayout(*MI), MI, MF);
      break;
    }
    default:
      addTypeKey(Ty, Restorer.hasExplicitLayout(*MI), MI, MF);
    }
  }

  // OpFunctions are MF, absent for the service function, then callee decls.
  const Module &M = *MF.getFunction().getParent();
  const Function *F = nullptr;
  bool IsFirstFunction =
      !MF.getFunction().hasFnAttribute(SPIRV_BACKEND_SERVICE_FUN_NAME);
  unsigned ArgIdx = 0;
  for (const MachineBasicBlock &MBB : MF) {
    for (const MachineInstr &MI : MBB) {
      switch (MI.getOpcode()) {
      case SPIRV::OpFunction:
        F = IsFirstFunction ? &MF.getFunction()
                            : M.getFunction(Restorer.getName(MI));
        IsFirstFunction = false;
        ArgIdx = 0;
        if (!F)
          break;
        recordFunctionDefinition(F, &MI.getOperand(0));
        addGlobalObject(F, &MF, MI.getOperand(0).getReg());
        if (F->isDeclaration())
          add(F, &MI);
        if (F->getReturnType()->isPointerTy())
          if (Type *ElemTy = llvm::getPointeeType(
                  Restorer.getOperandType(MI.getOperand(1))))
            addReturnType(
                F, TypedPointerType::get(
                       ElemTy, getPointerAddressSpace(F->getReturnType())));
        break;
      case SPIRV::OpFunctionParameter: {
        if (!F || ArgIdx >= F->arg_size())
          break;
        Argument *Arg = F->getArg(ArgIdx++);
        if (F->isDeclaration()) {
          add(Arg, &MI);
          if (Arg->getType()->isPointerTy())
            if (Type *ElemTy = llvm::getPointeeType(
                    Restorer.getOperandType(MI.getOperand(1))))
              addDeducedElementType(Arg, ElemTy);
        }
        addGlobalObject(Arg, &MF, MI.getOperand(0).getReg());
        break;
      }
      case SPIRV::OpVariable:
      case SPIRV::OpUntypedVariableKHR:
        if (MI.getOperand(2).getImm() == SPIRV::StorageClass::Function)
          break;
        if (const GlobalValue *GV = M.getNamedValue(Restorer.getName(MI))) {
          add(GV, &MI);
          addGlobalObject(GV, &MF, MI.getOperand(0).getReg());
        }
        break;
      // Element types SPIRVEmitIntrinsics deduced for globals.
      case TargetOpcode::G_GLOBAL_VALUE: {
        auto *GV = dyn_cast<GlobalVariable>(MI.getOperand(1).getGlobal());
        SPIRVTypeInst PtrTy =
            getSPIRVTypeForVReg(MI.getOperand(0).getReg(), &MF);
        if (!GV || !PtrTy)
          break;
        if (Type *ElemTy = llvm::getPointeeType(Restorer.get(*PtrTy)))
          addDeducedElementType(const_cast<GlobalVariable *>(GV), ElemTy);
        break;
      }
      }
    }
  }

  if (MF.empty())
    return;
  // Only entry block constants dominate all uses, keep the earliest.
  const SPIRVInstrInfo &TII = *MF.getSubtarget<SPIRVSubtarget>().getInstrInfo();
  for (const MachineInstr &MI : MF.front()) {
    if (!MI.getNumDefs() || !TII.isConstantInstr(MI))
      continue;
    Type *Ty = Restorer.getOperandType(MI.getOperand(1));
    const Constant *C = Ty ? getScalarConstant(MI, Ty) : nullptr;
    if (C && !find(C, &MF).isValid())
      add(C, &MI);
  }
}

SmallVector<std::pair<Register, Register>>
SPIRVGlobalRegistry::getVRegTypeIDs(const MachineFunction &MF) const {
  SmallVector<std::pair<Register, Register>> Res;
  auto TypesIt = VRegToTypeMap.find(&MF);
  if (TypesIt == VRegToTypeMap.end())
    return Res;
  // The map may hold erased instructions, so only compare pointers.
  SmallPtrSet<const MachineInstr *, 16> TypeInstrs;
  TypeInstrs.insert_range(getTypeDecls(MF));
  const MachineRegisterInfo &MRI = MF.getRegInfo();
  for (auto [Reg, Ty] : TypesIt->second) {
    if (!TypeInstrs.contains(Ty))
      continue;
    Register TypeReg = getSPIRVTypeID(Ty);
    if (TypeReg != Reg && !MRI.reg_empty(Reg))
      Res.emplace_back(Reg, TypeReg);
  }
  llvm::sort(Res);
  return Res;
}

static bool isContinuedInstr(const MachineInstr &MI) {
  switch (MI.getOpcode()) {
  case SPIRV::OpTypeStructContinuedINTEL:
  case SPIRV::OpConstantCompositeContinuedINTEL:
  case SPIRV::OpSpecConstantCompositeContinuedINTEL:
  case SPIRV::OpCompositeConstructContinuedINTEL:
    return true;
  default:
    return false;
  }
}

Register
SPIRVGlobalRegistry::getLastInsertedTypeReg(const MachineFunction &MF) const {
  auto It = LastInsertedTypeMap.find(&MF);
  if (It == LastInsertedTypeMap.end())
    return Register();
  // The map may hold an erased instruction, so only compare pointers.
  for (const MachineBasicBlock &MBB : MF) {
    for (const MachineInstr &MI : MBB) {
      if (&MI != It->second)
        continue;
      const MachineInstr *Head = &MI;
      while (isContinuedInstr(*Head) && Head->getPrevNode())
        Head = Head->getPrevNode();
      return Head->getNumDefs() ? Head->getOperand(0).getReg() : Register();
    }
  }
  return Register();
}

void SPIRVGlobalRegistry::setLastInsertedType(const MachineFunction &MF,
                                              MachineInstr *MI) {
  // Skip continued instructions to keep them adjacent to their head.
  while (MI->getNextNode() && isContinuedInstr(*MI->getNextNode()))
    MI = MI->getNextNode();
  LastInsertedTypeMap[&MF] = MI;
}

const MachineInstr *SPIRVGlobalRegistry::createConstOrTypeAtFunctionEntry(
    MachineIRBuilder &MIRBuilder,
    std::function<MachineInstr *(MachineIRBuilder &)> Op) {
  auto oldInsertPoint = MIRBuilder.getInsertPt();
  assert(oldInsertPoint.isValid() && "Builder must have insertion point set!");
  MachineBasicBlock *OldMBB = &MIRBuilder.getMBB();
  MachineBasicBlock *NewMBB = &*MIRBuilder.getMF().begin();

  auto LastInsertedType = LastInsertedTypeMap.find(CurMF);
  if (LastInsertedType != LastInsertedTypeMap.end()) {
    auto It = LastInsertedType->second->getIterator();
    // It might happen that this instruction was removed from the first MBB,
    // hence the Parent's check.
    MachineBasicBlock::iterator InsertAt;
    if (It->getParent() != NewMBB)
      InsertAt = oldInsertPoint->getParent() == NewMBB
                     ? oldInsertPoint
                     : getInsertPtValidEnd(NewMBB);
    else if (It->getNextNode())
      InsertAt = It->getNextNode()->getIterator();
    else
      InsertAt = getInsertPtValidEnd(NewMBB);
    MIRBuilder.setInsertPt(*NewMBB, InsertAt);
  } else {
    MIRBuilder.setInsertPt(*NewMBB, NewMBB->begin());
  }

  MachineInstr *ConstOrType = Op(MIRBuilder);
  // We expect all users of this function to insert definitions at the insertion
  // point set above that is always the first MBB.
  assert(ConstOrType->getParent() == NewMBB);
  setLastInsertedType(*CurMF, ConstOrType);

  MIRBuilder.setInsertPt(*OldMBB, oldInsertPoint);
  return ConstOrType;
}

SPIRVTypeInst SPIRVGlobalRegistry::getOpTypeVectorImpl(
    uint32_t NumElems, SPIRVTypeInst ElemType, MachineIRBuilder &MIRBuilder,
    bool IsLongVectorEXT) {
  if (ElemType.isPointer()) {
    if (!cast<SPIRVSubtarget>(MIRBuilder.getMF().getSubtarget())
             .canUseExtension(
                 SPIRV::Extension::SPV_INTEL_masked_gather_scatter)) {
      const Function &F = MIRBuilder.getMF().getFunction();
      F.getContext().diagnose(DiagnosticInfoUnsupported(
          F,
          "Vector of pointers requires SPV_INTEL_masked_gather_scatter "
          "extension",
          DebugLoc(), DS_Error));
    }
    // OpTypeVectorIdEXT requires a scalar Component Type.
    IsLongVectorEXT = false;
  } else {
    [[maybe_unused]] auto EleOpc = ElemType->getOpcode();
    assert((EleOpc == SPIRV::OpTypeInt || EleOpc == SPIRV::OpTypeFloat ||
            EleOpc == SPIRV::OpTypeBool) &&
           "Invalid vector element type");
  }

  return createConstOrTypeAtFunctionEntry(
      MIRBuilder, [&](MachineIRBuilder &MIRBuilder) {
        unsigned Op =
            IsLongVectorEXT ? SPIRV::OpTypeVectorIdEXT : SPIRV::OpTypeVector;
        Register VTy = createTypeVReg(MIRBuilder);
        Register Ty = getSPIRVTypeID(ElemType);
        auto MIB = MIRBuilder.buildInstr(Op).addDef(VTy).addUse(Ty);
        if (!IsLongVectorEXT)
          return MIB.addImm(NumElems);

        const auto &ST = MIRBuilder.getMF().getSubtarget<SPIRVSubtarget>();
        SPIRVTypeInst Int32Ty = getOrCreateSPIRVIntegerType(32, MIRBuilder);
        return MIB.addUse(getOrCreateConstInt(NumElems, *MIB.getInstr(),
                                              Int32Ty, *ST.getInstrInfo()));
      });
}

SPIRVTypeInst
SPIRVGlobalRegistry::getOpTypeVector(uint32_t NumElems, SPIRVTypeInst ElemType,
                                     MachineIRBuilder &MIRBuilder) {
  assert(NumElems >= 2 && "SPIR-V OpTypeVector requires at least 2 components");
  return getOpTypeVectorImpl(NumElems, ElemType, MIRBuilder);
}

SPIRVTypeInst SPIRVGlobalRegistry::getOpTypeVectorIdEXT(
    uint32_t NumElems, SPIRVTypeInst ElemType, MachineIRBuilder &MIRBuilder) {
  assert(NumElems != 2 && NumElems != 3 && NumElems != 4 &&
         (!MIRBuilder.getMF().getSubtarget<SPIRVSubtarget>().isKernel() ||
          (NumElems != 8 && NumElems != 16)) &&
         "SPIR-V OpTypeVectorIdExt should only be used for extended vectors");
  return getOpTypeVectorImpl(NumElems, ElemType, MIRBuilder, true);
}

Register SPIRVGlobalRegistry::getOrCreateConstFP(APFloat Val, MachineInstr &I,
                                                 SPIRVTypeInst SpvType,
                                                 const SPIRVInstrInfo &TII,
                                                 bool ZeroAsNull) {
  LLVMContext &Ctx = CurMF->getFunction().getContext();
  auto *const CF = ConstantFP::get(Ctx, Val);
  const MachineInstr *MI = findMI(CF, CurMF);
  if (MI && (MI->getOpcode() == SPIRV::OpConstantNull ||
             MI->getOpcode() == SPIRV::OpConstantF))
    return MI->getOperand(0).getReg();
  return createConstFP(CF, I, SpvType, TII, ZeroAsNull);
}

Register SPIRVGlobalRegistry::createConstFP(const ConstantFP *CF,
                                            MachineInstr &I,
                                            SPIRVTypeInst SpvType,
                                            const SPIRVInstrInfo &TII,
                                            bool ZeroAsNull) {
  unsigned BitWidth = getScalarOrVectorBitWidth(SpvType);
  Register Res =
      CurMF->getRegInfo().createGenericVirtualRegister(getRegType(SpvType));
  CurMF->getRegInfo().setRegClass(Res, &SPIRV::fIDRegClass);
  assignSPIRVTypeToVReg(SpvType, Res, *CurMF);

  MachineInstr *DepMI =
      const_cast<MachineInstr *>(static_cast<const MachineInstr *>(SpvType));
  MachineIRBuilder MIRBuilder(*DepMI->getParent(), DepMI->getIterator());
  const MachineInstr *Const = createConstOrTypeAtFunctionEntry(
      MIRBuilder, [&](MachineIRBuilder &MIRBuilder) {
        MachineInstrBuilder MIB;
        // In OpenCL OpConstantNull - Scalar floating point: +0.0 (all bits 0)
        if (CF->getValue().isPosZero() && ZeroAsNull) {
          MIB = MIRBuilder.buildInstr(SPIRV::OpConstantNull)
                    .addDef(Res)
                    .addUse(getSPIRVTypeID(SpvType));
        } else {
          MIB = MIRBuilder.buildInstr(SPIRV::OpConstantF)
                    .addDef(Res)
                    .addUse(getSPIRVTypeID(SpvType));
          addNumImm(APInt(BitWidth,
                          CF->getValueAPF().bitcastToAPInt().getZExtValue()),
                    MIB);
        }
        constrainSelectedInstRegOperands(MIB);
        return MIB;
      });
  add(CF, Const);
  return Res;
}

Register SPIRVGlobalRegistry::getOrCreateConstInt(uint64_t Val, MachineInstr &I,
                                                  SPIRVTypeInst SpvType,
                                                  const SPIRVInstrInfo &TII,
                                                  bool ZeroAsNull) {
  return getOrCreateConstInt(APInt(getScalarOrVectorBitWidth(SpvType), Val), I,
                             SpvType, TII, ZeroAsNull);
}

Register SPIRVGlobalRegistry::getOrCreateConstInt(const APInt &Val,
                                                  MachineInstr &I,
                                                  SPIRVTypeInst SpvType,
                                                  const SPIRVInstrInfo &TII,
                                                  bool ZeroAsNull) {
  auto *const CI = ConstantInt::get(
      cast<IntegerType>(getTypeForSPIRVType(SpvType))->getContext(), Val);
  const MachineInstr *MI = findMI(CI, CurMF);
  if (MI && (MI->getOpcode() == SPIRV::OpConstantNull ||
             MI->getOpcode() == SPIRV::OpConstantI))
    return MI->getOperand(0).getReg();
  return createConstInt(CI, I, SpvType, TII, ZeroAsNull);
}

Register SPIRVGlobalRegistry::createConstInt(const ConstantInt *CI,
                                             MachineInstr &I,
                                             SPIRVTypeInst SpvType,
                                             const SPIRVInstrInfo &TII,
                                             bool ZeroAsNull) {
  unsigned BitWidth = getScalarOrVectorBitWidth(SpvType);
  LLT LLTy = LLT::scalar(BitWidth);
  Register Res = CurMF->getRegInfo().createGenericVirtualRegister(LLTy);
  CurMF->getRegInfo().setRegClass(Res, &SPIRV::iIDRegClass);
  assignIntTypeToVReg(BitWidth, Res, I, TII);

  MachineInstr *DepMI =
      const_cast<MachineInstr *>(static_cast<const MachineInstr *>(SpvType));
  MachineIRBuilder MIRBuilder(*DepMI->getParent(), DepMI->getIterator());
  const MachineInstr *Const = createConstOrTypeAtFunctionEntry(
      MIRBuilder, [&](MachineIRBuilder &MIRBuilder) {
        MachineInstrBuilder MIB;
        if (BitWidth == 1) {
          MIB = MIRBuilder
                    .buildInstr(CI->isZero() ? SPIRV::OpConstantFalse
                                             : SPIRV::OpConstantTrue)
                    .addDef(Res)
                    .addUse(getSPIRVTypeID(SpvType));
        } else if (!CI->isZero() || !ZeroAsNull) {
          MIB = MIRBuilder.buildInstr(SPIRV::OpConstantI)
                    .addDef(Res)
                    .addUse(getSPIRVTypeID(SpvType));
          addNumImm(CI->getValue(), MIB);
        } else {
          MIB = MIRBuilder.buildInstr(SPIRV::OpConstantNull)
                    .addDef(Res)
                    .addUse(getSPIRVTypeID(SpvType));
        }
        constrainSelectedInstRegOperands(MIB);
        return MIB;
      });
  add(CI, Const);
  return Res;
}

Register SPIRVGlobalRegistry::buildConstantInt(uint64_t Val,
                                               MachineIRBuilder &MIRBuilder,
                                               SPIRVTypeInst SpvType,
                                               bool EmitIR, bool ZeroAsNull) {
  assert(SpvType);
  auto &MF = MIRBuilder.getMF();
  const IntegerType *Ty = cast<IntegerType>(getTypeForSPIRVType(SpvType));
  // TODO: Avoid implicit trunc?
  // See https://github.com/llvm/llvm-project/issues/112510.
  auto *const CI = ConstantInt::get(const_cast<IntegerType *>(Ty), Val,
                                    /*IsSigned=*/false, /*ImplicitTrunc=*/true);
  Register Res = find(CI, &MF);
  if (Res.isValid())
    return Res;

  unsigned BitWidth = getScalarOrVectorBitWidth(SpvType);
  LLT LLTy = LLT::scalar(BitWidth);
  MachineRegisterInfo &MRI = MF.getRegInfo();
  Res = MRI.createGenericVirtualRegister(LLTy);
  MRI.setRegClass(Res, &SPIRV::iIDRegClass);
  assignTypeToVReg(Ty, Res, MIRBuilder, SPIRV::AccessQualifier::ReadWrite,
                   EmitIR);

  const MachineInstr *Const = createConstOrTypeAtFunctionEntry(
      MIRBuilder, [&](MachineIRBuilder &MIRBuilder) {
        if (EmitIR)
          return MIRBuilder.buildConstant(Res, *CI);
        Register SpvTypeReg = getSPIRVTypeID(SpvType);
        MachineInstrBuilder MIB;
        if (Val || !ZeroAsNull) {
          MIB = MIRBuilder.buildInstr(SPIRV::OpConstantI)
                    .addDef(Res)
                    .addUse(SpvTypeReg);
          addNumImm(APInt(BitWidth, Val), MIB);
        } else {
          MIB = MIRBuilder.buildInstr(SPIRV::OpConstantNull)
                    .addDef(Res)
                    .addUse(SpvTypeReg);
        }
        constrainSelectedInstRegOperands(MIB);
        return MIB;
      });
  add(CI, Const);
  return Res;
}

Register SPIRVGlobalRegistry::buildConstantFP(APFloat Val,
                                              MachineIRBuilder &MIRBuilder,
                                              SPIRVTypeInst SpvType) {
  auto &MF = MIRBuilder.getMF();
  LLVMContext &Ctx = MF.getFunction().getContext();
  if (!SpvType)
    SpvType = getOrCreateSPIRVType(Type::getFloatTy(Ctx), MIRBuilder,
                                   SPIRV::AccessQualifier::ReadWrite, true);
  auto *const CF = ConstantFP::get(Ctx, Val);
  Register Res = find(CF, &MF);
  if (Res.isValid())
    return Res;

  Res = MF.getRegInfo().createGenericVirtualRegister(getRegType(SpvType));
  MF.getRegInfo().setRegClass(Res, &SPIRV::fIDRegClass);
  assignSPIRVTypeToVReg(SpvType, Res, MF);

  const MachineInstr *Const = createConstOrTypeAtFunctionEntry(
      MIRBuilder, [&](MachineIRBuilder &MIRBuilder) {
        MachineInstrBuilder MIB;
        MIB = MIRBuilder.buildInstr(SPIRV::OpConstantF)
                  .addDef(Res)
                  .addUse(getSPIRVTypeID(SpvType));
        addNumImm(CF->getValueAPF().bitcastToAPInt(), MIB);
        return MIB;
      });
  add(CF, Const);
  return Res;
}

Register SPIRVGlobalRegistry::getOrCreateBaseRegister(
    Constant *Val, MachineInstr &I, SPIRVTypeInst SpvType,
    const SPIRVInstrInfo &TII, unsigned BitWidth, bool ZeroAsNull) {
  SPIRVTypeInst Type = SpvType;
  if (isVectorType(SpvType) || SpvType->getOpcode() == SPIRV::OpTypeArray) {
    auto EleTypeReg = SpvType->getOperand(1).getReg();
    Type = getSPIRVTypeForVReg(EleTypeReg);
  }
  if (Type->getOpcode() == SPIRV::OpTypeFloat) {
    SPIRVTypeInst SpvBaseType = getOrCreateSPIRVFloatType(BitWidth, I, TII);
    return getOrCreateConstFP(cast<ConstantFP>(Val)->getValue(), I, SpvBaseType,
                              TII, ZeroAsNull);
  }
  assert(Type->getOpcode() == SPIRV::OpTypeInt);
  SPIRVTypeInst SpvBaseType = getOrCreateSPIRVIntegerType(BitWidth, I, TII);
  return getOrCreateConstInt(Val->getUniqueInteger(), I, SpvBaseType, TII,
                             ZeroAsNull);
}

Register SPIRVGlobalRegistry::getOrCreateCompositeOrNull(
    Constant *Val, MachineInstr &I, SPIRVTypeInst SpvType,
    const SPIRVInstrInfo &TII, Constant *CA, unsigned BitWidth,
    unsigned ElemCnt, bool ZeroAsNull) {
  if (Register R = find(CA, CurMF); R.isValid())
    return R;

  bool IsNull = Val->isNullValue() && ZeroAsNull;
  Register ElemReg;
  if (!IsNull)
    ElemReg =
        getOrCreateBaseRegister(Val, I, SpvType, TII, BitWidth, ZeroAsNull);

  LLT LLTy = LLT::scalar(64);
  Register Res = CurMF->getRegInfo().createGenericVirtualRegister(LLTy);
  CurMF->getRegInfo().setRegClass(Res, getRegClass(SpvType));
  assignSPIRVTypeToVReg(SpvType, Res, *CurMF);

  MachineInstr *DepMI =
      const_cast<MachineInstr *>(static_cast<const MachineInstr *>(SpvType));
  MachineIRBuilder MIRBuilder(*DepMI->getParent(), DepMI->getIterator());
  const MachineInstr *NewMI = createConstOrTypeAtFunctionEntry(
      MIRBuilder, [&](MachineIRBuilder &MIRBuilder) {
        MachineInstrBuilder MIB;
        if (!IsNull) {
          MIB = MIRBuilder.buildInstr(SPIRV::OpConstantComposite)
                    .addDef(Res)
                    .addUse(getSPIRVTypeID(SpvType));
          for (unsigned i = 0; i < ElemCnt; ++i)
            MIB.addUse(ElemReg);
        } else {
          MIB = MIRBuilder.buildInstr(SPIRV::OpConstantNull)
                    .addDef(Res)
                    .addUse(getSPIRVTypeID(SpvType));
        }
        constrainSelectedInstRegOperands(MIB);
        return MIB;
      });
  add(CA, NewMI);
  return Res;
}

Register SPIRVGlobalRegistry::getOrCreateConstVector(uint64_t Val,
                                                     MachineInstr &I,
                                                     SPIRVTypeInst SpvType,
                                                     const SPIRVInstrInfo &TII,
                                                     bool ZeroAsNull) {
  return getOrCreateConstVector(APInt(getScalarOrVectorBitWidth(SpvType), Val),
                                I, SpvType, TII, ZeroAsNull);
}

Register SPIRVGlobalRegistry::getOrCreateConstVector(const APInt &Val,
                                                     MachineInstr &I,
                                                     SPIRVTypeInst SpvType,
                                                     const SPIRVInstrInfo &TII,
                                                     bool ZeroAsNull) {
  const Type *LLVMTy = getTypeForSPIRVType(SpvType);
  assert(LLVMTy->isVectorTy() &&
         "Expected vector type for constant vector creation");
  const FixedVectorType *LLVMVecTy = cast<FixedVectorType>(LLVMTy);
  Type *LLVMBaseTy = LLVMVecTy->getElementType();
  [[maybe_unused]] const auto &ST = I.getMF()->getSubtarget<SPIRVSubtarget>();
  assert((LLVMBaseTy->isIntegerTy() ||
          (LLVMBaseTy->isPointerTy() &&
           ST.canUseExtension(
               SPIRV::Extension::SPV_INTEL_masked_gather_scatter))) &&
         "Expected either integer element type for APInt constant vector or "
         "pointer type if the SPV_INTEL_masked_gather_scatter extension is "
         "enabled!");
  Constant *ConstVal = nullptr;
  if (LLVMBaseTy->isIntegerTy()) {
    ConstVal = ConstantInt::get(LLVMBaseTy, Val);
  } else {
    if (Val.isZero())
      ConstVal = ConstantPointerNull::get(LLVMBaseTy);
    else
      llvm_unreachable("Vectors of non-null constant pointers unimplemented!");
  }
  auto *ConstVec =
      ConstantVector::getSplat(LLVMVecTy->getElementCount(), ConstVal);
  unsigned BW = getScalarOrVectorBitWidth(SpvType);
  return getOrCreateCompositeOrNull(ConstVal, I, SpvType, TII, ConstVec, BW,
                                    getScalarOrVectorComponentCount(SpvType),
                                    ZeroAsNull);
}

Register SPIRVGlobalRegistry::getOrCreateConstVector(APFloat Val,
                                                     MachineInstr &I,
                                                     SPIRVTypeInst SpvType,
                                                     const SPIRVInstrInfo &TII,
                                                     bool ZeroAsNull) {
  const Type *LLVMTy = getTypeForSPIRVType(SpvType);
  assert(LLVMTy->isVectorTy());
  const FixedVectorType *LLVMVecTy = cast<FixedVectorType>(LLVMTy);
  Type *LLVMBaseTy = LLVMVecTy->getElementType();
  assert(LLVMBaseTy->isFloatingPointTy());
  auto *ConstVal = ConstantFP::get(LLVMBaseTy, Val);
  auto *ConstVec =
      ConstantVector::getSplat(LLVMVecTy->getElementCount(), ConstVal);
  unsigned BW = getScalarOrVectorBitWidth(SpvType);
  return getOrCreateCompositeOrNull(ConstVal, I, SpvType, TII, ConstVec, BW,
                                    getScalarOrVectorComponentCount(SpvType),
                                    ZeroAsNull);
}

Register SPIRVGlobalRegistry::getOrCreateConstIntArray(
    uint64_t Val, size_t Num, MachineInstr &I, SPIRVTypeInst SpvType,
    const SPIRVInstrInfo &TII) {
  const Type *LLVMTy = getTypeForSPIRVType(SpvType);
  assert(LLVMTy->isArrayTy());
  const ArrayType *LLVMArrTy = cast<ArrayType>(LLVMTy);
  Type *LLVMBaseTy = LLVMArrTy->getElementType();
  Constant *CI = ConstantInt::get(LLVMBaseTy, Val);
  SPIRVTypeInst SpvBaseTy =
      getSPIRVTypeForVReg(SpvType->getOperand(1).getReg());
  unsigned BW = getScalarOrVectorBitWidth(SpvBaseTy);
  // The following is reasonably unique key that is better that [Val]. The naive
  // alternative would be something along the lines of:
  //   SmallVector<Constant *> NumCI(Num, CI);
  //   Constant *UniqueKey =
  //     ConstantArray::get(const_cast<ArrayType*>(LLVMArrTy), NumCI);
  // that would be a truly unique but dangerous key, because it could lead to
  // the creation of constants of arbitrary length (that is, the parameter of
  // memset) which were missing in the original module.
  Type *I64Ty = Type::getInt64Ty(LLVMBaseTy->getContext());
  Constant *UniqueKey = ConstantStruct::getAnon(
      {PoisonValue::get(const_cast<ArrayType *>(LLVMArrTy)),
       ConstantInt::get(LLVMBaseTy, Val), ConstantInt::get(I64Ty, Num)});
  return getOrCreateCompositeOrNull(CI, I, SpvType, TII, UniqueKey, BW,
                                    LLVMArrTy->getNumElements());
}

Register SPIRVGlobalRegistry::getOrCreateIntCompositeOrNull(
    uint64_t Val, MachineIRBuilder &MIRBuilder, SPIRVTypeInst SpvType,
    bool EmitIR, Constant *CA, unsigned BitWidth, unsigned ElemCnt) {
  if (Register R = find(CA, CurMF); R.isValid())
    return R;

  Register ElemReg;
  if (Val || EmitIR) {
    SPIRVTypeInst SpvBaseType =
        getOrCreateSPIRVIntegerType(BitWidth, MIRBuilder);
    ElemReg = buildConstantInt(Val, MIRBuilder, SpvBaseType, EmitIR);
  }
  LLT LLTy = EmitIR ? LLT::fixed_vector(ElemCnt, BitWidth) : LLT::scalar(64);
  Register Res = CurMF->getRegInfo().createGenericVirtualRegister(LLTy);
  CurMF->getRegInfo().setRegClass(Res, &SPIRV::iIDRegClass);
  assignSPIRVTypeToVReg(SpvType, Res, *CurMF);

  const MachineInstr *NewMI = createConstOrTypeAtFunctionEntry(
      MIRBuilder, [&](MachineIRBuilder &MIRBuilder) {
        if (EmitIR)
          return MIRBuilder.buildSplatBuildVector(Res, ElemReg);

        if (Val) {
          auto MIB = MIRBuilder.buildInstr(SPIRV::OpConstantComposite)
                         .addDef(Res)
                         .addUse(getSPIRVTypeID(SpvType));
          for (unsigned i = 0; i < ElemCnt; ++i)
            MIB.addUse(ElemReg);
          return MIB;
        }

        return MIRBuilder.buildInstr(SPIRV::OpConstantNull)
            .addDef(Res)
            .addUse(getSPIRVTypeID(SpvType));
      });
  add(CA, NewMI);
  return Res;
}

Register SPIRVGlobalRegistry::getOrCreateConsIntVector(
    uint64_t Val, MachineIRBuilder &MIRBuilder, SPIRVTypeInst SpvType,
    bool EmitIR) {
  const Type *LLVMTy = getTypeForSPIRVType(SpvType);
  assert(LLVMTy->isVectorTy());
  const FixedVectorType *LLVMVecTy = cast<FixedVectorType>(LLVMTy);
  Type *LLVMBaseTy = LLVMVecTy->getElementType();
  const auto ConstInt = ConstantInt::get(LLVMBaseTy, Val);
  auto ConstVec =
      ConstantVector::getSplat(LLVMVecTy->getElementCount(), ConstInt);
  unsigned BW = getScalarOrVectorBitWidth(SpvType);
  return getOrCreateIntCompositeOrNull(
      Val, MIRBuilder, SpvType, EmitIR, ConstVec, BW,
      getScalarOrVectorComponentCount(SpvType));
}

Register
SPIRVGlobalRegistry::getOrCreateConstNullPtr(MachineIRBuilder &MIRBuilder,
                                             SPIRVTypeInst SpvType) {
  const Type *Ty = getTypeForSPIRVType(SpvType);
  unsigned AddressSpace = typeToAddressSpace(Ty);
  Type *ElemTy = ::getPointeeType(Ty);
  assert(ElemTy);
  const Constant *CP = ConstantTargetNone::get(
      dyn_cast<TargetExtType>(getTypedPointerWrapper(ElemTy, AddressSpace)));
  Register Res = find(CP, CurMF);
  if (Res.isValid())
    return Res;

  LLT LLTy = LLT::pointer(AddressSpace, getPointerSize());
  Res = CurMF->getRegInfo().createGenericVirtualRegister(LLTy);
  CurMF->getRegInfo().setRegClass(Res, &SPIRV::pIDRegClass);
  assignSPIRVTypeToVReg(SpvType, Res, *CurMF);

  const MachineInstr *NewMI = createConstOrTypeAtFunctionEntry(
      MIRBuilder, [&](MachineIRBuilder &MIRBuilder) {
        return MIRBuilder.buildInstr(SPIRV::OpConstantNull)
            .addDef(Res)
            .addUse(getSPIRVTypeID(SpvType));
      });
  add(CP, NewMI);
  return Res;
}

Register
SPIRVGlobalRegistry::buildConstantSampler(Register ResReg, unsigned AddrMode,
                                          unsigned Param, unsigned FilerMode,
                                          MachineIRBuilder &MIRBuilder) {
  auto Sampler =
      ResReg.isValid()
          ? ResReg
          : MIRBuilder.getMRI()->createVirtualRegister(&SPIRV::iIDRegClass);
  SPIRVTypeInst TypeSampler = getOrCreateOpTypeSampler(MIRBuilder);
  Register TypeSamplerReg = getSPIRVTypeID(TypeSampler);
  // We cannot use createOpType() logic here, because of the
  // GlobalISel/IRTranslator.cpp check for a tail call that expects that
  // MIRBuilder.getInsertPt() has a previous instruction. If this constant is
  // inserted as a result of "__translate_sampler_initializer()" this would
  // break this IRTranslator assumption.
  MIRBuilder.buildInstr(SPIRV::OpConstantSampler)
      .addDef(Sampler)
      .addUse(TypeSamplerReg)
      .addImm(AddrMode)
      .addImm(Param)
      .addImm(FilerMode);
  return Sampler;
}

Register SPIRVGlobalRegistry::buildGlobalVariable(
    Register ResVReg, SPIRVTypeInst BaseType, StringRef Name,
    const GlobalValue *GV, SPIRV::StorageClass::StorageClass Storage,
    const MachineInstr *Init, bool IsConst,
    const std::optional<SPIRV::LinkageType::LinkageType> &LinkageType,
    MachineIRBuilder &MIRBuilder, bool IsInstSelector) {
  const GlobalVariable *GVar = nullptr;
  if (GV) {
    GVar = cast<const GlobalVariable>(GV);
  } else {
    // If GV is not passed explicitly, use the name to find or construct
    // the global variable.
    Module *M = MIRBuilder.getMF().getFunction().getParent();
    GVar = M->getGlobalVariable(Name);
    if (GVar == nullptr) {
      const Type *Ty = getTypeForSPIRVType(BaseType); // TODO: check type.
      if (auto *TPTy = dyn_cast<TypedPointerType>(Ty))
        Ty = PointerType::get(M->getContext(), TPTy->getAddressSpace());
      // Module takes ownership of the global var.
      GVar = new GlobalVariable(*M, const_cast<Type *>(Ty), false,
                                GlobalValue::ExternalLinkage, nullptr,
                                Twine(Name));
    }
    GV = GVar;
  }

  const MachineFunction *MF = &MIRBuilder.getMF();
  Register Reg = find(GVar, MF);
  if (Reg.isValid()) {
    if (Reg != ResVReg)
      MIRBuilder.buildCopy(ResVReg, Reg);
    return ResVReg;
  }

  // Emit the OpVariable into the entry block to ensure the def dominates
  // all uses across all MBBs.
  MachineBasicBlock &EntryBB = MIRBuilder.getMF().front();
  MachineIRBuilder GVBuilder(MIRBuilder.getState());
  if (&GVBuilder.getMBB() != &EntryBB)
    GVBuilder.setInsertPt(EntryBB, getOpVariableMBBIt(MIRBuilder.getMF()));

  // Pointers to opaque types stay typed even with the extension on, so emit the
  // untyped variant only when the result is actually an untyped pointer.
  const bool UseUntypedPointers =
      BaseType->getOpcode() == SPIRV::OpTypeUntypedPointerKHR;
  const unsigned VariableOpcode =
      UseUntypedPointers ? SPIRV::OpUntypedVariableKHR : SPIRV::OpVariable;

  auto MIB = GVBuilder.buildInstr(VariableOpcode)
                 .addDef(ResVReg)
                 .addUse(getSPIRVTypeID(BaseType))
                 .addImm(static_cast<uint32_t>(Storage));

  // OpUntypedVariableKHR takes an extra Data Type operand right after the
  // storage class, holding the global's value type.
  if (UseUntypedPointers) {
    SPIRVTypeInst DataType = getPointeeType(BaseType);
    if (!DataType)
      DataType = getOrCreateSPIRVType(GV->getValueType(), GVBuilder,
                                      SPIRV::AccessQualifier::ReadWrite,
                                      /*EmitIR=*/false);
    if (!DataType) {
      const Function &F = MIRBuilder.getMF().getFunction();
      F.getContext().diagnose(DiagnosticInfoUnsupported(
          F,
          "Could not deduce the data type of untyped global variable '" +
              GVar->getName() + "'",
          DebugLoc(), DS_Error));
      // Recover with i8 so that codegen can finish and report the error.
      DataType =
          getOrCreateSPIRVType(Type::getInt8Ty(F.getContext()), GVBuilder,
                               SPIRV::AccessQualifier::ReadWrite,
                               /*EmitIR=*/false);
    }
    MIB.addUse(getSPIRVTypeID(DataType));
  }

  if (Init)
    MIB.addUse(Init->getOperand(0).getReg());
  // ISel may introduce a new register on this step, so we need to add it to
  // DT and correct its type avoiding fails on the next stage.
  if (IsInstSelector) {
    constrainSelectedInstRegOperands(MIB);
  }
  add(GVar, MIB);

  Reg = MIB->getOperand(0).getReg();
  addGlobalObject(GVar, MF, Reg);

  // Set to Reg the same type as ResVReg has.
  auto MRI = MIRBuilder.getMRI();
  if (Reg != ResVReg) {
    LLT RegLLTy =
        LLT::pointer(MRI->getType(ResVReg).getAddressSpace(), getPointerSize());
    MRI->setType(Reg, RegLLTy);
    assignSPIRVTypeToVReg(BaseType, Reg, MIRBuilder.getMF());
  } else {
    // Our knowledge about the type may be updated.
    // If that's the case, we need to update a type
    // associated with the register.
    SPIRVTypeInst DefType = getSPIRVTypeForVReg(ResVReg);
    if (!DefType || DefType != SPIRVTypeInst(BaseType))
      assignSPIRVTypeToVReg(BaseType, Reg, MIRBuilder.getMF());
  }

  // If it's a global variable with name, output OpName for it.
  if (GVar && GVar->hasName())
    buildOpName(Reg, GVar->getName(), MIRBuilder);

  // Output decorations for the GV.
  // TODO: maybe move to GenerateDecorations pass.
  const SPIRVSubtarget &ST =
      cast<SPIRVSubtarget>(MIRBuilder.getMF().getSubtarget());
  if (IsConst && !ST.isShader())
    buildOpDecorate(Reg, MIRBuilder, SPIRV::Decoration::Constant, {});

  if (GVar && GVar->getAlign().valueOrOne().value() != 1 && !ST.isShader()) {
    unsigned Alignment = (unsigned)GVar->getAlign().valueOrOne().value();
    buildOpDecorate(Reg, MIRBuilder, SPIRV::Decoration::Alignment, {Alignment});
  }

  if (LinkageType)
    buildOpDecorate(Reg, MIRBuilder, SPIRV::Decoration::LinkageAttributes,
                    {static_cast<uint32_t>(*LinkageType)}, Name);

  SPIRV::BuiltIn::BuiltIn BuiltInId;
  if (getSpirvBuiltInIdByName(Name, BuiltInId))
    buildOpDecorate(Reg, MIRBuilder, SPIRV::Decoration::BuiltIn,
                    {static_cast<uint32_t>(BuiltInId)});

  // If it's a global variable with "spirv.Decorations" metadata node
  // recognize it as a SPIR-V friendly LLVM IR and parse "spirv.Decorations"
  // arguments.
  MDNode *GVarMD = nullptr;
  if (GVar && (GVarMD = GVar->getMetadata("spirv.Decorations")) != nullptr)
    buildOpSpirvDecorations(Reg, MIRBuilder, GVarMD, ST);

  return Reg;
}

// Returns a name based on the Type. Notes that this does not look at
// decorations, and will return the same string for two types that are the same
// except for decorations.
Register SPIRVGlobalRegistry::getOrCreateGlobalVariableWithBinding(
    SPIRVTypeInst VarType, uint32_t Set, uint32_t Binding, StringRef Name,
    MachineIRBuilder &MIRBuilder) {
  Register VarReg =
      MIRBuilder.getMRI()->createVirtualRegister(&SPIRV::iIDRegClass);

  buildGlobalVariable(VarReg, VarType, Name, nullptr,
                      getPointerStorageClass(VarType), nullptr, false,
                      std::nullopt, MIRBuilder, false);

  buildOpDecorate(VarReg, MIRBuilder, SPIRV::Decoration::DescriptorSet, {Set});
  buildOpDecorate(VarReg, MIRBuilder, SPIRV::Decoration::Binding, {Binding});
  return VarReg;
}

// TODO: Double check the calls to getOpTypeArray to make sure that `ElemType`
// is explicitly laid out when required.
SPIRVTypeInst SPIRVGlobalRegistry::getOpTypeArray(uint32_t NumElems,
                                                  SPIRVTypeInst ElemType,
                                                  MachineIRBuilder &MIRBuilder,
                                                  bool ExplicitLayoutRequired,
                                                  bool EmitIR) {
  assert((ElemType->getOpcode() != SPIRV::OpTypeVoid) &&
         "Invalid array element type");
  SPIRVTypeInst SpvTypeInt32 = getOrCreateSPIRVIntegerType(32, MIRBuilder);
  SPIRVTypeInst ArrayType = nullptr;
  const SPIRVSubtarget &ST =
      cast<SPIRVSubtarget>(MIRBuilder.getMF().getSubtarget());
  if (NumElems != 0) {
    Register NumElementsVReg =
        buildConstantInt(NumElems, MIRBuilder, SpvTypeInt32, EmitIR);
    ArrayType = createConstOrTypeAtFunctionEntry(
        MIRBuilder, [&](MachineIRBuilder &MIRBuilder) {
          return MIRBuilder.buildInstr(SPIRV::OpTypeArray)
              .addDef(createTypeVReg(MIRBuilder))
              .addUse(getSPIRVTypeID(ElemType))
              .addUse(NumElementsVReg);
        });
  } else if (ST.getTargetTriple().getVendor() == Triple::VendorType::AMD) {
    // We set the array size to the token UINT64_MAX value, which is generally
    // illegal (the maximum legal size is 61-bits) for the foreseeable future.
    SPIRVTypeInst SpvTypeInt64 = getOrCreateSPIRVIntegerType(64, MIRBuilder);
    Register NumElementsVReg =
        buildConstantInt(UINT64_MAX, MIRBuilder, SpvTypeInt64, EmitIR);
    ArrayType = createConstOrTypeAtFunctionEntry(
        MIRBuilder, [&](MachineIRBuilder &MIRBuilder) {
          return MIRBuilder.buildInstr(SPIRV::OpTypeArray)
              .addDef(createTypeVReg(MIRBuilder))
              .addUse(getSPIRVTypeID(ElemType))
              .addUse(NumElementsVReg);
        });
  } else {
    if (!ST.isShader()) {
      llvm::reportFatalUsageError(
          "Runtime arrays are not allowed in non-shader "
          "SPIR-V modules");
      return nullptr;
    }
    ArrayType = createConstOrTypeAtFunctionEntry(
        MIRBuilder, [&](MachineIRBuilder &MIRBuilder) {
          return MIRBuilder.buildInstr(SPIRV::OpTypeRuntimeArray)
              .addDef(createTypeVReg(MIRBuilder))
              .addUse(getSPIRVTypeID(ElemType));
        });
  }

  if (ExplicitLayoutRequired && !isResourceType(ElemType)) {
    Type *ET = const_cast<Type *>(getTypeForSPIRVType(ElemType));
    addArrayStrideDecorations(ArrayType->defs().begin()->getReg(), ET,
                              MIRBuilder);
  }

  return ArrayType;
}

SPIRVTypeInst
SPIRVGlobalRegistry::getOpTypeOpaque(const StructType *Ty,
                                     MachineIRBuilder &MIRBuilder) {
  assert(Ty->hasName());
  StringRef Name = Ty->hasName() ? Ty->getName() : "";
  Register ResVReg = createTypeVReg(MIRBuilder);
  return createConstOrTypeAtFunctionEntry(
      MIRBuilder, [&](MachineIRBuilder &MIRBuilder) {
        auto MIB = MIRBuilder.buildInstr(SPIRV::OpTypeOpaque).addDef(ResVReg);
        addStringImm(Name, MIB);
        buildOpName(ResVReg, Name, MIRBuilder);
        return MIB;
      });
}

SPIRVTypeInst SPIRVGlobalRegistry::getOpTypeStruct(
    const StructType *Ty, MachineIRBuilder &MIRBuilder,
    SPIRV::AccessQualifier::AccessQualifier AccQual,
    StructOffsetDecorator Decorator, bool EmitIR) {
  Type *OriginalElementType = nullptr;
  uint64_t TotalSize = 0;
  if (matchPeeledArrayPattern(Ty, OriginalElementType, TotalSize)) {
    SPIRVTypeInst ElementSPIRVType = findSPIRVType(
        OriginalElementType, MIRBuilder, AccQual,
        /* ExplicitLayoutRequired= */ Decorator != nullptr, EmitIR);
    return getOpTypeArray(TotalSize, ElementSPIRVType, MIRBuilder,
                          /*ExplicitLayoutRequired=*/Decorator != nullptr,
                          EmitIR);
  }

  const SPIRVSubtarget &ST =
      cast<SPIRVSubtarget>(MIRBuilder.getMF().getSubtarget());
  SmallVector<Register, 4> FieldTypes;
  constexpr unsigned MaxWordCount = UINT16_MAX;
  const size_t NumElements = Ty->getNumElements();

  size_t MaxNumElements = MaxWordCount - 2;
  size_t SPIRVStructNumElements = NumElements;
  if (NumElements > MaxNumElements) {
    // Do adjustments for continued instructions.
    SPIRVStructNumElements = MaxNumElements;
    MaxNumElements = MaxWordCount - 1;
  }

  for (const auto &[Idx, Elem] : enumerate(Ty->elements())) {
    SPIRVTypeInst ElemTy;
    auto *PadTy = dyn_cast<TargetExtType>(Elem);
    if (PadTy && PadTy->getName() == "spirv.Padding")
      ElemTy = getOrCreatePaddingType(
          MIRBuilder, PadTy->getIntParameter(0),
          DL.getStructLayout(const_cast<StructType *>(Ty))
              ->getElementOffset(Idx));
    else
      ElemTy = findSPIRVType(toTypedPointer(Elem), MIRBuilder, AccQual,
                             /* ExplicitLayoutRequired= */ Decorator != nullptr,
                             EmitIR);
    assert(ElemTy && ElemTy->getOpcode() != SPIRV::OpTypeVoid &&
           "Invalid struct element type");
    FieldTypes.push_back(getSPIRVTypeID(ElemTy));
  }
  Register ResVReg = createTypeVReg(MIRBuilder);
  if (Ty->hasName())
    buildOpName(ResVReg, Ty->getName(), MIRBuilder);
  if (Ty->isPacked() && !ST.isShader())
    buildOpDecorate(ResVReg, MIRBuilder, SPIRV::Decoration::CPacked, {});

  SPIRVTypeInst SPVType = createConstOrTypeAtFunctionEntry(
      MIRBuilder, [&](MachineIRBuilder &MIRBuilder) {
        auto MIBStruct =
            MIRBuilder.buildInstr(SPIRV::OpTypeStruct).addDef(ResVReg);
        for (size_t I = 0; I < SPIRVStructNumElements; ++I)
          MIBStruct.addUse(FieldTypes[I]);
        for (size_t I = SPIRVStructNumElements; I < NumElements;
             I += MaxNumElements) {
          auto MIBCont =
              MIRBuilder.buildInstr(SPIRV::OpTypeStructContinuedINTEL);
          for (size_t J = I; J < std::min(I + MaxNumElements, NumElements); ++J)
            MIBCont.addUse(FieldTypes[J]);
        }
        return MIBStruct;
      });

  if (Decorator)
    Decorator(SPVType->defs().begin()->getReg());

  return SPVType;
}

SPIRVTypeInst SPIRVGlobalRegistry::getOrCreateSpecialType(
    const Type *Ty, MachineIRBuilder &MIRBuilder,
    SPIRV::AccessQualifier::AccessQualifier AccQual) {
  assert(isSpecialOpaqueType(Ty) && "Not a special opaque builtin type");
  return SPIRV::lowerBuiltinType(Ty, AccQual, MIRBuilder, this);
}

SPIRVTypeInst SPIRVGlobalRegistry::getOpTypePointer(
    SPIRV::StorageClass::StorageClass SC, SPIRVTypeInst ElemType,
    MachineIRBuilder &MIRBuilder, Register Reg) {
  // Check if we should use untyped pointers.
  const SPIRVSubtarget &ST =
      cast<SPIRVSubtarget>(MIRBuilder.getMF().getSubtarget());
  if (shouldUseUntypedPointer(ElemType, ST))
    return getOrCreateSPIRVUntypedPointerType(SC, MIRBuilder);

  if (!Reg.isValid())
    Reg = createTypeVReg(MIRBuilder);

  return createConstOrTypeAtFunctionEntry(MIRBuilder, [&](MachineIRBuilder
                                                              &MIRBuilder) {
    return MIRBuilder.buildInstr(SPIRV::OpTypePointer)
        .addDef(Reg)
        .addImm(static_cast<uint32_t>(SC))
        .addUse(getSPIRVTypeID(ElemType));
  });
}

SPIRVTypeInst SPIRVGlobalRegistry::getOpTypeFunction(
    const FunctionType *Ty, SPIRVTypeInst RetType,
    const SmallVectorImpl<SPIRVTypeInst> &ArgTypes,
    MachineIRBuilder &MIRBuilder) {
  const SPIRVSubtarget *ST =
      static_cast<const SPIRVSubtarget *>(&MIRBuilder.getMF().getSubtarget());
  if (Ty->isVarArg() && ST->isShader()) {
    Function &Fn = MIRBuilder.getMF().getFunction();
    Ty->getContext().diagnose(DiagnosticInfoUnsupported(
        Fn, "SPIR-V shaders do not support variadic functions",
        MIRBuilder.getDebugLoc()));
  }
  return createConstOrTypeAtFunctionEntry(MIRBuilder, [&](MachineIRBuilder
                                                              &MIRBuilder) {
    auto MIB = MIRBuilder.buildInstr(SPIRV::OpTypeFunction)
                   .addDef(createTypeVReg(MIRBuilder))
                   .addUse(getSPIRVTypeID(RetType));
    for (auto &ArgType : ArgTypes)
      MIB.addUse(getSPIRVTypeID(ArgType));
    return MIB;
  });
}

SPIRVTypeInst SPIRVGlobalRegistry::getOrCreateOpTypeFunctionWithArgs(
    const Type *Ty, SPIRVTypeInst RetType,
    const SmallVectorImpl<SPIRVTypeInst> &ArgTypes,
    MachineIRBuilder &MIRBuilder) {
  if (const MachineInstr *MI = findMI(Ty, false, &MIRBuilder.getMF()))
    return MI;
  const MachineInstr *NewMI =
      getOpTypeFunction(cast<FunctionType>(Ty), RetType, ArgTypes, MIRBuilder);
  add(Ty, false, NewMI);
  return finishCreatingSPIRVType(Ty, NewMI);
}

SPIRVTypeInst SPIRVGlobalRegistry::findSPIRVType(
    const Type *Ty, MachineIRBuilder &MIRBuilder,
    SPIRV::AccessQualifier::AccessQualifier AccQual,
    bool ExplicitLayoutRequired, bool EmitIR) {
  const auto &STI = MIRBuilder.getMF().getSubtarget<SPIRVSubtarget>();
  // Treat <1 x T> as T if the SPV_EXT_long_vector extension is not available.
  if (auto *FVT = dyn_cast<FixedVectorType>(Ty);
      FVT && FVT->getNumElements() == 1 &&
      !STI.canUseExtension(SPIRV::Extension::SPV_EXT_long_vector))
    return findSPIRVType(FVT->getElementType(), MIRBuilder, AccQual,
                         ExplicitLayoutRequired, EmitIR);
  Ty = adjustIntTypeByWidth(Ty);
  // TODO: findMI needs to know if a layout is required.
  if (const MachineInstr *MI =
          findMI(Ty, ExplicitLayoutRequired, &MIRBuilder.getMF()))
    return MI;
  if (auto It = ForwardPointerTypes.find(Ty); It != ForwardPointerTypes.end())
    return It->second;
  return restOfCreateSPIRVType(Ty, MIRBuilder, AccQual, ExplicitLayoutRequired,
                               EmitIR);
}

Register SPIRVGlobalRegistry::getSPIRVTypeID(SPIRVTypeInst SpirvType) const {
  assert(SpirvType && "Attempting to get type id for nullptr type.");
  if (SpirvType->getOpcode() == SPIRV::OpTypeForwardPointer ||
      SpirvType->getOpcode() == SPIRV::OpTypeStructContinuedINTEL)
    return SpirvType->uses().begin()->getReg();
  return SpirvType->defs().begin()->getReg();
}

// We need to use a new LLVM integer type if there is a mismatch between
// number of bits in LLVM and SPIRV integer types to let DuplicateTracker
// ensure uniqueness of a SPIRV type by the corresponding LLVM type. Without
// such an adjustment SPIRVGlobalRegistry::getOpTypeInt() could create the
// same "OpTypeInt 8" type for a series of LLVM integer types with number of
// bits less than 8. This would lead to duplicate type definitions
// eventually due to the method that DuplicateTracker utilizes to reason
// about uniqueness of type records.
const Type *SPIRVGlobalRegistry::adjustIntTypeByWidth(const Type *Ty) const {
  if (auto IType = dyn_cast<IntegerType>(Ty)) {
    unsigned SrcBitWidth = IType->getBitWidth();
    if (SrcBitWidth > 1) {
      unsigned BitWidth = adjustOpTypeIntWidth(SrcBitWidth);
      // Maybe change source LLVM type to keep DuplicateTracker consistent.
      if (SrcBitWidth != BitWidth)
        Ty = IntegerType::get(Ty->getContext(), BitWidth);
    }
  }
  return Ty;
}

SPIRVTypeInst SPIRVGlobalRegistry::createSPIRVType(
    const Type *Ty, MachineIRBuilder &MIRBuilder,
    SPIRV::AccessQualifier::AccessQualifier AccQual,
    bool ExplicitLayoutRequired, bool EmitIR) {
  if (isSpecialOpaqueType(Ty))
    return getOrCreateSpecialType(Ty, MIRBuilder, AccQual);

  if (const MachineInstr *MI =
          findMI(Ty, ExplicitLayoutRequired, &MIRBuilder.getMF()))
    return MI;

  if (auto IType = dyn_cast<IntegerType>(Ty)) {
    const unsigned Width = IType->getBitWidth();
    return Width == 1 ? getOpTypeBool(MIRBuilder)
                      : getOpTypeInt(Width, MIRBuilder, false);
  }
  if (Ty->isFloatingPointTy()) {
    if (Ty->isFP128Ty() || Ty->isPPC_FP128Ty())
      llvm::reportFatalUsageError("fp128 is not supported in SPIR-V");
    if (Ty->isBFloatTy()) {
      return getOpTypeFloat(Ty->getPrimitiveSizeInBits(), MIRBuilder,
                            SPIRV::FPEncoding::BFloat16KHR);
    } else {
      return getOpTypeFloat(Ty->getPrimitiveSizeInBits(), MIRBuilder);
    }
  }
  if (Ty->isVoidTy())
    return getOpTypeVoid(MIRBuilder);
  if (Ty->isVectorTy()) {
    SPIRVTypeInst El =
        findSPIRVType(cast<FixedVectorType>(Ty)->getElementType(), MIRBuilder,
                      AccQual, ExplicitLayoutRequired, EmitIR);
    unsigned NumElts = cast<FixedVectorType>(Ty)->getNumElements();
    const auto &STI = MIRBuilder.getMF().getSubtarget<SPIRVSubtarget>();
    if (isLongVectorEXT(Ty, STI.isKernel()) &&
        STI.canUseExtension(SPIRV::Extension::SPV_EXT_long_vector))
      return getOpTypeVectorIdEXT(NumElts, El, MIRBuilder);
    return getOpTypeVector(NumElts, El, MIRBuilder);
  }
  if (Ty->isArrayTy()) {
    SPIRVTypeInst El = findSPIRVType(Ty->getArrayElementType(), MIRBuilder,
                                     AccQual, ExplicitLayoutRequired, EmitIR);
    return getOpTypeArray(Ty->getArrayNumElements(), El, MIRBuilder,
                          ExplicitLayoutRequired, EmitIR);
  }
  if (auto SType = dyn_cast<StructType>(Ty)) {
    if (SType->isOpaque())
      return getOpTypeOpaque(SType, MIRBuilder);

    StructOffsetDecorator Decorator = nullptr;
    if (ExplicitLayoutRequired) {
      Decorator = [&MIRBuilder, SType, this](Register Reg) {
        addStructOffsetDecorations(Reg, const_cast<StructType *>(SType),
                                   MIRBuilder);
      };
    }
    return getOpTypeStruct(SType, MIRBuilder, AccQual, std::move(Decorator),
                           EmitIR);
  }
  if (auto FType = dyn_cast<FunctionType>(Ty)) {
    SPIRVTypeInst RetTy =
        findSPIRVType(FType->getReturnType(), MIRBuilder, AccQual,
                      ExplicitLayoutRequired, EmitIR);
    SmallVector<SPIRVTypeInst, 4> ParamTypes;
    for (const auto &ParamTy : FType->params())
      ParamTypes.push_back(findSPIRVType(ParamTy, MIRBuilder, AccQual,
                                         ExplicitLayoutRequired, EmitIR));
    return getOpTypeFunction(FType, RetTy, ParamTypes, MIRBuilder);
  }

  unsigned AddrSpace = typeToAddressSpace(Ty);

  // Get access to information about available extensions
  const SPIRVSubtarget *ST =
      static_cast<const SPIRVSubtarget *>(&MIRBuilder.getMF().getSubtarget());
  auto SC = addressSpaceToStorageClass(AddrSpace, *ST);

  SPIRVTypeInst SpvElementType = nullptr;
  Type *ElemTy = ::getPointeeType(Ty);
  if (ElemTy && isa<FunctionType>(ElemTy) &&
      !ST->canUseExtension(SPIRV::Extension::SPV_INTEL_function_pointers))
    ElemTy = nullptr;
  if (ElemTy)
    SpvElementType = getOrCreateSPIRVType(ElemTy, MIRBuilder, AccQual, EmitIR);
  else
    SpvElementType = getOrCreateSPIRVIntegerType(8, MIRBuilder);

  if (!ElemTy) {
    ElemTy = Type::getInt8Ty(MIRBuilder.getContext());
  }

  // If we have forward pointer associated with this type, use its register
  // operand to create OpTypePointer.
  if (auto It = ForwardPointerTypes.find(Ty); It != ForwardPointerTypes.end()) {
    Register Reg = getSPIRVTypeID(It->second);
    // TODO: what does getOpTypePointer do?
    return getOpTypePointer(SC, SpvElementType, MIRBuilder, Reg);
  }

  return getOrCreateSPIRVPointerType(ElemTy, MIRBuilder, SC);
}

SPIRVTypeInst SPIRVGlobalRegistry::restOfCreateSPIRVType(
    const Type *Ty, MachineIRBuilder &MIRBuilder,
    SPIRV::AccessQualifier::AccessQualifier AccessQual,
    bool ExplicitLayoutRequired, bool EmitIR) {
  // TODO: Could this create a problem if one requires an explicit layout, and
  // the next time it does not?
  if (TypesInProcessing.count(Ty) && !isPointerTyOrWrapper(Ty))
    return nullptr;
  TypesInProcessing.insert(Ty);
  SPIRVTypeInst SpirvType = createSPIRVType(Ty, MIRBuilder, AccessQual,
                                            ExplicitLayoutRequired, EmitIR);
  TypesInProcessing.erase(Ty);
  VRegToTypeMap[&MIRBuilder.getMF()][getSPIRVTypeID(SpirvType)] = SpirvType;

  // TODO: We could end up with two SPIR-V types pointing to the same llvm type.
  // Is that a problem?
  // spirv.Padding lowers to a plain integer type shared with real members;
  // keep that integer's IR type instead of remapping it to the target type.
  auto *PadTy = dyn_cast<TargetExtType>(Ty);
  if (!(PadTy && PadTy->getName() == "spirv.Padding"))
    SPIRVToLLVMType[SpirvType] = unifyPtrType(Ty);

  if (SpirvType->getOpcode() != SPIRV::OpTypeForwardPointer &&
      SpirvType->getOpcode() != SPIRV::OpTypeUntypedPointerKHR &&
      !isSpecialOpaqueType(Ty))
    addTypeKey(Ty, ExplicitLayoutRequired, SpirvType, MIRBuilder.getMF());
  return SpirvType;
}

void SPIRVGlobalRegistry::addTypeKey(const Type *Ty,
                                     bool ExplicitLayoutRequired,
                                     SPIRVTypeInst SpirvType,
                                     const MachineFunction &MF) {
  if (findMI(Ty, false, &MF))
    return;
  if (auto *ExtTy = dyn_cast<TargetExtType>(Ty);
      ExtTy && isTypedPointerWrapper(ExtTy))
    add(ExtTy->getTypeParameter(0), ExtTy->getIntParameter(0), SpirvType);
  else if (!isPointerTy(Ty))
    add(Ty, ExplicitLayoutRequired, SpirvType);
  else if (isTypedPointerTy(Ty))
    add(cast<TypedPointerType>(Ty)->getElementType(),
        getPointerAddressSpace(Ty), SpirvType);
  else
    add(Type::getInt8Ty(Ty->getContext()), getPointerAddressSpace(Ty),
        SpirvType);
}

SPIRVTypeInst
SPIRVGlobalRegistry::getSPIRVTypeForVReg(Register VReg,
                                         const MachineFunction *MF) const {
  auto t = VRegToTypeMap.find(MF ? MF : CurMF);
  if (t != VRegToTypeMap.end()) {
    auto tt = t->second.find(VReg);
    if (tt != t->second.end())
      return tt->second;
  }
  return nullptr;
}

SPIRVTypeInst SPIRVGlobalRegistry::getResultType(Register VReg,
                                                 MachineFunction *MF) {
  if (!MF)
    MF = CurMF;
  MachineInstr *Instr = getVRegDef(MF->getRegInfo(), VReg);
  return getSPIRVTypeForVReg(Instr->getOperand(1).getReg(), MF);
}

SPIRVTypeInst SPIRVGlobalRegistry::getOrCreateSPIRVType(
    const Type *Ty, MachineIRBuilder &MIRBuilder,
    SPIRV::AccessQualifier::AccessQualifier AccessQual,
    bool ExplicitLayoutRequired, bool EmitIR) {
  // SPIR-V doesn't support single-element vectors. Treat <1 x T> as T if the
  // SPV_EXT_long_vector extension is not available.
  const auto &STI = MIRBuilder.getMF().getSubtarget<SPIRVSubtarget>();
  if (auto *FVT = dyn_cast<FixedVectorType>(Ty);
      FVT && FVT->getNumElements() == 1 &&
      !STI.canUseExtension(SPIRV::Extension::SPV_EXT_long_vector))
    return getOrCreateSPIRVType(FVT->getElementType(), MIRBuilder, AccessQual,
                                ExplicitLayoutRequired, EmitIR);
  const MachineFunction *MF = &MIRBuilder.getMF();
  Register Reg;
  if (auto *ExtTy = dyn_cast<TargetExtType>(Ty);
      ExtTy && isTypedPointerWrapper(ExtTy))
    Reg = find(ExtTy->getTypeParameter(0), ExtTy->getIntParameter(0), MF);
  else if (!isPointerTy(Ty))
    Reg = find(Ty = adjustIntTypeByWidth(Ty), ExplicitLayoutRequired, MF);
  else if (isTypedPointerTy(Ty))
    Reg = find(cast<TypedPointerType>(Ty)->getElementType(),
               getPointerAddressSpace(Ty), MF);
  else
    Reg = find(Type::getInt8Ty(MIRBuilder.getMF().getFunction().getContext()),
               getPointerAddressSpace(Ty), MF);
  if (Reg.isValid() && !isSpecialOpaqueType(Ty))
    return getSPIRVTypeForVReg(Reg);

  TypesInProcessing.clear();
  SPIRVTypeInst STy = restOfCreateSPIRVType(Ty, MIRBuilder, AccessQual,
                                            ExplicitLayoutRequired, EmitIR);
  // Create normal pointer types for the corresponding OpTypeForwardPointers.
  for (auto &CU : ForwardPointerTypes) {
    // Pointer type themselves do not require an explicit layout. The types
    // they pointer to might, but that is taken care of when creating the type.
    bool PtrNeedsLayout = false;
    const Type *Ty2 = CU.first;
    SPIRVTypeInst STy2 = CU.second;
    if ((Reg = find(Ty2, PtrNeedsLayout, MF)).isValid())
      STy2 = getSPIRVTypeForVReg(Reg);
    else
      STy2 = restOfCreateSPIRVType(Ty2, MIRBuilder, AccessQual, PtrNeedsLayout,
                                   EmitIR);
    if (Ty == Ty2)
      STy = STy2;
  }
  ForwardPointerTypes.clear();
  return STy;
}

bool SPIRVGlobalRegistry::isScalarOfType(Register VReg,
                                         unsigned TypeOpcode) const {
  SPIRVTypeInst Type = getSPIRVTypeForVReg(VReg);
  assert(Type && "isScalarOfType VReg has no type assigned");
  return Type->getOpcode() == TypeOpcode;
}

bool SPIRVGlobalRegistry::isScalarOrVectorOfType(Register VReg,
                                                 unsigned TypeOpcode) const {
  SPIRVTypeInst Type = getSPIRVTypeForVReg(VReg);
  assert(Type && "isScalarOrVectorOfType VReg has no type assigned");
  if (Type->getOpcode() == TypeOpcode)
    return true;
  if (!isVectorType(Type))
    return false;
  Register ScalarTypeVReg = Type->getOperand(1).getReg();
  SPIRVTypeInst ScalarType = getSPIRVTypeForVReg(ScalarTypeVReg);
  return ScalarType->getOpcode() == TypeOpcode;
}

bool SPIRVGlobalRegistry::isResourceType(SPIRVTypeInst Type) const {
  switch (Type->getOpcode()) {
  case SPIRV::OpTypeImage:
  case SPIRV::OpTypeSampler:
  case SPIRV::OpTypeSampledImage:
    return true;
  case SPIRV::OpTypeStruct:
    return BlockDecoratedTypes.contains(Type);
  default:
    return false;
  }
  return false;
}
unsigned
SPIRVGlobalRegistry::getScalarOrVectorComponentCount(Register VReg) const {
  return getScalarOrVectorComponentCount(getSPIRVTypeForVReg(VReg));
}

unsigned
SPIRVGlobalRegistry::getScalarOrVectorComponentCount(SPIRVTypeInst Type) const {
  if (!Type)
    return 0;
  if (isVectorType(Type))
    return (Type->getOpcode() == SPIRV::OpTypeVector)
               ? static_cast<unsigned>(Type->getOperand(2).getImm())
               : foldImm(Type->getOperand(2), &CurMF->getRegInfo());
  return 1;
}

SPIRVTypeInst
SPIRVGlobalRegistry::getScalarOrVectorComponentType(SPIRVTypeInst Type) const {
  if (!Type)
    return nullptr;
  Register ScalarReg = (isVectorType(Type)) ? Type->getOperand(1).getReg()
                                            : Type->getOperand(0).getReg();
  SPIRVTypeInst ScalarType = getSPIRVTypeForVReg(ScalarReg);
  assert(isScalarOrVectorOfType(Type->getOperand(0).getReg(),
                                ScalarType->getOpcode()));
  return ScalarType;
}

unsigned
SPIRVGlobalRegistry::getScalarOrVectorBitWidth(SPIRVTypeInst Type) const {
  assert(Type && "Invalid Type pointer");
  SPIRVTypeInst ScalarType = getScalarOrVectorComponentType(Type);
  if (ScalarType->getOpcode() == SPIRV::OpTypeInt ||
      ScalarType->getOpcode() == SPIRV::OpTypeFloat)
    return ScalarType->getOperand(1).getImm();
  if (ScalarType->getOpcode() == SPIRV::OpTypeBool)
    return 1;
  if (ScalarType->getOpcode() == SPIRV::OpTypePointer)
    return getPointerSize(); // TODO: does not work for different per AS sizes.
  llvm_unreachable(
      "Attempting to get bit width of non-integer/float/pointer type.");
}

unsigned SPIRVGlobalRegistry::getNumScalarOrVectorTotalBitWidth(
    SPIRVTypeInst Type) const {
  assert(Type && "Invalid Type pointer");
  unsigned NumElements = getScalarOrVectorComponentCount(Type);
  SPIRVTypeInst ScalarType = getScalarOrVectorComponentType(Type);
  return ScalarType->getOpcode() == SPIRV::OpTypeInt ||
                 ScalarType->getOpcode() == SPIRV::OpTypeFloat
             ? NumElements * ScalarType->getOperand(1).getImm()
             : 0;
}

bool SPIRVGlobalRegistry::shouldKeepTypedPtrType(SPIRVTypeInst ElemType) const {
  // A function pointer has to keep its function type, which an untyped pointer
  // cannot express.
  if (ElemType && ElemType->getOpcode() == SPIRV::OpTypeFunction)
    return true;
  auto It = SPIRVToLLVMType.find(ElemType);
  return It != SPIRVToLLVMType.end() && It->second &&
         isSpecialOpaqueType(It->second);
}

bool SPIRVGlobalRegistry::shouldUseUntypedPointer(
    SPIRVTypeInst ElemType, const SPIRVSubtarget &ST) const {
  // Shaders keep typed pointers, as this implementation targets compute.
  return ST.canUseExtension(SPIRV::Extension::SPV_KHR_untyped_pointers) &&
         !ST.isShader() && !shouldKeepTypedPtrType(ElemType);
}

SPIRVTypeInst
SPIRVGlobalRegistry::retrieveScalarOrVectorIntType(SPIRVTypeInst Type) const {
  SPIRVTypeInst ScalarType = getScalarOrVectorComponentType(Type);
  return ScalarType && ScalarType->getOpcode() == SPIRV::OpTypeInt ? ScalarType
                                                                   : nullptr;
}

bool SPIRVGlobalRegistry::isScalarOrVectorSigned(SPIRVTypeInst Type) const {
  SPIRVTypeInst IntType = retrieveScalarOrVectorIntType(Type);
  return IntType && IntType->getOperand(2).getImm() != 0;
}

SPIRVTypeInst SPIRVGlobalRegistry::getPointeeType(SPIRVTypeInst PtrType) {
  return PtrType && PtrType->getOpcode() == SPIRV::OpTypePointer
             ? getSPIRVTypeForVReg(PtrType->getOperand(2).getReg())
             : nullptr;
}

bool SPIRVGlobalRegistry::isBitcastCompatible(SPIRVTypeInst Type1,
                                              SPIRVTypeInst Type2) const {
  if (!Type1 || !Type2)
    return false;
  // Ignore difference between <1.5 and >=1.5 protocol versions:
  // it's valid if either Result Type or Operand is a pointer, and the other
  // is a pointer, an integer scalar, or an integer vector.
  if (Type1.isPointer() &&
      (Type2.isPointer() || retrieveScalarOrVectorIntType(Type2)))
    return true;
  if (Type2.isPointer() &&
      (Type1.isPointer() || retrieveScalarOrVectorIntType(Type1)))
    return true;
  unsigned Bits1 = getNumScalarOrVectorTotalBitWidth(Type1),
           Bits2 = getNumScalarOrVectorTotalBitWidth(Type2);
  return Bits1 > 0 && Bits1 == Bits2;
}

bool SPIRVGlobalRegistry::typesLogicallyMatch(SPIRVTypeInst Ty1,
                                              SPIRVTypeInst Ty2) const {
  if (Ty1->getOpcode() != Ty2->getOpcode())
    return false;

  if (Ty1->getNumOperands() != Ty2->getNumOperands())
    return false;

  if (Ty1->getOpcode() == SPIRV::OpTypeArray) {
    // Array must have the same size.
    if (Ty1->getOperand(2).getReg() != Ty2->getOperand(2).getReg())
      return false;

    SPIRVTypeInst ElemType1 = getSPIRVTypeForVReg(Ty1->getOperand(1).getReg());
    SPIRVTypeInst ElemType2 = getSPIRVTypeForVReg(Ty2->getOperand(1).getReg());
    return ElemType1 == ElemType2 || typesLogicallyMatch(ElemType1, ElemType2);
  }

  if (Ty1->getOpcode() == SPIRV::OpTypeStruct) {
    for (unsigned I = 1; I < Ty1->getNumOperands(); I++) {
      SPIRVTypeInst ElemType1 =
          getSPIRVTypeForVReg(Ty1->getOperand(I).getReg());
      SPIRVTypeInst ElemType2 =
          getSPIRVTypeForVReg(Ty2->getOperand(I).getReg());
      if (ElemType1 != ElemType2 && !typesLogicallyMatch(ElemType1, ElemType2))
        return false;
    }
    return true;
  }
  return false;
}

// Returns the literal operands of the decorations on Ty, sorted so that the
// order the decorations were added in does not matter.
static SmallVector<SmallVector<int64_t>> getDecorations(SPIRVTypeInst Ty) {
  SmallVector<SmallVector<int64_t>> Decorations;
  const MachineRegisterInfo &MRI = Ty->getMF()->getRegInfo();
  for (const MachineInstr &Use :
       MRI.use_nodbg_instructions(Ty->getOperand(0).getReg())) {
    if (Use.getOpcode() != SPIRV::OpDecorate &&
        Use.getOpcode() != SPIRV::OpMemberDecorate)
      continue;
    SmallVector<int64_t> &Decoration = Decorations.emplace_back();
    for (const MachineOperand &MO : Use.operands())
      if (MO.isImm())
        Decoration.push_back(MO.getImm());
  }
  llvm::sort(Decorations);
  return Decorations;
}

// SPIRVModuleAnalysis merges types that have the same operands and
// decorations, so this mirrors its comparison for types that logically match.
bool SPIRVGlobalRegistry::haveSameDecorations(SPIRVTypeInst Ty1,
                                              SPIRVTypeInst Ty2) const {
  if (Ty1 == Ty2)
    return true;
  if (getDecorations(Ty1) != getDecorations(Ty2))
    return false;
  // An array's length is operand 2, so only operand 1 is a member type.
  unsigned NumMembers =
      Ty1->getOpcode() == SPIRV::OpTypeArray ? 2 : Ty1->getNumOperands();
  for (unsigned I = 1; I < NumMembers; ++I)
    if (!haveSameDecorations(getSPIRVTypeForVReg(Ty1->getOperand(I).getReg()),
                             getSPIRVTypeForVReg(Ty2->getOperand(I).getReg())))
      return false;
  return true;
}

SPIRV::StorageClass::StorageClass
SPIRVGlobalRegistry::getPointerStorageClass(Register VReg) const {
  SPIRVTypeInst Type = getSPIRVTypeForVReg(VReg);
  assert(Type && Type.isPointer() && Type->getOperand(1).isImm() &&
         "Pointer type is expected");
  return getPointerStorageClass(Type);
}

SPIRV::StorageClass::StorageClass
SPIRVGlobalRegistry::getPointerStorageClass(SPIRVTypeInst Type) const {
  return static_cast<SPIRV::StorageClass::StorageClass>(
      Type->getOperand(1).getImm());
}

SPIRVTypeInst SPIRVGlobalRegistry::getOrCreateVulkanBufferType(
    MachineIRBuilder &MIRBuilder, Type *ElemType,
    SPIRV::StorageClass::StorageClass SC, bool IsWritable, bool EmitIr) {
  auto Key = SPIRV::irhandle_vkbuffer(ElemType, SC, IsWritable);
  if (const MachineInstr *MI = findMI(Key, &MIRBuilder.getMF()))
    return MI;

  bool ExplicitLayoutRequired = storageClassRequiresExplicitLayout(SC);
  // We need to get the SPIR-V type for the element here, so we can add the
  // decoration to it.
  auto *T = StructType::create(ElemType);
  SPIRVTypeInst BlockType =
      getOrCreateSPIRVType(T, MIRBuilder, SPIRV::AccessQualifier::None,
                           ExplicitLayoutRequired, EmitIr);

  buildOpDecorate(BlockType->defs().begin()->getReg(), MIRBuilder,
                  SPIRV::Decoration::Block, {});
  BlockDecoratedTypes.insert(BlockType);

  if (!IsWritable) {
    buildOpMemberDecorate(BlockType->defs().begin()->getReg(), MIRBuilder,
                          SPIRV::Decoration::NonWritable, 0, {});
  }

  SPIRVTypeInst R =
      getOrCreateSPIRVPointerTypeInternal(BlockType, MIRBuilder, SC);
  add(Key, R);
  return R;
}

SPIRVTypeInst
SPIRVGlobalRegistry::getOrCreatePaddingType(MachineIRBuilder &MIRBuilder,
                                            uint64_t PaddingSizeInBytes,
                                            uint64_t OffsetInBytes) {
  // Member offsets are explicit, so the padding member only needs to be a
  // valid integer that fits the gap. Use the widest of i32/i16/i8 whose size
  // divides both the padding size and its offset (so the member is aligned):
  // i8 members require the Int8 capability and, in Vulkan,
  // uniformAndStorageBuffer8BitAccess.
  assert(PaddingSizeInBytes != 0 && "spirv.Padding must not be empty");
  uint64_t WidthInBytes =
      std::min<uint64_t>(4, MinAlign(OffsetInBytes, PaddingSizeInBytes));
  unsigned Width = WidthInBytes * 8;
  auto Key = SPIRV::irhandle_padding(Width);
  if (const MachineInstr *MI = findMI(Key, &MIRBuilder.getMF()))
    return MI;
  auto *T = Type::getIntNTy(MIRBuilder.getContext(), Width);
  SPIRVTypeInst R = getOrCreateSPIRVIntegerType(Width, MIRBuilder);
  finishCreatingSPIRVType(T, R);
  add(Key, R);
  return R;
}

SPIRVTypeInst SPIRVGlobalRegistry::getOrCreateVulkanPushConstantType(
    MachineIRBuilder &MIRBuilder, Type *T) {
  const auto SC = SPIRV::StorageClass::PushConstant;

  auto Key = SPIRV::irhandle_vkbuffer(T, SC, /* IsWritable= */ false);
  if (const MachineInstr *MI = findMI(Key, &MIRBuilder.getMF()))
    return MI;

  // We need to get the SPIR-V type for the element here, so we can add the
  // decoration to it.
  SPIRVTypeInst BlockType = getOrCreateSPIRVType(
      T, MIRBuilder, SPIRV::AccessQualifier::None,
      /* ExplicitLayoutRequired= */ true, /* EmitIr= */ false);

  buildOpDecorate(BlockType->defs().begin()->getReg(), MIRBuilder,
                  SPIRV::Decoration::Block, {});
  BlockDecoratedTypes.insert(BlockType);
  SPIRVTypeInst R = BlockType;
  add(Key, R);
  return R;
}

SPIRVTypeInst SPIRVGlobalRegistry::getOrCreateLayoutType(
    MachineIRBuilder &MIRBuilder, const TargetExtType *T, bool EmitIr) {
  auto Key = SPIRV::handle(T);
  if (const MachineInstr *MI = findMI(Key, &MIRBuilder.getMF()))
    return MI;

  StructType *ST = cast<StructType>(T->getTypeParameter(0));
  ArrayRef<uint32_t> Offsets = T->int_params().slice(1);
  assert(ST->getNumElements() == Offsets.size());

  StructOffsetDecorator Decorator = [&MIRBuilder, &Offsets](Register Reg) {
    for (uint32_t I = 0; I < Offsets.size(); ++I) {
      buildOpMemberDecorate(Reg, MIRBuilder, SPIRV::Decoration::Offset, I,
                            {Offsets[I]});
    }
  };

  // We need a new OpTypeStruct instruction because decorations will be
  // different from a struct with an explicit layout created from a different
  // entry point.
  SPIRVTypeInst SPIRVStructType =
      getOpTypeStruct(ST, MIRBuilder, SPIRV::AccessQualifier::None,
                      std::move(Decorator), EmitIr);
  add(Key, SPIRVStructType);
  return SPIRVStructType;
}

SPIRVTypeInst SPIRVGlobalRegistry::getImageType(
    const TargetExtType *ExtensionType,
    const SPIRV::AccessQualifier::AccessQualifier Qualifier,
    MachineIRBuilder &MIRBuilder) {
  assert(ExtensionType->getNumTypeParameters() == 1 &&
         "SPIR-V image builtin type must have sampled type parameter!");
  const SPIRVTypeInst SampledType =
      getOrCreateSPIRVType(ExtensionType->getTypeParameter(0), MIRBuilder,
                           SPIRV::AccessQualifier::ReadWrite, true);
  assert((ExtensionType->getNumIntParameters() == 7 ||
          ExtensionType->getNumIntParameters() == 6) &&
         "Invalid number of parameters for SPIR-V image builtin!");

  SPIRV::AccessQualifier::AccessQualifier accessQualifier =
      SPIRV::AccessQualifier::None;
  if (ExtensionType->getNumIntParameters() == 7) {
    accessQualifier = Qualifier == SPIRV::AccessQualifier::WriteOnly
                          ? SPIRV::AccessQualifier::WriteOnly
                          : SPIRV::AccessQualifier::AccessQualifier(
                                ExtensionType->getIntParameter(6));
  }

  // Create or get an existing type from GlobalRegistry.
  SPIRVTypeInst R = getOrCreateOpTypeImage(
      MIRBuilder, SampledType,
      SPIRV::Dim::Dim(ExtensionType->getIntParameter(0)),
      ExtensionType->getIntParameter(1), ExtensionType->getIntParameter(2),
      ExtensionType->getIntParameter(3), ExtensionType->getIntParameter(4),
      SPIRV::ImageFormat::ImageFormat(ExtensionType->getIntParameter(5)),
      accessQualifier);
  SPIRVToLLVMType[R] = ExtensionType;
  return R;
}

SPIRVTypeInst SPIRVGlobalRegistry::getOrCreateOpTypeImage(
    MachineIRBuilder &MIRBuilder, SPIRVTypeInst SampledType,
    SPIRV::Dim::Dim Dim, uint32_t Depth, uint32_t Arrayed,
    uint32_t Multisampled, uint32_t Sampled,
    SPIRV::ImageFormat::ImageFormat ImageFormat,
    SPIRV::AccessQualifier::AccessQualifier AccessQual) {
  auto Key = SPIRV::irhandle_image(SPIRVToLLVMType.lookup(SampledType), Dim,
                                   Depth, Arrayed, Multisampled, Sampled,
                                   ImageFormat, AccessQual);
  if (const MachineInstr *MI = findMI(Key, &MIRBuilder.getMF()))
    return MI;

  // Vulkan restricts the Sampled Type of every image
  // (VUID-StandaloneSpirv-OpTypeImage-04656).
  const auto &ST = MIRBuilder.getMF().getSubtarget<SPIRVSubtarget>();
  if (ST.getTargetTriple().isVulkanOS()) {
    unsigned Opcode = SampledType->getOpcode();
    uint64_t Width = Opcode == SPIRV::OpTypeInt || Opcode == SPIRV::OpTypeFloat
                         ? SampledType->getOperand(1).getImm()
                         : 0;
    if (Width != 32 && !(Width == 64 && Opcode == SPIRV::OpTypeInt))
      reportFatalUsageError(
          "OpTypeImage Sampled Type must be a scalar 32-bit float, 32-bit "
          "integer or 64-bit integer for Vulkan "
          "(VUID-StandaloneSpirv-OpTypeImage-04656)");
  }

  const MachineInstr *NewMI = createConstOrTypeAtFunctionEntry(
      MIRBuilder, [&](MachineIRBuilder &MIRBuilder) {
        auto MIB =
            MIRBuilder.buildInstr(SPIRV::OpTypeImage)
                .addDef(createTypeVReg(MIRBuilder))
                .addUse(getSPIRVTypeID(SampledType))
                .addImm(Dim)
                .addImm(Depth)   // Depth (whether or not it is a Depth image).
                .addImm(Arrayed) // Arrayed.
                .addImm(Multisampled) // Multisampled (0 = only single-sample).
                .addImm(Sampled)      // Sampled (0 = usage known at runtime).
                .addImm(ImageFormat);
        if (AccessQual != SPIRV::AccessQualifier::None)
          MIB.addImm(AccessQual);
        return MIB;
      });
  add(Key, NewMI);
  return NewMI;
}

SPIRVTypeInst
SPIRVGlobalRegistry::getOrCreateOpTypeSampler(MachineIRBuilder &MIRBuilder) {
  auto Key = SPIRV::irhandle_sampler();
  const MachineFunction *MF = &MIRBuilder.getMF();
  if (const MachineInstr *MI = findMI(Key, MF))
    return MI;
  const MachineInstr *NewMI = createConstOrTypeAtFunctionEntry(
      MIRBuilder, [&](MachineIRBuilder &MIRBuilder) {
        return MIRBuilder.buildInstr(SPIRV::OpTypeSampler)
            .addDef(createTypeVReg(MIRBuilder));
      });
  add(Key, NewMI);
  return NewMI;
}

SPIRVTypeInst SPIRVGlobalRegistry::getOrCreateOpTypePipe(
    MachineIRBuilder &MIRBuilder,
    SPIRV::AccessQualifier::AccessQualifier AccessQual) {
  auto Key = SPIRV::irhandle_pipe(AccessQual);
  if (const MachineInstr *MI = findMI(Key, &MIRBuilder.getMF()))
    return MI;
  const MachineInstr *NewMI = createConstOrTypeAtFunctionEntry(
      MIRBuilder, [&](MachineIRBuilder &MIRBuilder) {
        return MIRBuilder.buildInstr(SPIRV::OpTypePipe)
            .addDef(createTypeVReg(MIRBuilder))
            .addImm(AccessQual);
      });
  add(Key, NewMI);
  return NewMI;
}

SPIRVTypeInst SPIRVGlobalRegistry::getOrCreateOpTypeDeviceEvent(
    MachineIRBuilder &MIRBuilder) {
  auto Key = SPIRV::irhandle_event();
  if (const MachineInstr *MI = findMI(Key, &MIRBuilder.getMF()))
    return MI;
  const MachineInstr *NewMI = createConstOrTypeAtFunctionEntry(
      MIRBuilder, [&](MachineIRBuilder &MIRBuilder) {
        return MIRBuilder.buildInstr(SPIRV::OpTypeDeviceEvent)
            .addDef(createTypeVReg(MIRBuilder));
      });
  add(Key, NewMI);
  return NewMI;
}

SPIRVTypeInst SPIRVGlobalRegistry::getOrCreateOpTypeSampledImage(
    SPIRVTypeInst ImageType, MachineIRBuilder &MIRBuilder) {
  auto Key = SPIRV::irhandle_sampled_image(
      SPIRVToLLVMType.lookup(MIRBuilder.getMF().getRegInfo().getVRegDef(
          ImageType->getOperand(1).getReg())),
      ImageType);
  if (const MachineInstr *MI = findMI(Key, &MIRBuilder.getMF()))
    return MI;
  const MachineInstr *NewMI = createConstOrTypeAtFunctionEntry(
      MIRBuilder, [&](MachineIRBuilder &MIRBuilder) {
        return MIRBuilder.buildInstr(SPIRV::OpTypeSampledImage)
            .addDef(createTypeVReg(MIRBuilder))
            .addUse(getSPIRVTypeID(ImageType));
      });
  add(Key, NewMI);
  return NewMI;
}

SPIRVTypeInst SPIRVGlobalRegistry::getOrCreateOpTypeCoopMatr(
    MachineIRBuilder &MIRBuilder, const TargetExtType *ExtensionType,
    SPIRVTypeInst ElemType, uint32_t Scope, uint32_t Rows, uint32_t Columns,
    uint32_t Use, bool EmitIR) {
  if (const MachineInstr *MI =
          findMI(ExtensionType, false, &MIRBuilder.getMF()))
    return MI;
  const MachineInstr *NewMI = createConstOrTypeAtFunctionEntry(
      MIRBuilder, [&](MachineIRBuilder &MIRBuilder) {
        SPIRVTypeInst SpvTypeInt32 =
            getOrCreateSPIRVIntegerType(32, MIRBuilder);
        const Type *ET = getTypeForSPIRVType(ElemType);
        if (ET->isIntegerTy() && ET->getIntegerBitWidth() == 4 &&
            cast<SPIRVSubtarget>(MIRBuilder.getMF().getSubtarget())
                .canUseExtension(SPIRV::Extension::SPV_INTEL_int4)) {
          MIRBuilder.buildInstr(SPIRV::OpCapability)
              .addImm(SPIRV::Capability::Int4CooperativeMatrixINTEL);
        }
        return MIRBuilder.buildInstr(SPIRV::OpTypeCooperativeMatrixKHR)
            .addDef(createTypeVReg(MIRBuilder))
            .addUse(getSPIRVTypeID(ElemType))
            .addUse(buildConstantInt(Scope, MIRBuilder, SpvTypeInt32, EmitIR))
            .addUse(buildConstantInt(Rows, MIRBuilder, SpvTypeInt32, EmitIR))
            .addUse(buildConstantInt(Columns, MIRBuilder, SpvTypeInt32, EmitIR))
            .addUse(buildConstantInt(Use, MIRBuilder, SpvTypeInt32, EmitIR));
      });
  add(ExtensionType, false, NewMI);
  return NewMI;
}

SPIRVTypeInst SPIRVGlobalRegistry::getOrCreateOpTypeByOpcode(
    const Type *Ty, MachineIRBuilder &MIRBuilder, unsigned Opcode) {
  if (const MachineInstr *MI = findMI(Ty, false, &MIRBuilder.getMF()))
    return MI;
  const MachineInstr *NewMI = createConstOrTypeAtFunctionEntry(
      MIRBuilder, [&](MachineIRBuilder &MIRBuilder) {
        return MIRBuilder.buildInstr(Opcode).addDef(createTypeVReg(MIRBuilder));
      });
  add(Ty, false, NewMI);
  return NewMI;
}

SPIRVTypeInst SPIRVGlobalRegistry::getOrCreateUnknownType(
    const Type *Ty, MachineIRBuilder &MIRBuilder, unsigned Opcode,
    const ArrayRef<MachineOperand> Operands) {
  if (const MachineInstr *MI = findMI(Ty, false, &MIRBuilder.getMF()))
    return MI;
  Register ResVReg = createTypeVReg(MIRBuilder);
  const MachineInstr *NewMI = createConstOrTypeAtFunctionEntry(
      MIRBuilder, [&](MachineIRBuilder &MIRBuilder) {
        MachineInstrBuilder MIB = MIRBuilder.buildInstr(SPIRV::UNKNOWN_type)
                                      .addDef(ResVReg)
                                      .addImm(Opcode);
        for (const MachineOperand &Operand : Operands) {
          assert((Operand.isReg() || Operand.isImm()) &&
                 "Expected register or immediate operand");
          MIB.add(Operand);
        }
        return MIB;
      });
  add(Ty, false, NewMI);
  return NewMI;
}

// Returns nullptr if unable to recognize SPIRV type name
SPIRVTypeInst SPIRVGlobalRegistry::getOrCreateSPIRVTypeByName(
    StringRef TypeStr, MachineIRBuilder &MIRBuilder, bool EmitIR,
    SPIRV::StorageClass::StorageClass SC,
    SPIRV::AccessQualifier::AccessQualifier AQ) {
  unsigned VecElts = 0;
  auto &Ctx = MIRBuilder.getMF().getFunction().getContext();

  // Parse strings representing either a SPIR-V or OpenCL builtin type.
  if (hasBuiltinTypePrefix(TypeStr))
    return getOrCreateSPIRVType(SPIRV::parseBuiltinTypeNameToTargetExtType(
                                    TypeStr.str(), MIRBuilder.getContext()),
                                MIRBuilder, AQ, false, true);

  // Parse type name in either "typeN" or "type vector[N]" format, where
  // N is the number of elements of the vector.
  Type *Ty;

  Ty = parseBasicTypeName(TypeStr, Ctx);
  if (!Ty)
    // Unable to recognize SPIRV type name
    return nullptr;

  SPIRVTypeInst SpirvTy = getOrCreateSPIRVType(Ty, MIRBuilder, AQ, false, true);

  // Handle "type*" or  "type* vector[N]".
  if (TypeStr.consume_front("*"))
    SpirvTy = getOrCreateSPIRVPointerType(Ty, MIRBuilder, SC);

  // Handle "typeN*" or  "type vector[N]*".
  bool IsPtrToVec = TypeStr.consume_back("*");

  if (TypeStr.consume_front(" vector[")) {
    TypeStr = TypeStr.substr(0, TypeStr.find(']'));
  }
  TypeStr.getAsInteger(10, VecElts);
  if (VecElts > 0)
    SpirvTy = getOrCreateSPIRVVectorType(SpirvTy, VecElts, MIRBuilder, EmitIR);

  if (IsPtrToVec)
    SpirvTy = getOrCreateSPIRVPointerType(SpirvTy, MIRBuilder, SC);

  return SpirvTy;
}

SPIRVTypeInst
SPIRVGlobalRegistry::getOrCreateSPIRVIntegerType(unsigned BitWidth,
                                                 MachineIRBuilder &MIRBuilder) {
  return getOrCreateSPIRVType(
      IntegerType::get(MIRBuilder.getMF().getFunction().getContext(), BitWidth),
      MIRBuilder, SPIRV::AccessQualifier::ReadWrite, false, true);
}

SPIRVTypeInst
SPIRVGlobalRegistry::finishCreatingSPIRVType(const Type *LLVMTy,
                                             SPIRVTypeInst SpirvType) {
  assert(CurMF == SpirvType->getMF());
  VRegToTypeMap[CurMF][getSPIRVTypeID(SpirvType)] = SpirvType;
  SPIRVToLLVMType[SpirvType] = unifyPtrType(LLVMTy);
  return SpirvType;
}

SPIRVTypeInst
SPIRVGlobalRegistry::getOrCreateSPIRVType(unsigned BitWidth, MachineInstr &I,
                                          const SPIRVInstrInfo &TII,
                                          unsigned SPIRVOPcode, Type *Ty) {
  if (const MachineInstr *MI = findMI(Ty, false, CurMF))
    return MI;
  MachineBasicBlock &DepMBB = I.getMF()->front();
  MachineIRBuilder MIRBuilder(DepMBB, DepMBB.getFirstNonPHI());
  const MachineInstr *NewMI = createConstOrTypeAtFunctionEntry(
      MIRBuilder, [&](MachineIRBuilder &MIRBuilder) {
        auto NewTypeMI = BuildMI(MIRBuilder.getMBB(), *MIRBuilder.getInsertPt(),
                                 MIRBuilder.getDL(), TII.get(SPIRVOPcode))
                             .addDef(createTypeVReg(CurMF->getRegInfo()))
                             .addImm(BitWidth);
        // Don't add Encoding to FP type
        if (!Ty->isFloatTy()) {
          return NewTypeMI.addImm(0);
        } else {
          return NewTypeMI;
        }
      });
  add(Ty, false, NewMI);
  return finishCreatingSPIRVType(Ty, NewMI);
}

SPIRVTypeInst SPIRVGlobalRegistry::getOrCreateSPIRVIntegerType(
    unsigned BitWidth, MachineInstr &I, const SPIRVInstrInfo &TII) {
  // Maybe adjust bit width to keep DuplicateTracker consistent. Without
  // such an adjustment SPIRVGlobalRegistry::getOpTypeInt() could create, for
  // example, the same "OpTypeInt 8" type for a series of LLVM integer types
  // with number of bits less than 8, causing duplicate type definitions.
  if (BitWidth > 1)
    BitWidth = adjustOpTypeIntWidth(BitWidth);
  Type *LLVMTy = IntegerType::get(CurMF->getFunction().getContext(), BitWidth);
  return getOrCreateSPIRVType(BitWidth, I, TII, SPIRV::OpTypeInt, LLVMTy);
}

SPIRVTypeInst SPIRVGlobalRegistry::getOrCreateSPIRVFloatType(
    unsigned BitWidth, MachineInstr &I, const SPIRVInstrInfo &TII) {
  LLVMContext &Ctx = CurMF->getFunction().getContext();
  Type *LLVMTy;
  switch (BitWidth) {
  case 16:
    LLVMTy = Type::getHalfTy(Ctx);
    break;
  case 32:
    LLVMTy = Type::getFloatTy(Ctx);
    break;
  case 64:
    LLVMTy = Type::getDoubleTy(Ctx);
    break;
  default:
    llvm_unreachable("Bit width is of unexpected size.");
  }
  return getOrCreateSPIRVType(BitWidth, I, TII, SPIRV::OpTypeFloat, LLVMTy);
}

SPIRVTypeInst SPIRVGlobalRegistry::getOrCreateSPIRVEncodedFloatType(
    SPIRVTypeInst IntType, SPIRV::FPEncoding::FPEncoding Encoding,
    MachineInstr &I, const SPIRVInstrInfo &TII) {
  SPIRVTypeInst IntScalarType = getScalarOrVectorComponentType(IntType);
  assert(IntScalarType && IntScalarType->getOpcode() == SPIRV::OpTypeInt &&
         "Expected an integer scalar or vector type");
  unsigned BitWidth = IntScalarType->getOperand(1).getImm();
  MachineBasicBlock &DepMBB = I.getMF()->front();
  MachineIRBuilder MIRBuilder(DepMBB, DepMBB.getFirstNonPHI());

  auto ScalarKey = SPIRV::irhandle_encoded_float(BitWidth, Encoding);
  const MachineInstr *ScalarMI = findMI(ScalarKey, CurMF);
  if (!ScalarMI) {
    ScalarMI = getOpTypeFloat(BitWidth, MIRBuilder, Encoding);
    add(ScalarKey, ScalarMI);
    finishCreatingSPIRVType(getTypeForSPIRVType(IntScalarType), ScalarMI);
  }
  if (IntType == IntScalarType)
    return ScalarMI;

  unsigned NumElements = getScalarOrVectorComponentCount(IntType);
  auto VectorKey = SPIRV::irhandle_encoded_float_vector(ScalarMI, NumElements);
  if (const MachineInstr *MI = findMI(VectorKey, CurMF))
    return MI;
  SPIRVTypeInst VectorType =
      getOpTypeVectorImpl(NumElements, ScalarMI, MIRBuilder,
                          IntType->getOpcode() == SPIRV::OpTypeVectorIdEXT);
  add(VectorKey, VectorType);
  return finishCreatingSPIRVType(getTypeForSPIRVType(IntType), VectorType);
}

SPIRVTypeInst
SPIRVGlobalRegistry::getOrCreateSPIRVBoolType(MachineIRBuilder &MIRBuilder,
                                              bool EmitIR) {
  return getOrCreateSPIRVType(
      IntegerType::get(MIRBuilder.getMF().getFunction().getContext(), 1),
      MIRBuilder, SPIRV::AccessQualifier::ReadWrite, false, EmitIR);
}

SPIRVTypeInst
SPIRVGlobalRegistry::getOrCreateSPIRVBoolType(MachineInstr &I,
                                              const SPIRVInstrInfo &TII) {
  Type *Ty = IntegerType::get(CurMF->getFunction().getContext(), 1);
  if (const MachineInstr *MI = findMI(Ty, false, CurMF))
    return MI;
  MachineBasicBlock &DepMBB = I.getMF()->front();
  MachineIRBuilder MIRBuilder(DepMBB, DepMBB.getFirstNonPHI());
  const MachineInstr *NewMI = createConstOrTypeAtFunctionEntry(
      MIRBuilder, [&](MachineIRBuilder &MIRBuilder) {
        return BuildMI(MIRBuilder.getMBB(), *MIRBuilder.getInsertPt(),
                       MIRBuilder.getDL(), TII.get(SPIRV::OpTypeBool))
            .addDef(createTypeVReg(CurMF->getRegInfo()));
      });
  add(Ty, false, NewMI);
  return finishCreatingSPIRVType(Ty, NewMI);
}

SPIRVTypeInst SPIRVGlobalRegistry::getOrCreateSPIRVVectorType(
    SPIRVTypeInst BaseType, unsigned NumElements, MachineIRBuilder &MIRBuilder,
    bool EmitIR) {
  return getOrCreateSPIRVType(
      FixedVectorType::get(const_cast<Type *>(getTypeForSPIRVType(BaseType)),
                           NumElements),
      MIRBuilder, SPIRV::AccessQualifier::ReadWrite, false, EmitIR);
}

SPIRVTypeInst SPIRVGlobalRegistry::getOrCreateSPIRVVectorType(
    SPIRVTypeInst BaseType, unsigned NumElements, MachineInstr &I,
    const SPIRVInstrInfo &TII) {
  const auto &STI = I.getMF()->getSubtarget<SPIRVSubtarget>();
  if (!STI.canUseExtension(SPIRV::Extension::SPV_EXT_long_vector))
    // At this point of time all 1-element vectors are resolved. Add assertion
    // to fire if anything changes.
    assert(NumElements >= 2 &&
           "SPIR-V vectors must have at least 2 components");
  Type *Ty = FixedVectorType::get(
      const_cast<Type *>(getTypeForSPIRVType(BaseType)), NumElements);
  if (const MachineInstr *MI = findMI(Ty, false, CurMF))
    return MI;
  MachineInstr *DepMI =
      const_cast<MachineInstr *>(static_cast<const MachineInstr *>(BaseType));
  MachineIRBuilder MIRBuilder(*DepMI->getParent(), DepMI->getIterator());
  const MachineInstr *NewMI = createConstOrTypeAtFunctionEntry(
      MIRBuilder, [&](MachineIRBuilder &MIRBuilder) {
        // TODO: consider adding non-const accessors to SPIRVTypeInst, which
        //       would remove the need for the gash casting here.
        return const_cast<MachineInstr *>(
            static_cast<const MachineInstr *>(getOpTypeVectorImpl(
                NumElements, BaseType, MIRBuilder, isLongVectorEXT(Ty))));
      });
  add(Ty, false, NewMI);
  return finishCreatingSPIRVType(Ty, NewMI);
}

SPIRVTypeInst SPIRVGlobalRegistry::getOrCreateSPIRVPointerType(
    const Type *BaseType, MachineInstr &I, SPIRV::StorageClass::StorageClass SC,
    bool ForceTyped) {
  MachineIRBuilder MIRBuilder(I);
  return getOrCreateSPIRVPointerType(BaseType, MIRBuilder, SC, ForceTyped);
}

SPIRVTypeInst SPIRVGlobalRegistry::getOrCreateSPIRVPointerType(
    const Type *BaseType, MachineIRBuilder &MIRBuilder,
    SPIRV::StorageClass::StorageClass SC, bool ForceTyped, bool EmitIR) {
  const SPIRVSubtarget &ST =
      cast<SPIRVSubtarget>(MIRBuilder.getMF().getSubtarget());
  if (BaseType->isFunctionTy() &&
      !ST.canUseExtension(SPIRV::Extension::SPV_INTEL_function_pointers)) {
    const Function &F = MIRBuilder.getMF().getFunction();
    F.getContext().diagnose(
        DiagnosticInfoUnsupported(F,
                                  "Function used as a data pointer requires "
                                  "SPV_INTEL_function_pointers extension",
                                  DebugLoc(), DS_Error));
  }
  if (Type *ArrTy = getLegalizedVectorPointeeType(
          BaseType, MIRBuilder.getMF().getDataLayout(), ST))
    BaseType = ArrTy;
  SPIRVTypeInst SpirvBaseType = getOrCreateSPIRVType(
      BaseType, MIRBuilder, SPIRV::AccessQualifier::ReadWrite,
      storageClassRequiresExplicitLayout(SC), EmitIR);
  assert(SpirvBaseType);
  return getOrCreateSPIRVPointerTypeInternal(SpirvBaseType, MIRBuilder, SC,
                                             ForceTyped);
}

SPIRVTypeInst SPIRVGlobalRegistry::changePointerStorageClass(
    SPIRVTypeInst PtrType, SPIRV::StorageClass::StorageClass SC,
    MachineInstr &I) {
  [[maybe_unused]] SPIRV::StorageClass::StorageClass OldSC =
      getPointerStorageClass(PtrType);
  assert(storageClassRequiresExplicitLayout(OldSC) ==
         storageClassRequiresExplicitLayout(SC));

  SPIRVTypeInst PointeeType = getPointeeType(PtrType);
  MachineIRBuilder MIRBuilder(I);
  return getOrCreateSPIRVPointerTypeInternal(PointeeType, MIRBuilder, SC);
}

SPIRVTypeInst SPIRVGlobalRegistry::getOrCreateSPIRVPointerType(
    SPIRVTypeInst BaseType, MachineIRBuilder &MIRBuilder,
    SPIRV::StorageClass::StorageClass SC, bool EmitIR) {
  const Type *LLVMType = getTypeForSPIRVType(BaseType);
  assert(!storageClassRequiresExplicitLayout(SC));
  SPIRVTypeInst R = getOrCreateSPIRVPointerType(LLVMType, MIRBuilder, SC,
                                                /*ForceTyped=*/false, EmitIR);
  assert(
      (R->getOpcode() == SPIRV::OpTypeUntypedPointerKHR ||
       getPointeeType(R) == BaseType) &&
      "The base type was not correctly laid out for the given storage class.");
  return R;
}

SPIRVTypeInst SPIRVGlobalRegistry::getOrCreateSPIRVPointerTypeInternal(
    SPIRVTypeInst BaseType, MachineIRBuilder &MIRBuilder,
    SPIRV::StorageClass::StorageClass SC, bool ForceTyped) {
  // Check if we should use untyped pointers.
  const SPIRVSubtarget &ST =
      cast<SPIRVSubtarget>(MIRBuilder.getMF().getSubtarget());
  if (!ForceTyped && shouldUseUntypedPointer(BaseType, ST))
    return getOrCreateSPIRVUntypedPointerType(SC, MIRBuilder);

  const Type *PointerElementType = getTypeForSPIRVType(BaseType);
  unsigned AddressSpace = storageClassToAddressSpace(SC);
  if (const MachineInstr *MI = findMI(PointerElementType, AddressSpace, CurMF))
    return MI;
  Type *Ty = TypedPointerType::get(const_cast<Type *>(PointerElementType),
                                   AddressSpace);
  const MachineInstr *NewMI = createConstOrTypeAtFunctionEntry(
      MIRBuilder, [&](MachineIRBuilder &MIRBuilder) {
        return BuildMI(MIRBuilder.getMBB(), MIRBuilder.getInsertPt(),
                       MIRBuilder.getDebugLoc(),
                       MIRBuilder.getTII().get(SPIRV::OpTypePointer))
            .addDef(createTypeVReg(CurMF->getRegInfo()))
            .addImm(static_cast<uint32_t>(SC))
            .addUse(getSPIRVTypeID(BaseType));
      });
  add(PointerElementType, AddressSpace, NewMI);
  return finishCreatingSPIRVType(Ty, NewMI);
}

SPIRVTypeInst SPIRVGlobalRegistry::getOrCreateSPIRVUntypedPointerType(
    SPIRV::StorageClass::StorageClass SC, MachineIRBuilder &MIRBuilder) {
  [[maybe_unused]] const SPIRVSubtarget &ST =
      cast<SPIRVSubtarget>(MIRBuilder.getMF().getSubtarget());
  assert(ST.canUseExtension(SPIRV::Extension::SPV_KHR_untyped_pointers) &&
         !ST.isShader() && "Untyped pointers are not available");
  unsigned AddressSpace = storageClassToAddressSpace(SC);
  // Use STK_UntypedPointer handle keyed by address space only.
  auto Handle = SPIRV::irhandle_untyped_pointer(AddressSpace);
  if (const MachineInstr *MI = findMI(Handle, CurMF))
    return MI;

  Type *Ty = PointerType::get(MIRBuilder.getMF().getFunction().getContext(),
                              AddressSpace);
  const MachineInstr *NewMI = createConstOrTypeAtFunctionEntry(
      MIRBuilder, [&](MachineIRBuilder &MIRBuilder) {
        return BuildMI(MIRBuilder.getMBB(), MIRBuilder.getInsertPt(),
                       MIRBuilder.getDebugLoc(),
                       MIRBuilder.getTII().get(SPIRV::OpTypeUntypedPointerKHR))
            .addDef(createTypeVReg(CurMF->getRegInfo()))
            .addImm(static_cast<uint32_t>(SC));
      });
  add(Handle, NewMI);
  return finishCreatingSPIRVType(Ty, NewMI);
}

Register SPIRVGlobalRegistry::getOrCreateUndef(MachineInstr &I,
                                               SPIRVTypeInst SpvType,
                                               const SPIRVInstrInfo &TII) {
  UndefValue *UV =
      UndefValue::get(const_cast<Type *>(getTypeForSPIRVType(SpvType)));
  Register Res = find(UV, CurMF);
  if (Res.isValid())
    return Res;

  LLT LLTy = LLT::scalar(64);
  Res = CurMF->getRegInfo().createGenericVirtualRegister(LLTy);
  CurMF->getRegInfo().setRegClass(Res, &SPIRV::iIDRegClass);
  assignSPIRVTypeToVReg(SpvType, Res, *CurMF);

  MachineInstr *DepMI =
      const_cast<MachineInstr *>(static_cast<const MachineInstr *>(SpvType));
  MachineIRBuilder MIRBuilder(*DepMI->getParent(), DepMI->getIterator());
  const MachineInstr *NewMI = createConstOrTypeAtFunctionEntry(
      MIRBuilder, [&](MachineIRBuilder &MIRBuilder) {
        auto MIB = BuildMI(MIRBuilder.getMBB(), *MIRBuilder.getInsertPt(),
                           MIRBuilder.getDL(), TII.get(SPIRV::OpUndef))
                       .addDef(Res)
                       .addUse(getSPIRVTypeID(SpvType));
        constrainSelectedInstRegOperands(MIB);
        return MIB;
      });
  add(UV, NewMI);
  return Res;
}

const TargetRegisterClass *
SPIRVGlobalRegistry::getRegClass(SPIRVTypeInst SpvType) const {
  unsigned Opcode = SpvType->getOpcode();
  switch (Opcode) {
  case SPIRV::OpTypeFloat:
    return &SPIRV::fIDRegClass;
  case SPIRV::OpTypePointer:
  case SPIRV::OpTypeUntypedPointerKHR:
    return &SPIRV::pIDRegClass;
  case SPIRV::OpTypeVector:
  case SPIRV::OpTypeVectorIdEXT: {
    SPIRVTypeInst ElemType = getScalarOrVectorComponentType(SpvType);
    unsigned ElemOpcode = ElemType ? ElemType->getOpcode() : 0;
    if (ElemOpcode == SPIRV::OpTypeFloat)
      return &SPIRV::vfIDRegClass;
    if (ElemType && ElemType.isPointer())
      return &SPIRV::vpIDRegClass;
    return &SPIRV::viIDRegClass;
  }
  }
  return &SPIRV::iIDRegClass;
}

static LLT getFloatRegType(SPIRVTypeInst FloatType) {
  if (FloatType->getNumOperands() == 3) {
    switch (FloatType->getOperand(2).getImm()) {
    case SPIRV::FPEncoding::BFloat16KHR:
      return LLT::bfloat16();
    case SPIRV::FPEncoding::Float8E4M3EXT:
      return LLT::floatingPoint(APFloat::S_Float8E4M3FN);
    case SPIRV::FPEncoding::Float8E5M2EXT:
      return LLT::floatingPoint(APFloat::S_Float8E5M2);
    }
  }
  return LLT::floatIEEE(FloatType->getOperand(1).getImm());
}

LLT SPIRVGlobalRegistry::getRegType(SPIRVTypeInst SpvType) const {
  unsigned Opcode = SpvType ? SpvType->getOpcode() : 0;
  switch (Opcode) {
  case SPIRV::OpTypeFloat:
    return getFloatRegType(SpvType);
  case SPIRV::OpTypeInt:
  case SPIRV::OpTypeBool:
    return LLT::scalar(getScalarOrVectorBitWidth(SpvType));
  case SPIRV::OpTypePointer:
  case SPIRV::OpTypeUntypedPointerKHR:
    return LLT::pointer(getAS(SpvType), getPointerSize());
  case SPIRV::OpTypeVector:
  case SPIRV::OpTypeVectorIdEXT: {
    SPIRVTypeInst ElemType = getScalarOrVectorComponentType(SpvType);
    LLT ET;
    switch (ElemType ? ElemType->getOpcode() : 0) {
    case SPIRV::OpTypePointer:
    case SPIRV::OpTypeUntypedPointerKHR:
      ET = LLT::pointer(getAS(ElemType), getPointerSize());
      break;
    case SPIRV::OpTypeFloat:
      ET = getFloatRegType(ElemType);
      break;
    case SPIRV::OpTypeInt:
    case SPIRV::OpTypeBool:
      ET = LLT::scalar(getScalarOrVectorBitWidth(ElemType));
      break;
    default:
      ET = LLT::scalar(64);
    }
    auto EC = ElementCount::getFixed(getScalarOrVectorComponentCount(SpvType));
    return LLT::scalarOrVector(EC, ET);
  }
  }
  return LLT::scalar(64);
}

// Aliasing list MD contains several scope MD nodes whithin it. Each scope MD
// has a selfreference and an extra MD node for aliasing domain and also it
// can contain an optional string operand. Domain MD contains a self-reference
// with an optional string operand. Here we unfold the list, creating SPIR-V
// aliasing instructions.
// TODO: add support for an optional string operand.
MachineInstr *SPIRVGlobalRegistry::getOrAddMemAliasingINTELInst(
    MachineIRBuilder &MIRBuilder, const MDNode *AliasingListMD) {
  if (AliasingListMD->getNumOperands() == 0)
    return nullptr;
  const MachineFunction *MF = &MIRBuilder.getMF();
  if (auto L = AliasInstMDMap.find({MF, AliasingListMD});
      L != AliasInstMDMap.end())
    return L->second;

  SmallVector<MachineInstr *> ScopeList;
  MachineRegisterInfo *MRI = MIRBuilder.getMRI();
  for (const MDOperand &MDListOp : AliasingListMD->operands()) {
    if (MDNode *ScopeMD = dyn_cast<MDNode>(MDListOp)) {
      if (ScopeMD->getNumOperands() < 2)
        return nullptr;
      MDNode *DomainMD = dyn_cast<MDNode>(ScopeMD->getOperand(1));
      if (!DomainMD)
        return nullptr;
      auto *Domain = [&] {
        auto D = AliasInstMDMap.find({MF, DomainMD});
        if (D != AliasInstMDMap.end())
          return D->second;
        const Register Ret = MRI->createVirtualRegister(&SPIRV::IDRegClass);
        auto MIB =
            MIRBuilder.buildInstr(SPIRV::OpAliasDomainDeclINTEL).addDef(Ret);
        return MIB.getInstr();
      }();
      AliasInstMDMap.insert(
          std::make_pair(std::make_pair(MF, DomainMD), Domain));
      auto *Scope = [&] {
        auto S = AliasInstMDMap.find({MF, ScopeMD});
        if (S != AliasInstMDMap.end())
          return S->second;
        const Register Ret = MRI->createVirtualRegister(&SPIRV::IDRegClass);
        auto MIB = MIRBuilder.buildInstr(SPIRV::OpAliasScopeDeclINTEL)
                       .addDef(Ret)
                       .addUse(Domain->getOperand(0).getReg());
        return MIB.getInstr();
      }();
      AliasInstMDMap.insert(std::make_pair(std::make_pair(MF, ScopeMD), Scope));
      ScopeList.push_back(Scope);
    }
  }

  const Register Ret = MRI->createVirtualRegister(&SPIRV::IDRegClass);
  auto MIB =
      MIRBuilder.buildInstr(SPIRV::OpAliasScopeListDeclINTEL).addDef(Ret);
  for (auto *Scope : ScopeList)
    MIB.addUse(Scope->getOperand(0).getReg());
  auto List = MIB.getInstr();
  AliasInstMDMap.insert(
      std::make_pair(std::make_pair(MF, AliasingListMD), List));
  return List;
}

void SPIRVGlobalRegistry::buildMemAliasingOpDecorate(
    Register Reg, MachineIRBuilder &MIRBuilder, uint32_t Dec,
    const MDNode *AliasingListMD) {
  MachineInstr *AliasList =
      getOrAddMemAliasingINTELInst(MIRBuilder, AliasingListMD);
  if (!AliasList)
    return;
  MIRBuilder.buildInstr(SPIRV::OpDecorateId)
      .addUse(Reg)
      .addImm(Dec)
      .addUse(AliasList->getOperand(0).getReg());
}
void SPIRVGlobalRegistry::replaceAllUsesWith(Value *Old, Value *New,
                                             bool DeleteOld) {
  Old->replaceAllUsesWith(New);
  updateIfExistDeducedElementType(Old, New, DeleteOld);
  updateIfExistAssignPtrTypeInstr(Old, New, DeleteOld);
}

void SPIRVGlobalRegistry::buildAssignType(IRBuilder<> &B, Type *Ty, Value *Arg,
                                          bool CanUseAnyVectorRank) {
  Value *OfType = getNormalizedPoisonValue(Ty, CanUseAnyVectorRank);
  CallInst *AssignCI = nullptr;
  if (Arg->getType()->isAggregateType() && Ty->isAggregateType() &&
      allowEmitFakeUse(Arg)) {
    LLVMContext &Ctx = Arg->getContext();
    SmallVector<Metadata *, 2> ArgMDs{
        MDNode::get(Ctx, ValueAsMetadata::getConstant(OfType)),
        MDString::get(Ctx, Arg->getName())};
    B.CreateIntrinsic(Intrinsic::spv_value_md,
                      {MetadataAsValue::get(Ctx, MDTuple::get(Ctx, ArgMDs))});
    AssignCI = B.CreateIntrinsicWithoutFolding(Intrinsic::fake_use, {Arg});
  } else {
    AssignCI = buildIntrWithMD(Intrinsic::spv_assign_type, {Arg->getType()},
                               OfType, Arg, {}, B);
  }
  addAssignPtrTypeInstr(Arg, AssignCI);
}

void SPIRVGlobalRegistry::buildAssignPtr(IRBuilder<> &B, Type *ElemTy,
                                         Value *Arg) {
  Value *OfType = PoisonValue::get(ElemTy);
  CallInst *AssignPtrTyCI = findAssignPtrTypeInstr(Arg);
  Function *CurrF =
      B.GetInsertBlock() ? B.GetInsertBlock()->getParent() : nullptr;
  if (AssignPtrTyCI == nullptr ||
      AssignPtrTyCI->getParent()->getParent() != CurrF) {
    AssignPtrTyCI = buildIntrWithMD(
        Intrinsic::spv_assign_ptr_type, {Arg->getType()}, OfType, Arg,
        {B.getInt32(getPointerAddressSpace(Arg->getType()))}, B);
    addDeducedElementType(AssignPtrTyCI, ElemTy);
    addDeducedElementType(Arg, ElemTy);
    addAssignPtrTypeInstr(Arg, AssignPtrTyCI);
  } else {
    updateAssignType(AssignPtrTyCI, Arg, OfType);
  }
}

void SPIRVGlobalRegistry::updateAssignType(CallInst *AssignCI, Value *Arg,
                                           Value *OfType) {
  AssignCI->setArgOperand(1, buildMD(OfType));
  if (cast<IntrinsicInst>(AssignCI)->getIntrinsicID() !=
      Intrinsic::spv_assign_ptr_type)
    return;

  // update association with the pointee type
  Type *ElemTy = OfType->getType();
  addDeducedElementType(AssignCI, ElemTy);
  addDeducedElementType(Arg, ElemTy);
}

void SPIRVGlobalRegistry::addStructOffsetDecorations(
    Register Reg, StructType *Ty, MachineIRBuilder &MIRBuilder) {
  ArrayRef<TypeSize> Offsets = DL.getStructLayout(Ty)->getMemberOffsets();
  for (uint32_t I = 0; I < Ty->getNumElements(); ++I) {
    buildOpMemberDecorate(Reg, MIRBuilder, SPIRV::Decoration::Offset, I,
                          {static_cast<uint32_t>(Offsets[I])});
  }
}

void SPIRVGlobalRegistry::addArrayStrideDecorations(
    Register Reg, Type *ElementType, MachineIRBuilder &MIRBuilder) {
  uint32_t SizeInBytes = DL.getTypeAllocSize(ElementType);
  buildOpDecorate(Reg, MIRBuilder, SPIRV::Decoration::ArrayStride,
                  {SizeInBytes});
}
