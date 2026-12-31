//===-- SPIRVPostLegalizer.cpp - amend info after legalization -*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The pass partially applies pre-legalization logic to new instructions
// inserted as a result of legalization:
// - assigns SPIR-V types to registers for new instructions.
// - inserts ASSIGN_TYPE pseudo-instructions required for type folding.
//
//===----------------------------------------------------------------------===//

#include "SPIRV.h"
#include "SPIRVSubtarget.h"
#include "SPIRVUtils.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/CodeGen/GlobalISel/GenericMachineInstrs.h"
#include "llvm/CodeGen/LowLevelTypeUtils.h"
#include "llvm/CodeGen/MFPropsModifier.h"
#include "llvm/CodeGen/MachineFrameInfo.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineFunctionAnalysisManager.h"
#include "llvm/CodeGen/MachinePassManager.h"
#include "llvm/IR/Analysis.h"
#include "llvm/IR/IntrinsicsSPIRV.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/ErrorHandling.h"

#define DEBUG_TYPE "spirv-postlegalizer"

using namespace llvm;

namespace {
class SPIRVPostLegalizerLegacy : public MachineFunctionPass {
public:
  static char ID;
  SPIRVPostLegalizerLegacy() : MachineFunctionPass(ID) {}
  bool runOnMachineFunction(MachineFunction &MF) override;
  MachineFunctionProperties getSetProperties() const override {
    return MachineFunctionProperties().setRegBankSelected();
  }
};
} // namespace

namespace llvm {
//  Defined in SPIRVPreLegalizer.cpp.
extern void updateRegType(Register Reg, Type *Ty, SPIRVTypeInst SpirvTy,
                          SPIRVGlobalRegistry *GR, MachineIRBuilder &MIB,
                          MachineRegisterInfo &MRI);
extern void processInstr(MachineInstr &MI, MachineIRBuilder &MIB,
                         MachineRegisterInfo &MRI, SPIRVGlobalRegistry *GR,
                         SPIRVTypeInst KnownResType);
} // namespace llvm

static SPIRVTypeInst deduceIntTypeFromResult(Register ResVReg,
                                             MachineIRBuilder &MIB,
                                             SPIRVGlobalRegistry *GR) {
  const LLT &Ty = MIB.getMRI()->getType(ResVReg);
  SPIRVTypeInst ScalarType =
      GR->getOrCreateSPIRVIntegerType(Ty.getScalarSizeInBits(), MIB);
  if (Ty.isVector())
    return GR->getOrCreateSPIRVVectorType(ScalarType, Ty.getNumElements(), MIB,
                                          false);
  return ScalarType;
}

static SPIRVTypeInst deduceFloatTypeFromLLT(LLT Ty, MachineIRBuilder &MIB,
                                            SPIRVGlobalRegistry *GR) {
  Type *IRTy = Type::getFloatingPointTy(
      MIB.getContext(), getFltSemanticForLLT(Ty.getScalarType()));
  if (Ty.isVector())
    IRTy = FixedVectorType::get(IRTy, Ty.getNumElements());
  return GR->getOrCreateSPIRVType(IRTy, MIB, SPIRV::AccessQualifier::ReadWrite,
                                  false);
}

static SPIRVTypeInst deduceTypeFromSingleOperand(MachineInstr *I,
                                                 MachineIRBuilder &MIB,
                                                 SPIRVGlobalRegistry *GR,
                                                 unsigned OpIdx) {
  Register OpReg = I->getOperand(OpIdx).getReg();
  if (SPIRVTypeInst OpType = GR->getSPIRVTypeForVReg(OpReg)) {
    if (SPIRVTypeInst CompType = GR->getScalarOrVectorComponentType(OpType)) {
      Register ResVReg = I->getOperand(0).getReg();
      const LLT &ResLLT = MIB.getMRI()->getType(ResVReg);
      if (ResLLT.isVector())
        return GR->getOrCreateSPIRVVectorType(CompType, ResLLT.getNumElements(),
                                              MIB, false);
      return CompType;
    }
  }
  return nullptr;
}

static SPIRVTypeInst deduceTypeFromOperandRange(MachineInstr *I,
                                                MachineIRBuilder &MIB,
                                                SPIRVGlobalRegistry *GR,
                                                unsigned StartOp,
                                                unsigned EndOp) {
  SPIRVTypeInst ResType = nullptr;
  for (unsigned i = StartOp; i < EndOp; ++i) {
    if (SPIRVTypeInst Type = deduceTypeFromSingleOperand(I, MIB, GR, i)) {
#ifdef EXPENSIVE_CHECKS
      assert(!ResType || Type == ResType && "Conflicting type from operands.");
      ResType = Type;
#else
      return Type;
#endif
    }
  }
  return ResType;
}

static SPIRVTypeInst deduceTypeFromResultRegister(MachineInstr *Use,
                                                  Register UseRegister,
                                                  SPIRVGlobalRegistry *GR,
                                                  MachineIRBuilder &MIB) {
  for (const MachineOperand &MO : Use->defs()) {
    if (!MO.isReg())
      continue;
    if (SPIRVTypeInst OpType = GR->getSPIRVTypeForVReg(MO.getReg())) {
      if (SPIRVTypeInst CompType = GR->getScalarOrVectorComponentType(OpType)) {
        const LLT &ResLLT = MIB.getMRI()->getType(UseRegister);
        if (ResLLT.isVector())
          return GR->getOrCreateSPIRVVectorType(
              CompType, ResLLT.getNumElements(), MIB, false);
        return CompType;
      }
    }
  }
  return nullptr;
}

static SPIRVTypeInst
deducePointerTypeFromResultRegister(MachineInstr *Use, Register UseRegister,
                                    SPIRVGlobalRegistry *GR,
                                    MachineIRBuilder &MIB) {
  assert(Use->getOpcode() == TargetOpcode::G_LOAD ||
         Use->getOpcode() == TargetOpcode::G_STORE);

  Register ValueReg = Use->getOperand(0).getReg();
  SPIRVTypeInst ValueType = GR->getSPIRVTypeForVReg(ValueReg);
  if (!ValueType)
    return nullptr;

  return GR->getOrCreateSPIRVPointerType(ValueType, MIB,
                                         SPIRV::StorageClass::Function);
}

static SPIRVTypeInst deduceTypeFromPointerOperand(MachineInstr *Use,
                                                  Register UseRegister,
                                                  SPIRVGlobalRegistry *GR,
                                                  MachineIRBuilder &MIB) {
  assert(Use->getOpcode() == TargetOpcode::G_LOAD ||
         Use->getOpcode() == TargetOpcode::G_STORE);

  Register PtrReg = Use->getOperand(1).getReg();
  SPIRVTypeInst PtrType = GR->getSPIRVTypeForVReg(PtrReg);
  if (!PtrType)
    return nullptr;

  return GR->getPointeeType(PtrType);
}

static SPIRVTypeInst deduceTypeFromUses(Register Reg, MachineFunction &MF,
                                        SPIRVGlobalRegistry *GR,
                                        MachineIRBuilder &MIB) {
  MachineRegisterInfo &MRI = MF.getRegInfo();
  for (MachineInstr &Use : MRI.use_nodbg_instructions(Reg)) {
    SPIRVTypeInst ResType = nullptr;
    LLVM_DEBUG(dbgs() << "Looking at use " << Use);
    switch (Use.getOpcode()) {
    case TargetOpcode::G_BUILD_VECTOR:
    case TargetOpcode::G_CONCAT_VECTORS:
    case TargetOpcode::G_SHUFFLE_VECTOR:
    case TargetOpcode::G_EXTRACT_VECTOR_ELT:
    case TargetOpcode::G_UNMERGE_VALUES:
    case TargetOpcode::G_ADD:
    case TargetOpcode::G_SUB:
    case TargetOpcode::G_MUL:
    case TargetOpcode::G_SDIV:
    case TargetOpcode::G_UDIV:
    case TargetOpcode::G_SREM:
    case TargetOpcode::G_UREM:
    case TargetOpcode::COPY:
      ResType = deduceTypeFromResultRegister(&Use, Reg, GR, MIB);
      break;
    case TargetOpcode::G_SELECT:
      if (Reg == Use.getOperand(2).getReg() ||
          Reg == Use.getOperand(3).getReg())
        ResType = deduceTypeFromResultRegister(&Use, Reg, GR, MIB);
      break;
    case TargetOpcode::G_LOAD:
    case TargetOpcode::G_STORE:
      if (Reg == Use.getOperand(1).getReg())
        ResType = deducePointerTypeFromResultRegister(&Use, Reg, GR, MIB);
      else
        ResType = deduceTypeFromPointerOperand(&Use, Reg, GR, MIB);
      break;
    case TargetOpcode::G_INTRINSIC_W_SIDE_EFFECTS:
    case TargetOpcode::G_INTRINSIC: {
      auto IntrinsicID = cast<GIntrinsic>(Use).getIntrinsicID();
      if (IntrinsicID == Intrinsic::spv_insertelt) {
        if (Reg == Use.getOperand(2).getReg())
          ResType = deduceTypeFromResultRegister(&Use, Reg, GR, MIB);
      } else if (IntrinsicID == Intrinsic::spv_extractelt) {
        if (Reg == Use.getOperand(2).getReg())
          ResType = deduceTypeFromResultRegister(&Use, Reg, GR, MIB);
      }
      break;
    }
    }
    if (ResType) {
      LLVM_DEBUG(dbgs() << "Deduced type from use " << *ResType);
      return ResType;
    }
  }
  return nullptr;
}

static SPIRVTypeInst deduceGEPType(MachineInstr *I, SPIRVGlobalRegistry *GR,
                                   MachineIRBuilder &MIB) {
  LLVM_DEBUG(dbgs() << "Deducing GEP type for: " << *I);
  Register PtrReg = I->getOperand(3).getReg();
  SPIRVTypeInst PtrType = GR->getSPIRVTypeForVReg(PtrReg);
  if (!PtrType) {
    LLVM_DEBUG(dbgs() << "  Could not get type for pointer operand.\n");
    return nullptr;
  }

  SPIRVTypeInst PointeeType = GR->getPointeeType(PtrType);
  if (!PointeeType) {
    LLVM_DEBUG(dbgs() << "  Could not get pointee type from pointer type.\n");
    return nullptr;
  }

  MachineRegisterInfo *MRI = MIB.getMRI();

  // The first index (operand 4) steps over the pointer, so the type doesn't
  // change.
  for (unsigned i = 5; i < I->getNumOperands(); ++i) {
    LLVM_DEBUG(dbgs() << "  Traversing index " << i
                      << ", current type: " << *PointeeType);
    switch (PointeeType->getOpcode()) {
    case SPIRV::OpTypeArray:
    case SPIRV::OpTypeRuntimeArray:
    case SPIRV::OpTypeVector:
    case SPIRV::OpTypeVectorIdEXT: {
      Register ElemTypeReg = PointeeType->getOperand(1).getReg();
      PointeeType = GR->getSPIRVTypeForVReg(ElemTypeReg);
      break;
    }
    case SPIRV::OpTypeStruct: {
      MachineOperand &IdxOp = I->getOperand(i);
      if (!IdxOp.isReg()) {
        LLVM_DEBUG(dbgs() << "  Index is not a register.\n");
        return nullptr;
      }
      MachineInstr *Def = MRI->getVRegDef(IdxOp.getReg());
      if (!Def) {
        LLVM_DEBUG(
            dbgs() << "  Could not find definition for index register.\n");
        return nullptr;
      }

      uint64_t IndexVal = foldImm(IdxOp, MRI);
      if (IndexVal >= PointeeType->getNumOperands() - 1) {
        LLVM_DEBUG(dbgs() << "  Struct index out of bounds.\n");
        return nullptr;
      }

      Register MemberTypeReg = PointeeType->getOperand(IndexVal + 1).getReg();
      PointeeType = GR->getSPIRVTypeForVReg(MemberTypeReg);
      break;
    }
    default:
      LLVM_DEBUG(dbgs() << "  Unknown type opcode for GEP traversal.\n");
      return nullptr;
    }

    if (!PointeeType) {
      LLVM_DEBUG(dbgs() << "  Could not resolve next pointee type.\n");
      return nullptr;
    }
  }
  LLVM_DEBUG(dbgs() << "  Final pointee type: " << *PointeeType);

  SPIRV::StorageClass::StorageClass SC = GR->getPointerStorageClass(PtrType);
  SPIRVTypeInst Res = GR->getOrCreateSPIRVPointerType(PointeeType, MIB, SC);
  LLVM_DEBUG(dbgs() << "  Deduced GEP type: " << *Res);
  return Res;
}

static SPIRVTypeInst deduceResultTypeFromOperands(MachineInstr *I,
                                                  SPIRVGlobalRegistry *GR,
                                                  MachineIRBuilder &MIB) {
  Register ResVReg = I->getOperand(0).getReg();
  switch (I->getOpcode()) {
  case TargetOpcode::G_CONSTANT:
  case TargetOpcode::G_ANYEXT:
  case TargetOpcode::G_SEXT:
  case TargetOpcode::G_ZEXT:
  case TargetOpcode::G_TRUNC:
  case TargetOpcode::G_FPTOSI:
  case TargetOpcode::G_FPTOUI:
    return deduceIntTypeFromResult(ResVReg, MIB, GR);
  case TargetOpcode::G_BUILD_VECTOR:
    return deduceTypeFromOperandRange(I, MIB, GR, 1, I->getNumOperands());
  case TargetOpcode::G_SHUFFLE_VECTOR:
    return deduceTypeFromOperandRange(I, MIB, GR, 1, 3);
  case TargetOpcode::G_SELECT:
    return deduceTypeFromOperandRange(I, MIB, GR, 2, 4);
  case TargetOpcode::G_INTRINSIC_W_SIDE_EFFECTS:
  case TargetOpcode::G_INTRINSIC: {
    auto IntrinsicID = cast<GIntrinsic>(I)->getIntrinsicID();
    if (IntrinsicID == Intrinsic::spv_gep)
      return deduceGEPType(I, GR, MIB);
    if (IntrinsicID == Intrinsic::spv_extractelt)
      return deduceTypeFromSingleOperand(I, MIB, GR, 2);
    break;
  }
  case TargetOpcode::G_LOAD: {
    SPIRVTypeInst PtrType = deduceTypeFromSingleOperand(I, MIB, GR, 1);
    SPIRVTypeInst Pointee = PtrType ? GR->getPointeeType(PtrType) : nullptr;
    // After narrowing, prefer the result LLT over a stale pointer pointee type.
    if (Pointee) {
      LLT ResLLT = MIB.getMRI()->getType(ResVReg);
      if (ResLLT.isValid() && ResLLT.isScalar() && !ResLLT.isPointer()) {
        unsigned Bits = ResLLT.getSizeInBits();
        unsigned PTBits = GR->getScalarOrVectorBitWidth(Pointee);
        if (Bits == 1 && Pointee->getOpcode() != SPIRV::OpTypeBool)
          return GR->getOrCreateSPIRVBoolType(MIB, false);
        if (Bits != 1 && Pointee->getOpcode() == SPIRV::OpTypeInt &&
            PTBits != Bits)
          return GR->getOrCreateSPIRVIntegerType(Bits, MIB);
      }
    }
    if (!Pointee)
      Pointee = deduceIntTypeFromResult(ResVReg, MIB, GR);
    return Pointee;
  }
  case TargetOpcode::G_PHI: {
    for (unsigned Idx = 1; Idx < I->getNumOperands(); Idx += 2) {
      Register OpReg = I->getOperand(Idx).getReg();
      if (SPIRVTypeInst OpType = GR->getSPIRVTypeForVReg(OpReg))
        return OpType;
    }
    return nullptr;
  }
  default:
    if (I->getNumDefs() == 1 && I->getNumOperands() > 1 &&
        I->getOperand(1).isReg()) {
      // Integer results of float operands, e.g. G_BITCAST or G_LROUND.
      Register OpReg = I->getOperand(1).getReg();
      LLT ResLLT = MIB.getMRI()->getType(ResVReg);
      if ((ResLLT.isInteger() || ResLLT.isIntegerVector()) &&
          GR->getSPIRVTypeForVReg(OpReg) &&
          GR->isScalarOrVectorOfType(OpReg, SPIRV::OpTypeFloat))
        return deduceIntTypeFromResult(ResVReg, MIB, GR);
      return deduceTypeFromSingleOperand(I, MIB, GR, 1);
    }
  }
  return nullptr;
}

static bool deduceAndAssignTypeForGUnmerge(MachineInstr *I, MachineFunction &MF,
                                           SPIRVGlobalRegistry *GR,
                                           MachineIRBuilder &MIB) {
  MachineRegisterInfo &MRI = MF.getRegInfo();
  Register SrcReg = I->getOperand(I->getNumOperands() - 1).getReg();
  SPIRVTypeInst SrcType = GR->getSPIRVTypeForVReg(SrcReg);
  // Legalization can split a wide scalar (e.g. i128 narrowed to i64 pairs)
  // with G_UNMERGE_VALUES. For a vector source the defs are its elements; for
  // a scalar source the defs are narrower scalars that must take their own LLT
  // widths (a scalar type's component type is the type itself).
  bool ScalarSource = SrcType && !isVectorType(SrcType);
  SPIRVTypeInst ScalarType = nullptr;
  if (SrcType && !ScalarSource)
    ScalarType = GR->getScalarOrVectorComponentType(SrcType);

  if (!ScalarType && !ScalarSource) {
    // If we could not deduce the type from the source, try to deduce it from
    // the uses of the results.
    for (unsigned i = 0; i < I->getNumDefs(); ++i) {
      Register DefReg = I->getOperand(i).getReg();
      ScalarType = deduceTypeFromUses(DefReg, MF, GR, MIB);
      if (ScalarType) {
        ScalarType = GR->getScalarOrVectorComponentType(ScalarType);
        break;
      }
    }
  }

  if (!ScalarType && !ScalarSource)
    return false;

  for (unsigned i = 0; i < I->getNumOperands(); ++i) {
    Register DefReg = I->getOperand(i).getReg();
    if (GR->getSPIRVTypeForVReg(DefReg))
      continue;

    LLT DefLLT = MRI.getType(DefReg);
    SPIRVTypeInst ResType = nullptr;
    if (ScalarSource) {
      if (!DefLLT.isValid())
        continue;
      ResType = deduceIntTypeFromResult(DefReg, MIB, GR);
    } else {
      ResType =
          DefLLT.isVector()
              ? GR->getOrCreateSPIRVVectorType(
                    ScalarType, DefLLT.getNumElements(), *I,
                    *MF.getSubtarget<SPIRVSubtarget>().getInstrInfo())
              : ScalarType;
    }
    setRegClassType(DefReg, ResType, GR, &MRI, MF);
  }
  return true;
}

static bool deduceAndAssignSpirvType(MachineInstr *I, MachineFunction &MF,
                                     SPIRVGlobalRegistry *GR,
                                     MachineIRBuilder &MIB) {
  LLVM_DEBUG(dbgs() << "\nProcessing instruction: " << *I);
  MachineRegisterInfo &MRI = MF.getRegInfo();
  Register ResVReg = I->getOperand(0).getReg();

  // G_UNMERGE_VALUES is handled separately because it has multiple definitions,
  // unlike the other instructions which have a single result register. The main
  // deduction logic is designed for the single-definition case.
  if (I->getOpcode() == TargetOpcode::G_UNMERGE_VALUES)
    return deduceAndAssignTypeForGUnmerge(I, MF, GR, MIB);

  // Overflow/carry instructions have two defs (value + carry-out). Legalization
  // of wider-than-native scalars (e.g. i128 add/sub narrowed to i64 pairs by
  // narrowScalarAddSub) creates these artifacts, and the single-def deduction
  // below would only type def 0, leaving the carry def untyped and unbanked.
  // Type every def here: 1-bit carries map to OpTypeBool, the rest to their
  // LLT-width integer type.
  switch (I->getOpcode()) {
  case TargetOpcode::G_UADDO:
  case TargetOpcode::G_USUBO:
  case TargetOpcode::G_SADDO:
  case TargetOpcode::G_SSUBO:
  case TargetOpcode::G_UADDE:
  case TargetOpcode::G_USUBE:
  case TargetOpcode::G_SADDE:
  case TargetOpcode::G_SSUBE:
    for (unsigned Idx = 0; Idx < I->getNumDefs(); ++Idx) {
      Register DefReg = I->getOperand(Idx).getReg();
      if (GR->getSPIRVTypeForVReg(DefReg))
        continue;
      const LLT &DefLLT = MRI.getType(DefReg);
      if (!DefLLT.isValid())
        continue;
      SPIRVTypeInst DefType =
          DefLLT.getScalarSizeInBits() == 1
              ? GR->getOrCreateSPIRVBoolType(MIB, /*EmitIR=*/true)
              : deduceIntTypeFromResult(DefReg, MIB, GR);
      setRegClassType(DefReg, DefType, GR, &MRI, MF);
    }
    return true;
  default:
    break;
  }

  // Def 0 is typed, leave any other defs to the default typing.
  if (GR->getSPIRVTypeForVReg(ResVReg))
    return false;

  LLVM_DEBUG(dbgs() << "Inferring type from operands\n");
  SPIRVTypeInst ResType = deduceResultTypeFromOperands(I, GR, MIB);
  if (!ResType) {
    LLVM_DEBUG(dbgs() << "Inferring type from uses\n");
    ResType = deduceTypeFromUses(ResVReg, MF, GR, MIB);
  }

  if (!ResType)
    return false;

  LLVM_DEBUG(dbgs() << "Assigned type to " << *I << ": " << *ResType);
  setRegClassType(ResVReg, ResType, GR, &MRI, MF);
  return true;
}

static bool requiresSpirvType(MachineInstr &I, SPIRVGlobalRegistry *GR,
                              MachineRegisterInfo &MRI) {
  LLVM_DEBUG(dbgs() << "Checking if instruction requires a SPIR-V type: "
                    << I;);
  if (I.getNumDefs() == 0) {
    LLVM_DEBUG(dbgs() << "Instruction does not have a definition.\n");
    return false;
  }

  // COPY sits numerically below PRE_ISEL_GENERIC_OPCODE_START, so
  // isPreISelOpcode() is false for it. Legalization can still create copies
  // whose defs need types and register banks (e.g. halves split out of
  // narrowed wider scalars), so treat COPY like the other generic opcodes.
  if (!I.isPreISelOpcode() && I.getOpcode() != TargetOpcode::COPY) {
    LLVM_DEBUG(dbgs() << "Instruction is not a generic instruction.\n");
    return false;
  }

  Register ResultRegister = I.defs().begin()->getReg();
  if (GR->getSPIRVTypeForVReg(ResultRegister)) {
    LLVM_DEBUG(dbgs() << "Instruction already has a SPIR-V type.\n");
    if (!MRI.getRegClassOrNull(ResultRegister)) {
      LLVM_DEBUG(dbgs() << "Updating the register class.\n");
      setRegClassType(ResultRegister, GR->getSPIRVTypeForVReg(ResultRegister),
                      GR, &MRI, *GR->CurMF, true);
    }
    return false;
  }

  return true;
}

// Returns true if every def of I has a SPIR-V type afterwards.
static bool assignTypesFromFloatLLTs(MachineInstr &I, SPIRVGlobalRegistry *GR,
                                     MachineRegisterInfo &MRI) {
  bool AllTyped = true;
  for (const MachineOperand &Def : I.defs()) {
    Register Reg = Def.getReg();
    LLT RegTy = MRI.getType(Reg);
    if (GR->getSPIRVTypeForVReg(Reg))
      continue;
    if (!RegTy.isFloatOrFloatVector()) {
      AllTyped = false;
      continue;
    }
    MachineIRBuilder MIB(I);
    SPIRVTypeInst Ty = deduceFloatTypeFromLLT(RegTy, MIB, GR);
    LLVM_DEBUG(dbgs() << "Assigned type from LLT to " << I << ": " << *Ty);
    setRegClassType(Reg, Ty, GR, &MRI, *I.getMF());
  }
  return AllTyped;
}

static void registerSpirvTypeForNewInstructions(MachineFunction &MF,
                                                SPIRVGlobalRegistry *GR) {
  MachineRegisterInfo &MRI = MF.getRegInfo();
  SmallVector<MachineInstr *, 8> Worklist;
  for (MachineBasicBlock &MBB : MF) {
    for (MachineInstr &I : MBB) {
      if (requiresSpirvType(I, GR, MRI) &&
          !assignTypesFromFloatLLTs(I, GR, MRI))
        Worklist.push_back(&I);
    }
  }

  if (Worklist.empty()) {
    LLVM_DEBUG(dbgs() << "Initial worklist is empty.\n");
    return;
  }

  LLVM_DEBUG(dbgs() << "Initial worklist:\n";
             for (auto *I : Worklist) { I->dump(); });

  bool Changed;
  do {
    Changed = false;
    SmallVector<MachineInstr *, 8> NextWorklist;

    for (MachineInstr *I : Worklist) {
      MachineIRBuilder MIB(*I);
      if (deduceAndAssignSpirvType(I, MF, GR, MIB)) {
        Changed = true;
      } else {
        NextWorklist.push_back(I);
      }
    }
    Worklist = std::move(NextWorklist);
    LLVM_DEBUG(dbgs() << "Worklist size: " << Worklist.size() << "\n");
  } while (Changed);

  if (Worklist.empty())
    return;

  for (auto *I : Worklist) {
    MachineIRBuilder MIB(*I);
    LLVM_DEBUG(dbgs() << "Assigning default type to results in " << *I);
    for (unsigned Idx = 0; Idx < I->getNumDefs(); ++Idx) {
      Register ResVReg = I->getOperand(Idx).getReg();
      if (GR->getSPIRVTypeForVReg(ResVReg))
        continue;
      const LLT &ResLLT = MRI.getType(ResVReg);
      SPIRVTypeInst ResType = nullptr;
      if (ResLLT.isVector()) {
        SPIRVTypeInst CompType = GR->getOrCreateSPIRVIntegerType(
            ResLLT.getElementType().getSizeInBits(), MIB);
        ResType = GR->getOrCreateSPIRVVectorType(
            CompType, ResLLT.getNumElements(), MIB, false);
      } else {
        ResType = GR->getOrCreateSPIRVIntegerType(ResLLT.getSizeInBits(), MIB);
      }
      setRegClassType(ResVReg, ResType, GR, &MRI, MF, true);
    }
  }
}

static bool hasAssignType(Register Reg, MachineRegisterInfo &MRI) {
  for (MachineInstr &UseInstr : MRI.use_nodbg_instructions(Reg)) {
    if (UseInstr.getOpcode() == SPIRV::ASSIGN_TYPE) {
      return true;
    }
  }
  return false;
}

static void generateAssignType(MachineInstr &MI, Register ResultRegister,
                               SPIRVTypeInst ResultType,
                               SPIRVGlobalRegistry *GR,
                               MachineRegisterInfo &MRI) {
  LLVM_DEBUG(dbgs() << "  Adding ASSIGN_TYPE for ResultRegister: "
                    << printReg(ResultRegister, MRI.getTargetRegisterInfo())
                    << " with type: " << *ResultType);
  MachineIRBuilder MIB(MI);
  updateRegType(ResultRegister, nullptr, ResultType, GR, MIB, MRI);
  MIB.setInsertPt(*MI.getParent(), std::next(MI.getIterator()));

  // Tablegen definition assumes SPIRV::ASSIGN_TYPE pseudo-instruction is
  // present after each auto-folded instruction to take a type reference
  // from.
  Register NewReg =
      MRI.createGenericVirtualRegister(MRI.getType(ResultRegister));
  const auto *RegClass = GR->getRegClass(ResultType);
  MRI.setRegClass(NewReg, RegClass);
  MRI.setRegClass(ResultRegister, RegClass);

  GR->assignSPIRVTypeToVReg(ResultType, ResultRegister, MIB.getMF());
  // This is to make it convenient for Legalizer to get the SPIRVType
  // when processing the actual MI (i.e. not pseudo one).
  GR->assignSPIRVTypeToVReg(ResultType, NewReg, MIB.getMF());
  // Copy MIFlags from Def to ASSIGN_TYPE instruction. It's required to
  // keep the flags after instruction selection.
  const uint32_t Flags = MI.getFlags();
  MIB.buildInstr(SPIRV::ASSIGN_TYPE)
      .addDef(ResultRegister)
      .addUse(NewReg)
      .addUse(GR->getSPIRVTypeID(ResultType))
      .setMIFlags(Flags);
  for (unsigned I = 0, E = MI.getNumDefs(); I != E; ++I) {
    MachineOperand &MO = MI.getOperand(I);
    if (MO.getReg() == ResultRegister) {
      MO.setReg(NewReg);
      break;
    }
  }
}

static void ensureAssignTypeForTypeFolding(MachineFunction &MF,
                                           SPIRVGlobalRegistry *GR) {
  LLVM_DEBUG(dbgs() << "Entering ensureAssignTypeForTypeFolding for function "
                    << MF.getName() << "\n");
  MachineRegisterInfo &MRI = MF.getRegInfo();
  for (MachineBasicBlock &MBB : MF) {
    for (MachineInstr &MI : MBB) {
      if (!isTypeFoldingSupported(MI.getOpcode()))
        continue;

      LLVM_DEBUG(dbgs() << "Processing instruction: " << MI);

      Register ResultRegister = MI.defs().begin()->getReg();
      if (hasAssignType(ResultRegister, MRI)) {
        LLVM_DEBUG(dbgs() << "  Instruction already has ASSIGN_TYPE\n");
        continue;
      }

      SPIRVTypeInst ResultType = GR->getSPIRVTypeForVReg(ResultRegister);
      generateAssignType(MI, ResultRegister, ResultType, GR, MRI);
    }
  }
}

static bool runPostLegalizer(MachineFunction &MF) {
  // Initialize the type registry.
  const SPIRVSubtarget &ST = MF.getSubtarget<SPIRVSubtarget>();
  const SPIRVInstrInfo &TII = *ST.getInstrInfo();
  SPIRVGlobalRegistry *GR = ST.getSPIRVGlobalRegistry();
  GR->setCurrentFunc(MF);
  MachineRegisterInfo &MRI = MF.getRegInfo();
  // OpSwitch requires a scalar numeric selector and sizes its case literals
  // from the selector type. Without SPV_ALTERA_arbitrary_precision_integers,
  // a switch condition wider than 64 bits has been narrowed by the legalizer
  // to i64 pairs (a scalar merge or a vector), which cannot be represented
  // as a valid OpSwitch. Reject it with a usage error instead of emitting
  // invalid SPIR-V.
  if (!ST.canUseExtension(
          SPIRV::Extension::SPV_ALTERA_arbitrary_precision_integers)) {
    for (const MachineBasicBlock &MBB : MF)
      for (const MachineInstr &MI : MBB) {
        if (!isSpvIntrinsic(MI, Intrinsic::spv_switch))
          continue;
        const LLT SelTy = MRI.getType(MI.getOperand(1).getReg());
        if (!SelTy.isValid())
          continue;
        const bool Unrepresentable =
            SelTy.isVector() ||
            (SelTy.isScalar() && !SelTy.isPointer() &&
             SelTy.getScalarSizeInBits() > 64);
        if (Unrepresentable)
          reportFatalUsageError(
              "switch on integer types wider than 64 bits requires the "
              "following SPIR-V extension: "
              "SPV_ALTERA_arbitrary_precision_integers");
      }
  }
  // Scalar G_MERGE_VALUES can survive as legalization artifacts (e.g. when
  // narrowing i128 operations). SPIR-V has no generic merge instruction, so
  // decompose scalar merges into shifts and bitwise ops when the result type
  // is representable.
  for (MachineBasicBlock &MBB : MF) {
    for (MachineInstr &MI : make_early_inc_range(MBB)) {
      if (MI.getOpcode() != TargetOpcode::G_MERGE_VALUES)
        continue;
      if (MI.getNumDefs() != 1)
        continue;
      Register Dst = MI.getOperand(0).getReg();
      LLT DstTy = MRI.getType(Dst);
      if (!DstTy.isValid() || !DstTy.isScalar())
        continue;
      unsigned NumSrcs = MI.getNumOperands() - 1;
      if (NumSrcs == 0)
        continue;
      Register FirstSrc = MI.getOperand(1).getReg();
      LLT SrcTy = MRI.getType(FirstSrc);
      if (!SrcTy.isValid() || !SrcTy.isScalar())
        continue;
      unsigned SrcBits = SrcTy.getSizeInBits();
      unsigned DstBits = DstTy.getSizeInBits();
      if (DstBits == 0 || DstBits > 64 || SrcBits == 0)
        continue;
      MachineIRBuilder MIB(MI);
      Register Acc = MIB.buildZExtOrTrunc(DstTy, FirstSrc).getReg(0);
      for (unsigned I = 1; I < NumSrcs; ++I) {
        unsigned Offset = I * SrcBits;
        if (Offset >= DstBits)
          continue;
        Register Src = MI.getOperand(1 + I).getReg();
        Register Part = MIB.buildZExtOrTrunc(DstTy, Src).getReg(0);
        if (Offset != 0) {
          auto ShiftAmt = MIB.buildConstant(DstTy, Offset);
          Part = MIB.buildShl(DstTy, Part, ShiftAmt).getReg(0);
        }
        Acc = MIB.buildOr(DstTy, Acc, Part).getReg(0);
      }
      MRI.replaceRegWith(Dst, Acc);
      MI.eraseFromParent();
    }
  }

  // Scalar G_UNMERGE_VALUES with a scalar source are similarly artifacts.
  for (MachineBasicBlock &MBB : MF) {
    for (MachineInstr &MI : make_early_inc_range(MBB)) {
      if (MI.getOpcode() != TargetOpcode::G_UNMERGE_VALUES)
        continue;
      unsigned NumDefs = MI.getNumDefs();
      if (NumDefs == 0 || MI.getNumOperands() != NumDefs + 1)
        continue;
      Register Src = MI.getOperand(NumDefs).getReg();
      LLT SrcTy = MRI.getType(Src);
      if (!SrcTy.isValid() || !SrcTy.isScalar())
        continue;
      Register FirstDst = MI.getOperand(0).getReg();
      LLT DstTy = MRI.getType(FirstDst);
      if (!DstTy.isValid() || !DstTy.isScalar())
        continue;
      unsigned DstBits = DstTy.getSizeInBits();
      unsigned SrcBits = SrcTy.getSizeInBits();
      if (SrcBits == 0 || SrcBits > 64 || DstBits == 0)
        continue;
      MachineIRBuilder MIB(MI);
      for (unsigned I = 0; I < NumDefs; ++I) {
        Register Dst = MI.getOperand(I).getReg();
        Register Val;
        unsigned Offset = I * DstBits;
        if (Offset == 0) {
          Val = MIB.buildTrunc(DstTy, Src).getReg(0);
        } else if (Offset >= SrcBits) {
          Val = MIB.buildConstant(DstTy, 0).getReg(0);
        } else {
          auto ShiftAmt = MIB.buildConstant(SrcTy, Offset);
          auto Shifted = MIB.buildLShr(SrcTy, Src, ShiftAmt);
          Val = MIB.buildTrunc(DstTy, Shifted).getReg(0);
        }
        MRI.replaceRegWith(Dst, Val);
      }
      MI.eraseFromParent();
    }
  }

  registerSpirvTypeForNewInstructions(MF, GR);
  // Narrow shift amounts that were split into i128 merge artifacts back to the
  // value/result scalar width. Narrowing can turn an i128 amount into
  // G_MERGE_VALUES(lo, hi); SPIR-V shifts require a compatible scalar amount.
  for (MachineBasicBlock &MBB : MF) {
    for (MachineInstr &MI : make_early_inc_range(MBB)) {
      unsigned Opc = MI.getOpcode();
      if (Opc != TargetOpcode::G_SHL && Opc != TargetOpcode::G_LSHR &&
          Opc != TargetOpcode::G_ASHR)
        continue;
      if (MI.getNumOperands() < 3)
        continue;
      Register AmtReg = MI.getOperand(2).getReg();
      LLT AmtLLT = MRI.getType(AmtReg);
      LLT ValLLT = MRI.getType(MI.getOperand(1).getReg());
      if (!AmtLLT.isValid() || !AmtLLT.isScalar() || !ValLLT.isValid() ||
          !ValLLT.isScalar())
        continue;
      if (AmtLLT.getSizeInBits() <= ValLLT.getSizeInBits())
        continue;
      MachineInstr *AmtDef = MRI.getVRegDef(AmtReg);
      Register NewAmt;
      if (AmtDef && AmtDef->getOpcode() == TargetOpcode::G_MERGE_VALUES &&
          AmtDef->getNumOperands() >= 3) {
        NewAmt = AmtDef->getOperand(1).getReg();
      } else {
        MachineIRBuilder MIB(MI);
        auto Tr = MIB.buildTrunc(ValLLT, AmtReg);
        NewAmt = Tr.getReg(0);
      }
      MI.getOperand(2).setReg(NewAmt);
    }
  }

  // SPIR-V cannot represent i128 integer types without the
  // SPV_ALTERA_arbitrary_precision_integers extension. When that extension is
  // NOT enabled, replace i128 integer type definitions with <2 x i64> vectors
  // so values split into 64-bit halves remain representable. When the
  // extension IS enabled, keep the native OpTypeInt 128 (the extension path).
  bool RewriteI128To2xI64 = !ST.canUseExtension(
      SPIRV::Extension::SPV_ALTERA_arbitrary_precision_integers);
  if (RewriteI128To2xI64) {
    for (MachineBasicBlock &MBB : MF) {
      for (MachineInstr &MI : make_early_inc_range(MBB)) {
        if (MI.getOpcode() != SPIRV::OpTypeInt || MI.getNumOperands() < 2 ||
            !MI.getOperand(1).isImm() || MI.getOperand(1).getImm() != 128)
          continue;
        MachineIRBuilder MIB(MI);
        SPIRVTypeInst I64Ty = GR->getOrCreateSPIRVIntegerType(64, MIB);
        MI.setDesc(TII.get(SPIRV::OpTypeVector));
        // Keep def, replace remaining operands with component type and count.
        while (MI.getNumOperands() > 1)
          MI.removeOperand(MI.getNumOperands() - 1);
        MI.addOperand(MachineOperand::CreateReg(GR->getSPIRVTypeID(I64Ty),
                                                false));
        MI.addOperand(MachineOperand::CreateImm(2));
        // Keep SPIRVGlobalRegistry consistent with the rewritten instruction:
        // its type-cache record is stale now (the instruction hash changed)
        // and the SPIR-V->LLVM map still reports i128, so later lookups
        // (e.g. finalizeLowering's pointer validation) would resurrect an
        // OpTypeInt 128 that module analysis rejects without
        // SPV_ALTERA_arbitrary_precision_integers. Re-register the type under
        // <2 x i64> and refresh the pointee records of the pointer types that
        // referenced it, so ptr-to-<2 x i64> lookups find them instead of
        // creating duplicates.
        const Type *Vec2I64Ty = FixedVectorType::get(
            Type::getInt64Ty(MF.getFunction().getContext()), 2);
        GR->updateRewrittenType(&MI, Vec2I64Ty);
        Register RewrittenTyReg = MI.getOperand(0).getReg();
        for (MachineBasicBlock &OtherMBB : MF) {
          for (MachineInstr &PtrMI : OtherMBB) {
            if (PtrMI.getOpcode() == SPIRV::OpTypePointer &&
                PtrMI.getOperand(2).getReg() == RewrittenTyReg)
              GR->add(Vec2I64Ty,
                      storageClassToAddressSpace(static_cast<
                          SPIRV::StorageClass::StorageClass>(
                          PtrMI.getOperand(1).getImm())),
                      &PtrMI);
          }
        }
      }
    }
  }
  ensureAssignTypeForTypeFolding(MF, GR);

  // Late cleanup: decompose any remaining scalar merge/unmerge artifacts that
  // survived type assignment/folding (e.g. due to stale or missing LLTs earlier).
  auto getScalarBits = [&](Register R) -> unsigned {
    LLT Ty = MRI.getType(R);
    if (Ty.isValid() && Ty.isScalar())
      return Ty.getSizeInBits();
    if (SPIRVTypeInst SpvTy = GR->getSPIRVTypeForVReg(R)) {
      unsigned BW = GR->getScalarOrVectorBitWidth(SpvTy);
      if (BW)
        return BW;
    }
    return 0;
  };

  // Unrepresentable wide integer merges (e.g. i128 = merge of 2xi64) are
  // represented as <N x i64> vectors after i128 type legalization. Convert them
  // into vector construction so SPIR-V can select/represent them.
  for (MachineBasicBlock &MBB : MF) {
    for (MachineInstr &MI : make_early_inc_range(MBB)) {
      if (MI.getOpcode() != TargetOpcode::G_MERGE_VALUES || MI.getNumDefs() != 1)
        continue;
      Register Dst = MI.getOperand(0).getReg();
      unsigned NumSrcs = MI.getNumOperands() - 1;
      if (NumSrcs == 0)
        continue;
      unsigned DstBits = getScalarBits(Dst);
      unsigned SrcBits = getScalarBits(MI.getOperand(1).getReg());
      if (DstBits == 0 || SrcBits == 0) {
        if (NumSrcs == 2)
          DstBits = SrcBits = 64;
      }
      if (DstBits == 0 || DstBits <= 64 || SrcBits == 0 ||
          SrcBits * NumSrcs != DstBits)
        continue;

      SmallVector<Register, 4> SrcRegs;
      bool AllConst = true;
      for (unsigned I = 0; I < NumSrcs; ++I) {
        Register Src = MI.getOperand(1 + I).getReg();
        LLT STy = MRI.getType(Src);
        if (!STy.isValid() || !STy.isScalar())
          MRI.setType(Src, LLT::scalar(SrcBits));
        SrcRegs.push_back(Src);
        MachineInstr *SrcDef = MRI.getVRegDef(Src);
        if (!SrcDef) {
          AllConst = false;
          continue;
        }
        unsigned SOpc = SrcDef->getOpcode();
        bool IsConst = SOpc == TargetOpcode::G_CONSTANT ||
                       SOpc == TargetOpcode::G_FCONSTANT ||
                       SOpc == SPIRV::OpConstantI ||
                       SOpc == SPIRV::OpConstantF ||
                       SOpc == SPIRV::OpConstantTrue ||
                       SOpc == SPIRV::OpConstantFalse ||
                       SOpc == SPIRV::OpConstantNull ||
                       SOpc == SPIRV::OpConstantComposite ||
                       SOpc == SPIRV::OpSpecConstantComposite ||
                       SOpc == SPIRV::OpUndef;
        if (!IsConst && (SOpc == TargetOpcode::G_INTRINSIC ||
                         SOpc == TargetOpcode::G_INTRINSIC_W_SIDE_EFFECTS ||
                         SOpc == TargetOpcode::G_INTRINSIC_CONVERGENT ||
                         SOpc == TargetOpcode::G_INTRINSIC_CONVERGENT_W_SIDE_EFFECTS)) {
          auto ID = cast<GIntrinsic>(SrcDef)->getIntrinsicID();
          IsConst = (ID == Intrinsic::spv_const_composite ||
                     ID == Intrinsic::spv_track_constant ||
                     ID == Intrinsic::spv_undef);
        }
        if (!IsConst)
          AllConst = false;
      }
      bool AllUsesInComposite = !MRI.use_nodbg_empty(Dst);
      if (AllUsesInComposite) {
        for (MachineInstr &UseMI : MRI.use_nodbg_instructions(Dst)) {
          if (!isSpvIntrinsic(UseMI, Intrinsic::spv_const_composite)) {
            AllUsesInComposite = false;
            break;
          }
        }
      }
      if (!AllConst && !AllUsesInComposite)
        continue;
      LLT VecTy = LLT::fixed_vector(NumSrcs, SrcBits);
      MRI.setType(Dst, VecTy);
      MachineIRBuilder MIB(MI);
      SPIRVTypeInst ElemTy = GR->getOrCreateSPIRVIntegerType(SrcBits, MIB);
      SPIRVTypeInst SpvVecTy =
          GR->getOrCreateSPIRVVectorType(ElemTy, NumSrcs, MIB, false);
      GR->assignSPIRVTypeToVReg(SpvVecTy, Dst, MF);
      auto NewMI = MIB.buildInstr(TargetOpcode::G_INTRINSIC_W_SIDE_EFFECTS)
                       .addDef(Dst)
                       .addIntrinsicID(Intrinsic::spv_const_composite);
      for (Register Src : SrcRegs)
        NewMI.addUse(Src);
      MI.eraseFromParent();
    }
  }

  // A wide merge whose sources are all undefs is itself undef (e.g. the
  // narrowed poison switch condition built from two i64 implicit defs).
  // Collapse it in place so the def keeps its (vector-rewritten) SPIR-V type
  // and selects as OpUndef instead of the unselectable generic merge.
  for (MachineBasicBlock &MBB : MF) {
    for (MachineInstr &MI : make_early_inc_range(MBB)) {
      if (MI.getOpcode() != TargetOpcode::G_MERGE_VALUES ||
          MI.getNumDefs() != 1)
        continue;
      Register Dst = MI.getOperand(0).getReg();
      unsigned DstBits = getScalarBits(Dst);
      if (DstBits == 0 || DstBits <= 64)
        continue;
      bool AllUndef = true;
      for (unsigned I = 1, E = MI.getNumOperands(); I != E; ++I) {
        MachineInstr *SrcDef = MRI.getVRegDef(MI.getOperand(I).getReg());
        if (!SrcDef || SrcDef->getOpcode() != TargetOpcode::G_IMPLICIT_DEF) {
          AllUndef = false;
          break;
        }
      }
      if (!AllUndef)
        continue;
      // Collect the source undef defs before stripping the operands, then
      // convert in place; keep the def vreg and its SPIR-V type assignment.
      SmallSetVector<MachineInstr *, 4> SrcDefs;
      for (const MachineOperand &MO : MI.uses())
        SrcDefs.insert(MRI.getVRegDef(MO.getReg()));
      while (MI.getNumOperands() > 1)
        MI.removeOperand(MI.getNumOperands() - 1);
      MI.setDesc(TII.get(TargetOpcode::G_IMPLICIT_DEF));
      // Erase source undefs that are now dead. SrcDefs is deduplicated, so
      // each defining instruction is visited exactly once even when a source
      // vreg repeats.
      for (MachineInstr *SrcDef : SrcDefs) {
        if (MRI.use_empty(SrcDef->getOperand(0).getReg()))
          SrcDef->eraseFromParent();
      }
    }
  }

  for (MachineBasicBlock &MBB : MF) {
    for (MachineInstr &MI : make_early_inc_range(MBB)) {
      if (MI.getOpcode() == TargetOpcode::G_MERGE_VALUES) {
        if (MI.getNumDefs() != 1)
          continue;
        Register Dst = MI.getOperand(0).getReg();
        unsigned NumSrcs = MI.getNumOperands() - 1;
        if (NumSrcs == 0)
          continue;
        unsigned DstBits = getScalarBits(Dst);
        unsigned SrcBits = getScalarBits(MI.getOperand(1).getReg());
        if (DstBits == 0 || SrcBits == 0) {
          if (NumSrcs == 2)
            DstBits = SrcBits = 64;
        }
        if (DstBits == 0 || DstBits > 64 || SrcBits == 0) {
          if (MRI.use_nodbg_empty(Dst))
            MI.eraseFromParent();
          continue;
        }
        LLT DstTy = MRI.getType(Dst);
        if (!DstTy.isValid() || !DstTy.isScalar())
          DstTy = LLT::scalar(DstBits);
        MRI.setType(Dst, DstTy);
        // Ensure source types are set for builder.
        for (unsigned I = 0; I < NumSrcs; ++I) {
          Register Src = MI.getOperand(1 + I).getReg();
          LLT STy = MRI.getType(Src);
          if (!STy.isValid() || !STy.isScalar())
            MRI.setType(Src, LLT::scalar(SrcBits));
        }
        MachineIRBuilder MIB(MI);
        Register Acc = MIB.buildZExtOrTrunc(DstTy, MI.getOperand(1).getReg()).getReg(0);
        for (unsigned I = 1; I < NumSrcs; ++I) {
          unsigned Offset = I * SrcBits;
          if (Offset >= DstBits)
            continue;
          Register Src = MI.getOperand(1 + I).getReg();
          Register Part = MIB.buildZExtOrTrunc(DstTy, Src).getReg(0);
          if (Offset != 0) {
            auto ShiftAmt = MIB.buildConstant(DstTy, Offset);
            Part = MIB.buildShl(DstTy, Part, ShiftAmt).getReg(0);
          }
          Acc = MIB.buildOr(DstTy, Acc, Part).getReg(0);
        }
        MRI.replaceRegWith(Dst, Acc);
        MI.eraseFromParent();
      } else if (MI.getOpcode() == TargetOpcode::G_UNMERGE_VALUES) {
        unsigned NumDefs = MI.getNumDefs();
        if (NumDefs == 0 || MI.getNumOperands() != NumDefs + 1)
          continue;
        Register Src = MI.getOperand(NumDefs).getReg();
        LLT SrcLLT = MRI.getType(Src);
        if (SrcLLT.isValid() && SrcLLT.isVector())
          continue;
        unsigned SrcBits = getScalarBits(Src);
        unsigned DstBits = getScalarBits(MI.getOperand(0).getReg());
        if (SrcBits == 0 || DstBits == 0) {
          if (NumDefs == 2)
            SrcBits = DstBits = 64;
        }
        if (SrcBits == 0 || SrcBits > 64 || DstBits == 0)
          continue;
        LLT SrcTy = MRI.getType(Src);
        if (!SrcTy.isValid() || !SrcTy.isScalar())
          SrcTy = LLT::scalar(SrcBits);
        MRI.setType(Src, SrcTy);
        LLT DstTy = MRI.getType(MI.getOperand(0).getReg());
        if (!DstTy.isValid() || !DstTy.isScalar())
          DstTy = LLT::scalar(DstBits);
        MachineIRBuilder MIB(MI);
        for (unsigned I = 0; I < NumDefs; ++I) {
          Register D = MI.getOperand(I).getReg();
          if (!MRI.getType(D).isValid() || !MRI.getType(D).isScalar())
            MRI.setType(D, DstTy);
          Register Val;
          unsigned Offset = I * DstBits;
          if (Offset == 0) {
            Val = MIB.buildTrunc(DstTy, Src).getReg(0);
          } else if (Offset >= SrcBits) {
            Val = MIB.buildConstant(DstTy, 0).getReg(0);
          } else {
            auto ShiftAmt = MIB.buildConstant(SrcTy, Offset);
            auto Shifted = MIB.buildLShr(SrcTy, Src, ShiftAmt);
            Val = MIB.buildTrunc(DstTy, Shifted).getReg(0);
          }
          MRI.replaceRegWith(D, Val);
        }
        MI.eraseFromParent();
      }
    }
  }
  // Erase any remaining dead wide merge/unmerge artifacts that could not be
  // decomposed into representable SPIR-V operations.
  for (MachineBasicBlock &MBB : MF) {
    for (MachineInstr &MI : make_early_inc_range(MBB)) {
      if (MI.getOpcode() == TargetOpcode::G_MERGE_VALUES) {
        if (MI.getNumDefs() == 1 && MRI.use_nodbg_empty(MI.getOperand(0).getReg()))
          MI.eraseFromParent();
      } else if (MI.getOpcode() == TargetOpcode::G_UNMERGE_VALUES) {
        bool AllDead = true;
        for (unsigned I = 0, E = MI.getNumDefs(); I != E; ++I) {
          if (!MRI.use_nodbg_empty(MI.getOperand(I).getReg())) {
            AllDead = false;
            break;
          }
        }
        if (AllDead)
          MI.eraseFromParent();
      }
    }
  }
  registerSpirvTypeForNewInstructions(MF, GR);
  ensureAssignTypeForTypeFolding(MF, GR);

  // Ensure register classes are set for all typed virtual registers.
  for (MachineBasicBlock &MBB : MF) {
    for (MachineInstr &MI : MBB) {
      for (MachineOperand &MO : MI.operands()) {
        if (!MO.isReg())
          continue;
        Register R = MO.getReg();
        if (!R || !R.isVirtual() || MRI.getRegClassOrNull(R))
          continue;
        SPIRVTypeInst Ty = GR->getSPIRVTypeForVReg(R);
        if (!Ty)
          continue;
        if (const auto *RC = GR->getRegClass(Ty))
          MRI.setRegClass(R, RC);
      }
    }
  }

  return true;
}


INITIALIZE_PASS(SPIRVPostLegalizerLegacy, DEBUG_TYPE, "SPIRV post legalizer",
                false, false)

char SPIRVPostLegalizerLegacy::ID = 0;

FunctionPass *llvm::createSPIRVPostLegalizerLegacyPass() {
  return new SPIRVPostLegalizerLegacy();
}

bool SPIRVPostLegalizerLegacy::runOnMachineFunction(MachineFunction &MF) {
  return runPostLegalizer(MF);
}

PreservedAnalyses
SPIRVPostLegalizerPass::run(MachineFunction &MF,
                            MachineFunctionAnalysisManager &MFAM) {
  MFPropsModifier _(*this, MF);
  return runPostLegalizer(MF) ? getMachineFunctionPassPreservedAnalyses()
                              : PreservedAnalyses::all();
}
