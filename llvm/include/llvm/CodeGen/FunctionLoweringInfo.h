//===- FunctionLoweringInfo.h - Lower functions from LLVM IR ---*- C++ -*--===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This implements routines for translating functions from LLVM IR into
// Machine IR.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CODEGEN_FUNCTIONLOWERINGINFO_H
#define LLVM_CODEGEN_FUNCTIONLOWERINGINFO_H

#include "llvm/ADT/APInt.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/IndexedMap.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/CodeGen/ISDOpcodes.h"
#include "llvm/CodeGen/MachineBasicBlock.h"
#include "llvm/CodeGen/TargetRegisterInfo.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Type.h"
#include "llvm/IR/Value.h"
#include "llvm/Support/CodeGen.h"
#include "llvm/Support/KnownBits.h"
#include <cassert>
#include <optional>
#include <utility>
#include <vector>

namespace llvm {

class Argument;
class BasicBlock;
class BranchProbabilityInfo;
class Function;
class Instruction;
class MachineFunction;
class MachineInstr;
class MachineRegisterInfo;
class MVT;
class SDLoc;
class SDValue;
class SelectionDAG;
class TargetLowering;
struct EVT;

template <typename T> class GenericSSAContext;
using SSAContext = GenericSSAContext<Function>;
template <typename T> class GenericUniformityInfo;
using UniformityInfo = GenericUniformityInfo<SSAContext>;

// Map from the arguments and instructions of a function to virtual registers,
// indexed by argument number and Instruction::getNumber().
class ValueRegisterMap {
  static constexpr Register Absent = Register(~0u);
  SmallVector<Register, 0> Regs;
  const Function *F = nullptr;
  unsigned NumArgs = 0;
  unsigned Epoch = 0;

  unsigned index(const Value *V) const {
    if (auto *I = dyn_cast<Instruction>(V)) {
      unsigned Num = I->getNumber();
      assert(I->getFunction() == F && "instruction of another function");
      assert(F->getInstructionNumberEpoch() == Epoch &&
             "instructions renumbered after init");
      return NumArgs + Num;
    }
    if (auto *A = dyn_cast<Argument>(V)) {
      assert(A->getParent() == F && "argument of another function");
      return A->getArgNo();
    }
    return ~0u;
  }

public:
  LLVM_ABI void init(const Function &F);
  void clear() { Regs.clear(); }

  // Return the register of V, or null if V has no entry.
  const Register *find(const Value *V) const {
    unsigned I = index(V);
    return I < Regs.size() && Regs[I] != Absent ? &Regs[I] : nullptr;
  }
  bool count(const Value *V) const { return find(V); }

  // Return the entry of V, an argument or instruction, creating it as
  // Register() if absent.
  Register &operator[](const Value *V) {
    unsigned I = index(V);
    assert(I != ~0u && "not an argument or instruction");
    if (I >= Regs.size())
      Regs.resize(I + 1, Absent);
    Register &R = Regs[I];
    if (R == Absent)
      R = Register();
    return R;
  }
};

//===--------------------------------------------------------------------===//
/// FunctionLoweringInfo - This contains information that is global to a
/// function that is used when lowering a region of the function.
///
class FunctionLoweringInfo {
public:
  const Function *Fn;
  MachineFunction *MF;
  const TargetLowering *TLI;
  MachineRegisterInfo *RegInfo;
  BranchProbabilityInfo *BPI;
  const UniformityInfo *UA;
  /// CanLowerReturn - true iff the function's return value can be lowered to
  /// registers.
  bool CanLowerReturn;

  /// True if part of the CSRs will be handled via explicit copies.
  bool SplitCSR;

  /// DemoteRegister - if CanLowerReturn is false, DemoteRegister is a vreg
  /// allocated to hold a pointer to the hidden sret parameter.
  Register DemoteRegister;

  /// A mapping from LLVM basic block number to their machine block.
  SmallVector<MachineBasicBlock *> MBBMap;

  /// ValueMap - Since we emit code for the function a basic block at a time,
  /// we must remember which virtual registers hold the values for
  /// cross-basic-block values.
  ValueRegisterMap ValueMap;

  /// VirtReg2Value map is needed by the Divergence Analysis driven
  /// instruction selection. It is reverted ValueMap. It is computed
  /// in lazy style - on demand. It is used to get the Value corresponding
  /// to the live in virtual register and is called from the
  /// TargetLowerinInfo::isSDNodeSourceOfDivergence.
  DenseMap<Register, const Value*> VirtReg2Value;

  /// This method is called from TargetLowerinInfo::isSDNodeSourceOfDivergence
  /// to get the Value corresponding to the live-in virtual register.
  LLVM_ABI const Value *getValueFromVirtualReg(Register Vreg);

  /// Track virtual registers created for exception pointers.
  DenseMap<const Value *, Register> CatchPadExceptionPointers;

  /// A directly-lowered statepoint value (see willLowerDirectly): a leaf that
  /// can be rebuilt at a gc.relocate in another block.
  struct StatepointDirectLeaf {
    enum LeafKind { FrameIndex, Constant, Undef };
    LeafKind Kind;
    APInt IntValue;      // Constant: the integer value.
    int FrameIndexValue; // FrameIndex: the frame index.

    /// Capture the leaf \p V, which must be a directly-lowered value.
    LLVM_ABI explicit StatepointDirectLeaf(SDValue V);

    /// Rebuild the captured leaf as a fresh SDValue of type \p VT.
    LLVM_ABI SDValue rematerialize(SelectionDAG &DAG, const SDLoc &DL,
                                   EVT VT) const;
  };

  /// Helper object to track which of three possible relocation mechanisms are
  /// used for a particular value being relocated over a statepoint.
  struct StatepointRelocationRecord {
    enum RelocType {
      // Value did not need to be relocated and can be used directly.
      NoRelocate,
      // Value was spilled to stack and needs filled at the gc.relocate.
      Spill,
      // Value was lowered to tied def and gc.relocate should be replaced with
      // copy from vreg.
      VReg,
      // Value was lowered to tied def and gc.relocate should be replaced with
      // SDValue kept in StatepointLoweringInfo structure. This valid for local
      // relocates only.
      SDValueNode,
    } type = NoRelocate;
    // Payload contains either frame index of the stack slot in which the value
    // was spilled, or virtual register which contains the re-definition.
    union payload_t {
      payload_t() : FI(-1) {}
      int FI;
      Register Reg;
    } payload;

    // Set for a NoRelocate value whose gc.relocate is in another block; the
    // directly-lowered leaf is rebuilt at the gc.relocate.
    std::optional<StatepointDirectLeaf> RematLeaf;
  };

  /// Keep track of each value which was relocated and the strategy used to
  /// relocate that value.  This information is required when visiting
  /// gc.relocates which may appear in following blocks.
  using StatepointSpillMapTy =
    DenseMap<const Value *, StatepointRelocationRecord>;
  DenseMap<const Instruction *, StatepointSpillMapTy> StatepointRelocationMaps;

  /// StaticAllocaMap - Keep track of frame indices for fixed sized allocas in
  /// the entry block.  This allows the allocas to be efficiently referenced
  /// anywhere in the function.
  DenseMap<const AllocaInst*, int> StaticAllocaMap;

  /// ByValArgFrameIndexMap - Keep track of frame indices for byval arguments.
  DenseMap<const Argument*, int> ByValArgFrameIndexMap;

  /// ArgDbgValues - A list of DBG_VALUE instructions created during isel for
  /// function arguments that are inserted after scheduling is completed.
  SmallVector<MachineInstr*, 8> ArgDbgValues;

  /// Bitvector with a bit set if corresponding argument is described in
  /// ArgDbgValues. Using arg numbers according to Argument numbering.
  BitVector DescribedArgs;

  /// RegFixups - Registers which need to be replaced after isel is done.
  DenseMap<Register, Register> RegFixups;

  DenseSet<Register> RegsWithFixups;

  /// StatepointStackSlots - A list of temporary stack slots (frame indices)
  /// used to spill values at a statepoint.  We store them here to enable
  /// reuse of the same stack slots across different statepoints in different
  /// basic blocks.
  SmallVector<unsigned, 50> StatepointStackSlots;

  /// MBB - The current block.
  MachineBasicBlock *MBB;

  /// MBB - The current insert position inside the current block.
  MachineBasicBlock::iterator InsertPt;

  struct LiveOutInfo {
    unsigned NumSignBits : 31;
    unsigned IsValid : 1;
    KnownBits Known;

    LiveOutInfo() : NumSignBits(0), IsValid(true), Known(1) {}
  };

  /// Record the preferred extend type (ISD::SIGN_EXTEND or ISD::ZERO_EXTEND)
  /// for a value.
  DenseMap<const Value *, ISD::NodeType> PreferredExtendType;

  /// The set of basic blocks visited thus far by instruction selection. Indexed
  /// by basic block number.
  SmallVector<bool> VisitedBBs;

  /// PHINodesToUpdate - A list of phi instructions whose operand list will
  /// be updated after processing the current basic block.
  /// TODO: This isn't per-function state, it's per-basic-block state. But
  /// there's no other convenient place for it to live right now.
  std::vector<std::pair<MachineInstr*, Register>> PHINodesToUpdate;
  unsigned OrigNumPHINodesToUpdate;

  /// If the current MBB is a landing pad, the exception pointer and exception
  /// selector registers are copied into these virtual registers by
  /// SelectionDAGISel::PrepareEHLandingPad().
  Register ExceptionPointerVirtReg, ExceptionSelectorVirtReg;

  /// The exception model in effect, resolved once per function.
  ExceptionHandling ExceptionModel = ExceptionHandling::Default;

  /// The current call site index being processed, if any. 0 if none.
  unsigned CurCallSite = 0;

  /// Collection of dbg_declare instructions handled after argument
  /// lowering and before ISel proper.
  SmallPtrSet<const DbgVariableRecord *, 8> PreprocessedDVRDeclares;

  /// set - Initialize this FunctionLoweringInfo with the given Function
  /// and its associated MachineFunction.
  ///
  LLVM_ABI void set(const Function &Fn, MachineFunction &MF, SelectionDAG *DAG);

  /// clear - Clear out all the function-specific state. This returns this
  /// FunctionLoweringInfo to an empty state, ready to be used for a
  /// different function.
  LLVM_ABI void clear();

  /// isExportedInst - Return true if the specified value is an instruction
  /// exported from its block.
  bool isExportedInst(const Value *V) const {
    return ValueMap.count(V);
  }

  MachineBasicBlock *getMBB(const BasicBlock *BB) const {
    assert(BB->getNumber() < MBBMap.size() && "uninitialized MBBMap?");
    return MBBMap[BB->getNumber()];
  }

  LLVM_ABI Register CreateReg(MVT VT, bool isDivergent = false);

  LLVM_ABI Register CreateRegs(const Value *V);

  LLVM_ABI Register CreateRegs(Type *Ty, bool isDivergent = false);

  LLVM_ABI Register InitializeRegForValue(const Value *V);

  /// GetLiveOutRegInfo - Gets LiveOutInfo for a register, returning NULL if the
  /// register is a PHI destination and the PHI's LiveOutInfo is not valid.
  const LiveOutInfo *GetLiveOutRegInfo(Register Reg) {
    if (!LiveOutRegInfo.inBounds(Reg))
      return nullptr;

    const LiveOutInfo *LOI = &LiveOutRegInfo[Reg];
    if (!LOI->IsValid)
      return nullptr;

    return LOI;
  }

  /// GetLiveOutRegInfo - Gets LiveOutInfo for a register, returning NULL if the
  /// register is a PHI destination and the PHI's LiveOutInfo is not valid. If
  /// the register's LiveOutInfo is for a smaller bit width, it is extended to
  /// the larger bit width by zero extension. The bit width must be no smaller
  /// than the LiveOutInfo's existing bit width.
  LLVM_ABI const LiveOutInfo *GetLiveOutRegInfo(Register Reg,
                                                unsigned BitWidth);

  /// AddLiveOutRegInfo - Adds LiveOutInfo for a register.
  void AddLiveOutRegInfo(Register Reg, unsigned NumSignBits,
                         const KnownBits &Known) {
    // Only install this information if it tells us something.
    if (NumSignBits == 1 && Known.isUnknown())
      return;

    LiveOutRegInfo.grow(Reg);
    LiveOutInfo &LOI = LiveOutRegInfo[Reg];
    // Preserve known bits and sign bits captured before later DAG combines
    // when the bit width matches and there is no conflict.
    if (LOI.IsValid && LOI.Known.getBitWidth() == Known.getBitWidth() &&
        (LOI.NumSignBits > 1 || !LOI.Known.isUnknown())) {
      KnownBits Combined;
      Combined.Zero = LOI.Known.Zero | Known.Zero;
      Combined.One = LOI.Known.One | Known.One;
      if (!Combined.hasConflict()) {
        LOI.NumSignBits = std::max(LOI.NumSignBits, NumSignBits);
        LOI.Known = std::move(Combined);
        return;
      }
    }
    LOI.NumSignBits = NumSignBits;
    LOI.Known.One = Known.One;
    LOI.Known.Zero = Known.Zero;
  }

  /// ComputePHILiveOutRegInfo - Compute LiveOutInfo for a PHI's destination
  /// register based on the LiveOutInfo of its operands.
  LLVM_ABI void ComputePHILiveOutRegInfo(const PHINode *);

  /// InvalidatePHILiveOutRegInfo - Invalidates a PHI's LiveOutInfo, to be
  /// called when a block is visited before all of its predecessors.
  void InvalidatePHILiveOutRegInfo(const PHINode *PN) {
    // PHIs with no uses have no ValueMap entry.
    const Register *It = ValueMap.find(PN);
    if (!It)
      return;

    Register Reg = *It;
    if (Reg == 0)
      return;

    LiveOutRegInfo.grow(Reg);
    LiveOutRegInfo[Reg].IsValid = false;
  }

  /// setArgumentFrameIndex - Record frame index for the byval
  /// argument.
  LLVM_ABI void setArgumentFrameIndex(const Argument *A, int FI);

  /// getArgumentFrameIndex - Get frame index for the byval argument.
  LLVM_ABI int getArgumentFrameIndex(const Argument *A);

  LLVM_ABI Register getCatchPadExceptionPointerVReg(
      const Value *CPI, const TargetRegisterClass *RC);

  /// Set the call site currently being processed.
  void setCurrentCallSite(unsigned Site) { CurCallSite = Site; }

  /// Get the call site currently being processed, if any. Return zero if none.
  unsigned getCurrentCallSite() { return CurCallSite; }

private:
  /// LiveOutRegInfo - Information about live out vregs.
  IndexedMap<LiveOutInfo, VirtReg2IndexFunctor> LiveOutRegInfo;
};

} // end namespace llvm

#endif // LLVM_CODEGEN_FUNCTIONLOWERINGINFO_H
