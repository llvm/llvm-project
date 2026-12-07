//===- AMDGPUMemoryUtils.h - Memory related helper functions -*- C++ -*----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_AMDGPU_UTILS_AMDGPUMEMORYUTILS_H
#define LLVM_LIB_TARGET_AMDGPU_UTILS_AMDGPUMEMORYUTILS_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/BitmaskEnum.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/CodeGen/MachineMemOperand.h"
#include "llvm/IR/DebugLoc.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/GlobalVariable.h"
#include "llvm/IR/Metadata.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/AMDGPUAddrSpace.h"
#include <optional>

namespace llvm {

struct Align;
class AAResults;
class DataLayout;
class GlobalVariable;
class Instruction;
struct KnownBits;
class LoadInst;
class MachineFunction;
class MemoryDef;
class MemorySSA;
class MMRAMetadata;
class Value;
class Function;
class CallGraph;
class Module;
class TargetExtType;

namespace AMDGPU {

static constexpr unsigned NamedBarrierTypeSizeInBytes = 1;

using FunctionVariableMap = MapVector<Function *, DenseSet<GlobalVariable *>>;
using VariableFunctionMap = DenseMap<GlobalVariable *, DenseSet<Function *>>;

Align getAlign(const DataLayout &DL, const GlobalVariable *GV);

// Get the synthetic aperture number for the given address space, or None (0)
// if the address space does not have one.
unsigned getSyntheticApertureNumber(unsigned AS);

// Copy metadata onto a load widened to read a superset of Source's bytes. Only
// value-independent metadata is copied; metadata describing the loaded value
// (!range, !noundef, !nofpclass, !tbaa, ...) is dropped.
void copyMetadataForWidenedLoad(LoadInst &Dest, const LoadInst &Source);

// The memory operand, with flags \p Flags, of a dword access that an 8- or
// 16-bit access makes in the VGPR address space. It names no IR value: the
// dword can be larger than the object the value points to, which alias analysis
// takes to mean the access cannot alias that object.
MachineMemOperand *getVGPRDwordMemOperand(MachineFunction &MF,
                                          MachineMemOperand::Flags Flags);

// How a VGPR address space access of \p Bits bits in memory at \p Alignment is
// lowered. A register is named by its dword index, the address >> 2, so only
// whole dwords at dword alignment are accessed as they are.
enum class VGPRAccessKind {
  // A naturally aligned 8- or 16-bit access, which reads its dword and, for a
  // store, writes it back.
  SubDword,
  // A type that is not a whole number of bytes, accessed as its store size.
  NotWholeBytes,
  // Whole dwords at dword alignment.
  WholeDwords,
  // Anything else, which is split into accesses of the other kinds.
  Split,
};
VGPRAccessKind getVGPRAccessKind(uint64_t Bits, Align Alignment);

// The width of the parts of a VGPR address space access of \p Bits bits at
// \p Alignment that is neither a naturally aligned 8- or 16-bit one nor whole
// dwords at dword alignment, when it is split: whole dwords if it is
// dword-aligned and wider than a dword, otherwise a half or a byte, as its
// alignment and width allow.
unsigned getVGPRSplitPartSize(unsigned Bits, Align Alignment);

// The byte offset in its dword of an 8- or 16-bit VGPR address space access
// with memory operand \p MMO, if it is known: the offset of the memory operand
// if its base is dword-aligned, otherwise what the alignment of the access and
// \p LowAddressBits, the known low two bits of the address, give.
std::optional<unsigned> getVGPRDwordByteOffset(const MachineMemOperand &MMO,
                                               KnownBits LowAddressBits);

// If GV is a named-barrier return its type. Otherwise return nullptr.
TargetExtType *isNamedBarrier(const GlobalVariable &GV);

/// \returns how many named barriers are declared by \p GV.
unsigned getNumNamedBarriersDeclared(const DataLayout &DL,
                                     const GlobalVariable &GV);

bool isDynamicLDS(const GlobalVariable &GV);
bool isLDSVariableToLower(const GlobalVariable &GV);

struct GVUsesInfoTy {
  FunctionVariableMap DirectAccess;
  FunctionVariableMap IndirectAccess;
};

/// Iterates over all GlobalVariables in \p M, and whenever \p Filter returns
/// true, replace all constant users of the GV with instructions.
bool eliminateGVConstantExprUsesFromAllInstructions(
    Module &M, function_ref<bool(const GlobalVariable &)> Filter);

/// Finds uses of Global Variables on a per-function basis.
/// \param CG \p M Call Graph
/// \param M Module
/// \param Filter Function that returns true for GVs that need to be considered.
/// \param Kernels[out] Maps kernels to global variables used by that kernel.
/// \param Functions[out] Maps functions to global variables used by that
/// function.
void getUsesOfGVByFunction(const CallGraph &CG, Module &M,
                           function_ref<bool(const GlobalVariable &)> Filter,
                           FunctionVariableMap &Kernels,
                           FunctionVariableMap &Functions);

/// Collects all uses of Global Variables in \p M using
/// \ref getUsesOfGVByFunction.
/// \param CG \p M Call Graph
/// \param M Module
/// \param Filter Filter for \ref getUsesOfGVByFunction - only GVs for which the
/// filter returns true will be considered.
/// \returns Uses of GVs that were found within each function, sorted by
/// direct and indirect accesses.
GVUsesInfoTy
getTransitiveUsesOfGV(const CallGraph &CG, Module &M,
                      function_ref<bool(const GlobalVariable &)> Filter);

/// Collects all uses of LDS Global Variables in \p M using
/// \ref getUsesOfGVByFunction, with \ref isLDSVariableToLower as the filter.
/// \param CG \p M Call Graph
/// \param M Module
/// \returns Uses of LDS GVs that need lowering that were found within each
/// function, sorted by direct and indirect accesses.
GVUsesInfoTy getTransitiveUsesOfLDSForLowering(const CallGraph &CG, Module &M);

/// Strip FnAttr attribute from any functions where we may have
/// introduced its use.
void removeFnAttrFromReachable(CallGraph &CG, Function *KernelRoot,
                               ArrayRef<StringRef> FnAttrs);

/// Given a \p Def clobbering a load from \p Ptr according to the MSSA check
/// if this is actually a memory update or an artificial clobber to facilitate
/// ordering constraints.
bool isReallyAClobber(const Value *Ptr, MemoryDef *Def, AAResults *AA);

/// Check is a \p Load is clobbered in its function.
bool isClobberedInFunction(const LoadInst *Load, MemorySSA *MSSA,
                           AAResults *AA);

/// The distinct address spaces supported by the AMDGPU target for
/// atomic memory operation. Can be ORed together.
enum class SIAtomicAddrSpace {
  NONE = 0u,
  GLOBAL = 1u << 0,
  LDS = 1u << 1,
  SCRATCH = 1u << 2,
  GDS = 1u << 3,
  OTHER = 1u << 4,

  /// The address spaces that can be accessed by a FLAT instruction.
  FLAT = GLOBAL | LDS | SCRATCH,

  /// The address spaces that support atomic instructions.
  ATOMIC = GLOBAL | LDS | SCRATCH | GDS,

  /// All address spaces.
  ALL = GLOBAL | LDS | SCRATCH | GDS | OTHER,

  LLVM_MARK_AS_BITMASK_ENUM(/* LargestFlag = */ ALL)
};

/// \return Return a bit set of the address spaces accessed by \p AS.
SIAtomicAddrSpace toSIAtomicAddrSpace(unsigned AS);

/// Reads \p I's MMRAs to parse the "amdgpu-synchronize-as" MMRA.
/// If this tag isn't present, or if it has no meaningful values, returns
/// \p ATOMIC, otherwise returns the address spaces specified by the MD.
/// Does not diagnose unexpected MMRA tag suffixes.
SIAtomicAddrSpace getSynchronizeAddrSpace(const Instruction &I);

/// Parses the values for the "amdgpu-synchronize-as" MMRA.
/// If this tag isn't present, or if it has no meaningful values, returns
/// \p ATOMIC, otherwise returns the address spaces specified by the MD.
/// If \p DiagFn is non-null, unexpected suffixes for the MMRA tag are reported
/// as warnings to \p DiagFn's context, located at \p DL.
SIAtomicAddrSpace getSynchronizeAddrSpace(const MMRAMetadata &MMRA,
                                          const Function *DiagFn = nullptr,
                                          const DebugLoc &DL = {});

/// Convert \p GV, an LDS-like variable (such as a named barrier), to an
/// external declaration so that the linker can allocate it. A declaration
/// cannot be in a comdat, so this also removes \p GV from its comdat.
inline void externalizeLDSGlobalForObjectLinking(GlobalVariable &GV) {
  assert(GV.getAddressSpace() == AMDGPUAS::LOCAL_ADDRESS ||
         GV.getAddressSpace() == AMDGPUAS::BARRIER);
  GV.setInitializer(nullptr);
  GV.setLinkage(GlobalValue::ExternalLinkage);
  GV.setComdat(nullptr);
}

/// Record in the amdgpu.lds.uses metadata that \p F uses the LDS variable
/// \p GV.
inline void recordLDSUseForObjectLinking(Function &F, GlobalVariable &GV) {
  assert(F.getParent() == GV.getParent());
  NamedMDNode *LDSMD =
      F.getParent()->getOrInsertNamedMetadata("amdgpu.lds.uses");
  LDSMD->addOperand(MDNode::get(
      F.getContext(), {ValueAsMetadata::get(&F), ValueAsMetadata::get(&GV)}));
}

} // end namespace AMDGPU

} // end namespace llvm

#endif // LLVM_LIB_TARGET_AMDGPU_UTILS_AMDGPUMEMORYUTILS_H
