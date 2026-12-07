//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file declares the PISA target machine.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_PISA_PISATARGETMACHINE_H
#define LLVM_LIB_TARGET_PISA_PISATARGETMACHINE_H

#include "PISASubtarget.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/CodeGen/CodeGenTargetMachineImpl.h"
#include "llvm/Support/PISAAddrSpace.h"
#include <memory>
#include <optional>

namespace llvm {
class PISATargetMachine : public CodeGenTargetMachineImpl {
  std::unique_ptr<TargetLoweringObjectFile> TLOF;
  PISASubtarget Subtarget;
  mutable StringMap<std::unique_ptr<PISASubtarget>> SubtargetMap;

public:
  PISATargetMachine(const Target &T, const Triple &TT, StringRef CPU,
                    StringRef FS, const TargetOptions &Options,
                    std::optional<Reloc::Model> RM,
                    std::optional<CodeModel::Model> CM, CodeGenOptLevel OL,
                    bool JIT);

  const PISASubtarget *getSubtargetImpl(const Function &F) const override;
  // DO NOT IMPLEMENT: subtargets are per-function entities based on the
  // target-specific attributes of each function.
  const PISASubtarget *getSubtargetImpl() const = delete;

  TargetTransformInfo getTargetTransformInfo(const Function &F) const override;

  TargetPassConfig *createPassConfig(PassManagerBase &PM) override;
  bool usesPhysRegsForValues() const override { return false; }

  TargetLoweringObjectFile *getObjFileLowering() const override {
    return TLOF.get();
  }

  MachineFunctionInfo *
  createMachineFunctionInfo(BumpPtrAllocator &Allocator, const Function &F,
                            const TargetSubtargetInfo *STI) const override;

  static int64_t getNullPointerValue(unsigned AS) {
    return (AS == (unsigned)PISAAS::AddressSpace::PRIVATE ||
            AS == (unsigned)PISAAS::AddressSpace::SHARED)
               ? -1
               : 0;
  }

  bool isNoopAddrSpaceCast(const DataLayout &, unsigned SrcAS,
                           unsigned DstAS) const override {
    bool Sas = (SrcAS == (unsigned)PISAAS::AddressSpace::GLOBAL) ||
               (SrcAS == (unsigned)PISAAS::AddressSpace::CONSTANT) ||
               (SrcAS == (unsigned)PISAAS::AddressSpace::GENERIC);
    bool Das = (DstAS == (unsigned)PISAAS::AddressSpace::GLOBAL) ||
               (DstAS == (unsigned)PISAAS::AddressSpace::CONSTANT) ||
               (DstAS == (unsigned)PISAAS::AddressSpace::GENERIC);
    return Sas && Das;
  }

  unsigned getAssumedAddrSpace(const Value *V) const override;

  std::pair<const Value *, unsigned>
  getPredicatedAddrSpace(const Value *V) const override;

  void registerPassBuilderCallbacks(PassBuilder &PB) override;

  Error buildCodeGenPipeline(ModulePassManager &MPM, ModuleAnalysisManager &MAM,
                             raw_pwrite_stream &Out, raw_pwrite_stream *DwoOut,
                             CodeGenFileType FileType,
                             const CGPassBuilderOption &Opt, MCContext &Ctx,
                             PassInstrumentationCallbacks *PIC) override;

  bool shouldDefaultToNewPM() const override { return true; }
};
} // namespace llvm

#endif // LLVM_LIB_TARGET_PISA_PISATARGETMACHINE_H
