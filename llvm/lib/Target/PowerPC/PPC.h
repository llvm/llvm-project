//===-- PPC.h - Top-level interface for PowerPC Target ----------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file contains the entry points for global functions defined in the LLVM
// PowerPC back-end.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_POWERPC_PPC_H
#define LLVM_LIB_TARGET_POWERPC_PPC_H

#include "llvm/CodeGen/MachineFunctionProperties.h"
#include "llvm/CodeGen/MachinePassManager.h"
#include "llvm/CodeGen/SelectionDAGISel.h"
#include "llvm/Support/CodeGen.h"

// GCC #defines PPC on Linux but we use it as our namespace name
#undef PPC

namespace llvm {
class PPCRegisterBankInfo;
class PPCSubtarget;
class PPCTargetMachine;
class PassRegistry;
class FunctionPass;
class InstructionSelector;
class MachineInstr;
class MachineOperand;
class AsmPrinter;
class MCInst;
class MCOperand;
class ModulePass;

#ifndef NDEBUG
class PPCCTRLoopsVerifyPass
    : public RequiredPassInfoMixin<PPCCTRLoopsVerifyPass> {
public:
  PreservedAnalyses run(MachineFunction &MF,
                        MachineFunctionAnalysisManager &MFAM);
};

FunctionPass *createPPCCTRLoopsVerifyLegacyPass();
#endif
  FunctionPass *createPPCLoopInstrFormPrepPass(PPCTargetMachine &TM);

  class PPCTOCRegDepsPass : public RequiredPassInfoMixin<PPCTOCRegDepsPass> {
  public:
    PreservedAnalyses run(MachineFunction &MF,
                          MachineFunctionAnalysisManager &MFAM);
  };

  FunctionPass *createPPCTOCRegDepsLegacyPass();

  class PPCEarlyReturnPass : public OptionalPassInfoMixin<PPCEarlyReturnPass> {
  public:
    PreservedAnalyses run(MachineFunction &MF,
                          MachineFunctionAnalysisManager &MFAM);
    MachineFunctionProperties getRequiredProperties() const {
      return MachineFunctionProperties().setNoVRegs();
    }
  };

  FunctionPass *createPPCEarlyReturnLegacyPass();

  class PPCVSXWACCCopyPass : public RequiredPassInfoMixin<PPCVSXWACCCopyPass> {
  public:
    PreservedAnalyses run(MachineFunction &MF,
                          MachineFunctionAnalysisManager &MFAM);
  };

  FunctionPass *createPPCVSXWACCCopyLegacyPass();
  FunctionPass *createPPCVSXFMAMutatePass();

  class PPCVSXSwapRemovalPass
      : public OptionalPassInfoMixin<PPCVSXSwapRemovalPass> {
  public:
    PreservedAnalyses run(MachineFunction &MF,
                          MachineFunctionAnalysisManager &MFAM);
  };

  FunctionPass *createPPCVSXSwapRemovalLegacyPass();
  FunctionPass *createPPCReduceCRLogicalsPass();
  FunctionPass *createPPCMIPeepholePass();

  class PPCBranchSelectorPass
      : public RequiredPassInfoMixin<PPCBranchSelectorPass> {
  public:
    PreservedAnalyses run(MachineFunction &MF,
                          MachineFunctionAnalysisManager &MFAM);
    MachineFunctionProperties getRequiredProperties() const {
      return MachineFunctionProperties().setNoVRegs();
    }
  };

  FunctionPass *createPPCBranchSelectorLegacyPass();
  FunctionPass *createPPCBranchCoalescingPass();

  class PPCISelDAGToDAGPass : public SelectionDAGISelPass {
  public:
    PPCISelDAGToDAGPass(PPCTargetMachine &TM, CodeGenOptLevel OptLevel);
  };

  FunctionPass *createPPCISelDagLegacyPass(PPCTargetMachine &TM,
                                           CodeGenOptLevel OL);

  class PPCTLSDynamicCallPass
      : public RequiredPassInfoMixin<PPCTLSDynamicCallPass> {
  public:
    PreservedAnalyses run(MachineFunction &MF,
                          MachineFunctionAnalysisManager &MFAM);
  };

  FunctionPass *createPPCTLSDynamicCallLegacyPass();

  class PPCBoolRetToIntPass
      : public OptionalPassInfoMixin<PPCBoolRetToIntPass> {
  public:
    PPCBoolRetToIntPass(const PPCTargetMachine &TM) : TM(TM) {}
    PreservedAnalyses run(Function &F, FunctionAnalysisManager &FAM);

  private:
    const PPCTargetMachine &TM;
  };

  FunctionPass *createPPCBoolRetToIntLegacyPass();
  FunctionPass *createPPCPreEmitPeepholePass();

  class PPCExpandAtomicPseudoPass
      : public RequiredPassInfoMixin<PPCExpandAtomicPseudoPass> {
  public:
    PreservedAnalyses run(MachineFunction &MF,
                          MachineFunctionAnalysisManager &MFAM);

    MachineFunctionProperties getRequiredProperties() const {
      return MachineFunctionProperties().setNoVRegs();
    }
  };

  FunctionPass *createPPCExpandAtomicPseudoLegacyPass();
  FunctionPass *createPPCCTRLoopsPass();

  class PPCPrepareIFuncsOnAIXPass
      : public RequiredPassInfoMixin<PPCPrepareIFuncsOnAIXPass> {
  public:
    PreservedAnalyses run(Module &M, ModuleAnalysisManager &MAM);
  };

  ModulePass *createPPCPrepareIFuncsOnAIXLegacyPass();
  void LowerPPCMachineInstrToMCInst(const MachineInstr *MI, MCInst &OutMI,
                                    AsmPrinter &AP);
  bool LowerPPCMachineOperandToMCOperand(unsigned MIOpcode,
                                         const MachineOperand &MO,
                                         MCOperand &OutMO, AsmPrinter &AP);

#ifndef NDEBUG
  void initializePPCCTRLoopsVerifyLegacyPass(PassRegistry &);
#endif
  void initializePPCLoopInstrFormPrepPass(PassRegistry&);
  void initializePPCTOCRegDepsLegacyPass(PassRegistry &);
  void initializePPCEarlyReturnLegacyPass(PassRegistry &);
  void initializePPCVSXWACCCopyLegacyPass(PassRegistry &);
  void initializePPCVSXFMAMutatePass(PassRegistry&);
  void initializePPCVSXSwapRemovalLegacyPass(PassRegistry &);
  void initializePPCReduceCRLogicalsPass(PassRegistry&);
  void initializePPCBranchSelectorLegacyPass(PassRegistry &);
  void initializePPCBranchCoalescingPass(PassRegistry&);
  void initializePPCBoolRetToIntLegacyPass(PassRegistry &);
  void initializePPCPreEmitPeepholePass(PassRegistry &);
  void initializePPCTLSDynamicCallLegacyPass(PassRegistry &);
  void initializePPCMIPeepholePass(PassRegistry&);
  void initializePPCExpandAtomicPseudoLegacyPass(PassRegistry &);
  void initializePPCCTRLoopsPass(PassRegistry &);
  void initializePPCDAGToDAGISelLegacyPass(PassRegistry &);
  void initializePPCPrepareIFuncsOnAIXLegacyPass(PassRegistry &);
  void initializePPCLinuxAsmPrinterPass(PassRegistry &);
  void initializePPCAIXAsmPrinterPass(PassRegistry &);

  extern char &PPCVSXFMAMutateID;

  class PPCLowerMASSVEntriesPass
      : public RequiredPassInfoMixin<PPCLowerMASSVEntriesPass> {
    const PPCTargetMachine &TM;

  public:
    PPCLowerMASSVEntriesPass(const PPCTargetMachine &TM) : TM(TM) {}
    PreservedAnalyses run(Module &M, ModuleAnalysisManager &MAM);
  };

  ModulePass *createPPCLowerMASSVEntriesLegacyPass();
  void initializePPCLowerMASSVEntriesLegacyPass(PassRegistry &);
  extern char &PPCLowerMASSVEntriesID;

  class PPCGenScalarMASSEntriesPass
      : public OptionalPassInfoMixin<PPCGenScalarMASSEntriesPass> {
  public:
    PreservedAnalyses run(Module &M, ModuleAnalysisManager &MAM);
  };

  ModulePass *createPPCGenScalarMASSEntriesLegacyPass();
  void initializePPCGenScalarMASSEntriesLegacyPass(PassRegistry &);
  extern char &PPCGenScalarMASSEntriesID;

  InstructionSelector *
  createPPCInstructionSelector(const PPCTargetMachine &, const PPCSubtarget &,
                               const PPCRegisterBankInfo &);

  /// The PowerPC ABI variant. PPC_ABI_AIX_EXTABI is the AIX extended Altivec
  /// ABI ("vec-extabi").
  enum PPCABI {
    PPC_ABI_UNKNOWN,
    PPC_ABI_ELFv1,
    PPC_ABI_ELFv2,
    PPC_ABI_AIX_EXTABI
  };

  namespace PPCII {

  /// Target Operand Flag enum.
  enum TOF {
    //===------------------------------------------------------------------===//
    // PPC Specific MachineOperand flags.
    MO_NO_FLAG,

    /// On PPC, the 12 bits are not enough for all target operand flags.
    /// Treat all PPC target flags as direct flags. To define new flag that is
    /// combination of other flags, add new enum entry instead of combining
    /// existing flags. See example MO_GOT_TPREL_PCREL_FLAG.

    /// On a symbol operand "FOO", this indicates that the reference is actually
    /// to "FOO@plt".  This is used for calls and jumps to external functions
    /// and for PIC calls on 32-bit ELF systems.
    MO_PLT,

    /// MO_PIC_FLAG - If this bit is set, the symbol reference is relative to
    /// the function's picbase, e.g. lo16(symbol-picbase).
    MO_PIC_FLAG,

    /// MO_PCREL_FLAG - If this bit is set, the symbol reference is relative to
    /// the current instruction address(pc), e.g., var@pcrel. Fixup is VK_PCREL.
    MO_PCREL_FLAG,

    /// MO_GOT_FLAG - If this bit is set the symbol reference is to be computed
    /// via the GOT. For example when combined with the MO_PCREL_FLAG it should
    /// produce the relocation @got@pcrel. Fixup is VK_GOT_PCREL.
    MO_GOT_FLAG,

    /// MO_PCREL_OPT_FLAG - If this bit is set the operand is part of a
    /// PC Relative linker optimization.
    MO_PCREL_OPT_FLAG,

    /// MO_TLSGD_FLAG - If this bit is set the symbol reference is relative to
    /// TLS General Dynamic model for Linux and the variable offset of TLS
    /// General Dynamic model for AIX.
    MO_TLSGD_FLAG,

    /// MO_TPREL_FLAG - If this bit is set, the symbol reference is relative to
    /// the thread pointer and the symbol can be used for the TLS Initial Exec
    /// and Local Exec models.
    MO_TPREL_FLAG,

    /// MO_TLSLDM_FLAG - on AIX the ML relocation type is only valid for a
    /// reference to a TOC symbol from the symbol itself, and right now its only
    /// user is the symbol "_$TLSML". The symbol name is used to decide that
    /// the R_TLSML relocation is expected.
    MO_TLSLDM_FLAG,

    /// MO_TLSLD_FLAG - If this bit is set the symbol reference is relative to
    /// TLS Local Dynamic model.
    MO_TLSLD_FLAG,

    /// MO_TLSGDM_FLAG - If this bit is set the symbol reference is relative
    /// to the region handle of TLS General Dynamic model for AIX.
    MO_TLSGDM_FLAG,

    /// MO_GOT_TLSGD_PCREL_FLAG - A combintaion of flags, if these bits are set
    /// they should produce the relocation @got@tlsgd@pcrel.
    /// Fix up is VK_GOT_TLSGD_PCREL
    /// MO_GOT_TLSGD_PCREL_FLAG = MO_PCREL_FLAG | MO_GOT_FLAG | MO_TLSGD_FLAG,
    MO_GOT_TLSGD_PCREL_FLAG,

    /// MO_GOT_TLSLD_PCREL_FLAG - A combintaion of flags, if these bits are set
    /// they should produce the relocation @got@tlsld@pcrel.
    /// Fix up is VK_GOT_TLSLD_PCREL
    /// MO_GOT_TLSLD_PCREL_FLAG = MO_PCREL_FLAG | MO_GOT_FLAG | MO_TLSLD_FLAG,
    MO_GOT_TLSLD_PCREL_FLAG,

    /// MO_GOT_TPREL_PCREL_FLAG - A combintaion of flags, if these bits are set
    /// they should produce the relocation @got@tprel@pcrel.
    /// Fix up is VK_GOT_TPREL_PCREL
    /// MO_GOT_TPREL_PCREL_FLAG = MO_GOT_FLAG | MO_TPREL_FLAG | MO_PCREL_FLAG,
    MO_GOT_TPREL_PCREL_FLAG,

    /// MO_LO, MO_HA - lo16(symbol) and ha16(symbol)
    MO_LO,
    MO_HA,

    MO_TPREL_LO,
    MO_TPREL_HA,

    /// These values identify relocations on immediates folded
    /// into memory operations.
    MO_DTPREL_LO,
    MO_TLSLD_LO,
    MO_TOC_LO,

    /// Symbol for VK_TLS fixup attached to an ADD instruction
    MO_TLS,

    /// MO_PIC_HA_FLAG = MO_PIC_FLAG | MO_HA
    MO_PIC_HA_FLAG,

    /// MO_PIC_LO_FLAG = MO_PIC_FLAG | MO_LO
    MO_PIC_LO_FLAG,

    /// MO_TPREL_PCREL_FLAG = MO_PCREL_FLAG | MO_TPREL_FLAG
    MO_TPREL_PCREL_FLAG,

    /// MO_TPREL_PCREL_FLAG = MO_PCREL_FLAG | MO_TLS
    MO_TLS_PCREL_FLAG,

    /// MO_GOT_PCREL_FLAG = MO_PCREL_FLAG | MO_GOT_FLAG
    MO_GOT_PCREL_FLAG,
  };
  } // end namespace PPCII

} // end namespace llvm;

#endif
