add_llvm_component_group(PISA)

set(LLVM_TARGET_DEFINITIONS PISA.td)

llvm_tablegen(PISAGenAsmWriter.inc -gen-asm-writer)
llvm_tablegen(PISAGenGlobalISel.inc -gen-global-isel
              -warn-on-skipped-patterns -gisel-extended-llt)
llvm_tablegen(PISAGenInstrInfo.inc -gen-instr-info)
llvm_tablegen(PISAGenMCCodeEmitter.inc -gen-emitter)
llvm_tablegen(PISAGenRegisterBank.inc -gen-register-bank)
llvm_tablegen(PISAGenRegisterInfo.inc -gen-register-info)
llvm_tablegen(PISAGenSubtargetInfo.inc -gen-subtarget)
llvm_tablegen(PISAGenSearchableTables.inc -gen-searchable-tables)

llvm_tablegen(PISAGenPreLegalizeGICombiner.inc -gen-global-isel-combiner
              -combiners="PISAPreLegalizerCombiner")
llvm_tablegen(PISAGenPostLegalizeGICombiner.inc -gen-global-isel-combiner
              -combiners="PISAPostLegalizerCombiner")

add_public_tablegen_target(PISACommonTableGen)

add_llvm_target(PISACodeGen
  PISAAsmPrinter.cpp
  PISACacheCtrlMMRA.cpp
  PISACacheHintSelector.cpp
  PISACallLowering.cpp
  PISACodeGenPassBuilder.cpp
  PISAConstProp.cpp
  PISAEmitIntrinsics.cpp
  PISAExpandIntrinsics.cpp
  PISAISelLowering.cpp
  PISAInsertLifetimeStart.cpp
  PISAInstrInfo.cpp
  PISAInstructionSelector.cpp
  PISAKernelByValArgsLowering.cpp
  PISALayout.cpp
  PISALegalizeCalls.cpp
  PISALegalizePredicates.cpp
  PISALegalizeSubregAccess.cpp
  PISALegalizerInfo.cpp
  PISAMCInstLower.cpp
  PISAMachineFunctionInfo.cpp
  PISAMarkConvergentNoMerge.cpp
  PISAOptimizeRedundantCopies.cpp
  PISAOptimizeSubregAccess.cpp
  PISAPostLegalizerCombiner.cpp
  PISAPreLegalizerCombiner.cpp
  PISAPropagateNullPointers.cpp
  PISARegManager.cpp
  PISARegisterBankInfo.cpp
  PISARegisterInfo.cpp
  PISAReplaceIntrinsics.cpp
  PISAScopeSelector.cpp
  PISASubtarget.cpp
  PISATargetMachine.cpp
  PISAUtils.cpp
  PISAVerifier.cpp

  LINK_COMPONENTS
  Analysis
  AsmPrinter
  BitReader
  CodeGen
  CodeGenTypes
  Core
  Demangle
  GlobalISel
  IPO
  Linker
  MC
  Passes
  Scalar
  SelectionDAG
  Support
  Target
  TargetParser
  TransformUtils
  PISADesc
  PISAInfo
  Vectorize

  ADD_TO_COMPONENT
  PISA
  )

add_subdirectory(MCTargetDesc)
add_subdirectory(TargetInfo)
