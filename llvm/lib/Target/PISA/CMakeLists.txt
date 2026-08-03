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
  PISACacheCtrlMMRA.cpp
  PISACallLowering.cpp
  PISAISelLowering.cpp
  PISAInstrInfo.cpp
  PISAInstructionSelector.cpp
  PISALegalizerInfo.cpp
  PISAMCInstLower.cpp
  PISAMachineFunctionInfo.cpp
  PISAPostLegalizerCombiner.cpp
  PISAPreLegalizerCombiner.cpp
  PISARegManager.cpp
  PISARegisterBankInfo.cpp
  PISARegisterInfo.cpp
  PISASubtarget.cpp
  PISATargetMachine.cpp
  PISAUtils.cpp

  LINK_COMPONENTS
  Analysis
  AsmPrinter
  CodeGen
  CodeGenTypes
  Core
  Demangle
  GlobalISel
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

  ADD_TO_COMPONENT
  PISA
  )

add_subdirectory(MCTargetDesc)
add_subdirectory(TargetInfo)
