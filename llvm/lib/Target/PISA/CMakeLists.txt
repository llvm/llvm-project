add_llvm_component_group(PISA)

set(LLVM_TARGET_DEFINITIONS PISA.td)

llvm_tablegen(PISAGenAsmWriter.inc -gen-asm-writer)
llvm_tablegen(PISAGenInstrInfo.inc -gen-instr-info)
llvm_tablegen(PISAGenMCCodeEmitter.inc -gen-emitter)
llvm_tablegen(PISAGenRegisterInfo.inc -gen-register-info)
llvm_tablegen(PISAGenSubtargetInfo.inc -gen-subtarget)
llvm_tablegen(PISAGenSearchableTables.inc -gen-searchable-tables)

add_public_tablegen_target(PISACommonTableGen)

add_llvm_target(PISACodeGen
  PISACacheCtrlMMRA.cpp
  PISAInstrInfo.cpp
  PISAMCInstLower.cpp
  PISARegManager.cpp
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
