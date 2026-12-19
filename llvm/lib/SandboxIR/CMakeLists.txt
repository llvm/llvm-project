set(LLVM_TABLEGEN_PROJECT LLVM_HEADERS)
set(LLVM_TARGET_DEFINITIONS SandboxIROptions.td)
llvm_tablegen(SandboxIROptions.inc -gen-opt-parser-defs)
add_public_tablegen_target(SandboxIROptionsTableGen)

add_llvm_component_library(LLVMSandboxIR
  Argument.cpp
  BasicBlock.cpp
  Constant.cpp
  Context.cpp
  Function.cpp
  Instruction.cpp
  Module.cpp
  Pass.cpp
  PassManager.cpp
  Region.cpp
  SandboxIROptions.cpp
  Tracker.cpp
  Type.cpp
  User.cpp
  Use.cpp
  Value.cpp

  ADDITIONAL_HEADER_DIRS
  ${LLVM_MAIN_INCLUDE_DIR}/llvm/Transforms/SandboxIR

  DEPENDS
  SandboxIROptionsTableGen

  LINK_COMPONENTS
  Core
  Option
  Support
  Analysis
  )

