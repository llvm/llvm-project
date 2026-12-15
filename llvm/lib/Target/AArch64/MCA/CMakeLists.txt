add_llvm_component_library(LLVMAArch64TargetMCA
  AArch64CustomBehaviour.cpp

  LINK_COMPONENTS
  AArch64Desc
  AArch64Info
  CodeGenTypes
  MC
  MCA
  MCParser
  Support
  TargetParser

  ADD_TO_COMPONENT
  AArch64
  )
