add_llvm_component_library(LLVMNVPTXDesc
  NVPTXInstPrinter.cpp
  NVPTXMCAsmInfo.cpp
  NVPTXMCTargetDesc.cpp
  NVPTXTargetStreamer.cpp

  LINK_COMPONENTS
  Core
  MC
  NVPTXInfo
  Support
  TargetParser

  ADD_TO_COMPONENT
  NVPTX

  DEPENDS
  llvm_enums_gen
  )
