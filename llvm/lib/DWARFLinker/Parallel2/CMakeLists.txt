add_llvm_component_library(LLVMDWARFLinkerParallel2
  DWARFLinker.cpp

  ADDITIONAL_HEADER_DIRS
  ${LLVM_MAIN_INCLUDE_DIR}/llvm/DWARFLinker/Parallel2

  DEPENDS
  intrinsics_gen

  LINK_COMPONENTS
  DWARFLinker
  DebugInfoDWARF
  Support
  )
