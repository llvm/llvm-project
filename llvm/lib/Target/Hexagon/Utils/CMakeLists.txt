add_llvm_component_library(LLVMHexagonUtils
  HexagonFindMask.cpp

  LINK_COMPONENTS
  Support

  ADD_TO_COMPONENT
  Hexagon
  )
