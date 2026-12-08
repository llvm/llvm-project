# Hexagon relocations are applied by the self-contained HexagonUtils library.
set(rtdyld_target_components)
if ("Hexagon" IN_LIST LLVM_TARGETS_TO_BUILD)
  list(APPEND rtdyld_target_components HexagonUtils)
endif()

add_llvm_component_library(LLVMRuntimeDyld
  JITSymbol.cpp
  RTDyldMemoryManager.cpp
  RuntimeDyld.cpp
  RuntimeDyldChecker.cpp
  RuntimeDyldCOFF.cpp
  RuntimeDyldELF.cpp
  RuntimeDyldMachO.cpp
  Targets/RuntimeDyldELFMips.cpp

  DEPENDS
  intrinsics_gen


  LINK_COMPONENTS
  Core
  MC
  Object
  Support
  TargetParser
  ${rtdyld_target_components}
  )

if ("Hexagon" IN_LIST LLVM_TARGETS_TO_BUILD)
  target_compile_definitions(LLVMRuntimeDyld PRIVATE HEXAGON_TARGET_ENABLED)
endif()
