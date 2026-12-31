foreach(t ${LLVM_TARGETS_TO_BUILD})
  if(IS_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/${t})
    add_subdirectory(${t})
  endif()
endforeach()

set(LLVM_LINK_COMPONENTS
  ${LLVM_TARGETS_TO_BUILD}
  BinaryFormat
  DebugInfoDWARF
  MC
  MCDisassembler
  Object
  Support
  TargetParser
  )

add_llvm_unittest(MCTests
  Disassembler.cpp
  DwarfDebugFrameCIE.cpp
  DwarfLineTables.cpp
  DwarfLineTableHeaders.cpp
  DXContainerWriterTest.cpp
  MCContextTest.cpp
  MCInstPrinter.cpp
  MCPseudoProbeTest.cpp
  StringTableBuilderTest.cpp
  TargetRegistry.cpp
  MCDisassemblerTest.cpp
  WODRoundTripTest.cpp
  )

