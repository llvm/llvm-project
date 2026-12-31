add_llvm_component_library(LLVMDsymutil
  BinaryHolder.cpp
  CFBundle.cpp
  DebugMap.cpp
  Dsymutil.cpp
  DwarfLinkerForBinary.cpp
  MachODebugMapParser.cpp
  MachOUtils.cpp
  PseudoProbeLinker.cpp
  RelocationMap.cpp
  SwiftModule.cpp

  DEPENDS
  intrinsics_gen

  LINK_COMPONENTS
  AsmPrinter
  BitReader
  BitStreamReader
  CodeGen
  CodeGenTypes
  DWARFLinker
  DWARFLinkerClassic
  DWARFLinkerParallel
  DebugInfoDWARF
  DebugInfoDWARFLowLevel
  MC
  Object
  Remarks
  Support
  Target
  TargetParser

  LINK_LIBS
  ${LLVM_PTHREAD_LIB}
  )

if(APPLE)
  target_link_libraries(LLVMDsymutil PRIVATE "-framework CoreFoundation")
endif()
