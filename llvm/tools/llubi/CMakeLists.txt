set(LLVM_LINK_COMPONENTS
  Analysis
  Core
  IRPrinter
  IRReader
  Support
  UBAwareInterpreter
  )

add_llvm_tool(llubi
  llubi.cpp
  AnalysisVerifier.cpp

  DEPENDS
  intrinsics_gen
  )
