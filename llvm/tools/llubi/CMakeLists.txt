set(LLVM_LINK_COMPONENTS
  Analysis
  Core
  IRPrinter
  IRReader
  Support
  )

add_llvm_tool(llubi
  llubi.cpp
  AnalysisVerifier.cpp

  DEPENDS
  intrinsics_gen
  )

target_link_libraries(llubi PRIVATE LLVMUBAwareInterpreter)
