set(LLVM_LINK_COMPONENTS
  Analysis
  AsmParser
  Core
  Support
  UBAwareInterpreter
  )

include_directories(${LLVM_MAIN_SRC_DIR}/tools/llubi)

add_llvm_unittest(LlubiTests
  AnalysisVerifierTest.cpp
  ${LLVM_MAIN_SRC_DIR}/tools/llubi/AnalysisVerifier.cpp
  )

add_dependencies(LlubiTests intrinsics_gen)
