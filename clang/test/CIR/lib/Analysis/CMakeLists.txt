add_clang_library(CIRTestAnalysis
  TestCIRAliasAnalysis.cpp
  TestCIRFunctionExitAnalysis.cpp
  TestCIRPointsToAnalysis.cpp
  TestKernelBindings.cpp

  LINK_LIBS PUBLIC
  MLIRCIRAnalysis
  MLIRCIR
  MLIRCIROffloadOpt
  MLIRIR
  MLIRAnalysisBase
  MLIRPass
  MLIRTestAliasAnalysis
)

target_include_directories(CIRTestAnalysis
  PRIVATE
  ${LLVM_MAIN_SRC_DIR}/..
)
