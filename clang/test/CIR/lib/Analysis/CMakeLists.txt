add_clang_library(CIRTestAnalysis
  TestCIRAliasAnalysis.cpp
  TestCIRFunctionExitAnalysis.cpp
  TestCIRPointsToAnalysis.cpp
  TestCIRUseAfterMoveAnalysis.cpp

  LINK_LIBS PUBLIC
  MLIRCIRAnalysis
  MLIRCIR
  MLIRIR
  MLIRAnalysisBase
  MLIRPass
  MLIRTestAliasAnalysis
)

target_include_directories(CIRTestAnalysis
  PRIVATE
  ${LLVM_MAIN_SRC_DIR}/..
)
