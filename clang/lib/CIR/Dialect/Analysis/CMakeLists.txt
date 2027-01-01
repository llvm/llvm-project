add_clang_library(MLIRCIRAnalysis
  CIRAliasAnalysis.cpp
  CIRBasicAliasAnalysis.cpp
  CIRConstantFolding.cpp
  CIRFunctionExitAnalysis.cpp
  CIRPointsToAnalysis.cpp
  CIRUseAfterMoveAnalysis.cpp

  LINK_LIBS PUBLIC
  MLIRCIR
  MLIRIR
  MLIRAnalysisBase
  MLIRControlFlowInterfaces
  MLIRSideEffectInterfaces
)
