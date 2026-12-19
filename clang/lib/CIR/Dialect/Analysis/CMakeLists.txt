add_clang_library(MLIRCIRAnalysis
  CIRAliasAnalysis.cpp
  CIRBasicAliasAnalysis.cpp
  CIRBlockAddressAnalysis.cpp
  CIRConstantFolding.cpp
  CIRFunctionExitAnalysis.cpp
  CIRPointsToAnalysis.cpp

  LINK_LIBS PUBLIC
  MLIRCIR
  MLIRIR
  MLIRAnalysisBase
  MLIRControlFlowInterfaces
  MLIRPass
  MLIRSideEffectInterfaces
)
