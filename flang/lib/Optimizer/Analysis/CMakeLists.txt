add_flang_library(FIRAnalysis
  AliasAnalysis.cpp
  ArraySectionAnalyzer.cpp
  TBAAForest.cpp

  LINK_LIBS
  CUFDialect
  FIRDialect
  FIRSupport
  HLFIRDialect

  MLIR_LIBS
  MLIRAnalysisBase
  MLIRFuncDialect
  MLIRLLVMDialect
  MLIRMathTransforms
  MLIROpenACCDialect
  MLIROpenACCUtils
  MLIROpenMPDialect
)
