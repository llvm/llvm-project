add_flang_library(FIROpenACCAnalysis
  FIROpenACCSupportAnalysis.cpp

  LINK_LIBS
  CUFAttrs
  CUFDialect
  FIRAnalysis
  FIRCodeGen
  FIRDialect
  FIROpenACCSupport
  HLFIRDialect

  MLIR_LIBS
  MLIROpenACCDialect
  MLIROpenACCUtils
)

