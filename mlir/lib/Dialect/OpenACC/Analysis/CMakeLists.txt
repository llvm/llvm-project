add_mlir_dialect_library(MLIROpenACCAnalysis
  ACCAllocationEscapeAnalysis.cpp
  OpenACCSupport.cpp

  ADDITIONAL_HEADER_DIRS
  ${MLIR_MAIN_INCLUDE_DIR}/mlir/Dialect/OpenACC

  LINK_LIBS PUBLIC
  MLIRAnalysis
  MLIRCallInterfaces
  MLIRGPUDialect
  MLIRIR
  MLIRMemRefDialect
  MLIROpenACCDialect
  MLIROpenACCUtils
  MLIRSideEffectInterfaces
  MLIRSupport
)

