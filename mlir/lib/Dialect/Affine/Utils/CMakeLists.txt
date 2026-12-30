add_mlir_dialect_library(MLIRAffineUtils
  LoopUtils.cpp
  Utils.cpp
  ViewLikeInterfaceUtils.cpp

  ADDITIONAL_HEADER_DIRS
  ${MLIR_MAIN_INCLUDE_DIR}/mlir/Dialect/Affine

  LINK_LIBS PUBLIC
  MLIRAffineDialect
  MLIRAffineAnalysis
  MLIRAnalysisBase
  MLIRArithUtils
  MLIRFuncDialect
  MLIRMemRefDialect
  MLIRTransformUtils
  MLIRViewLikeInterface
  )
