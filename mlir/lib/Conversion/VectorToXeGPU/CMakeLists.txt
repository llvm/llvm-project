add_mlir_conversion_library(MLIRVectorToXeGPU
  VectorToXeGPU.cpp

  ADDITIONAL_HEADER_DIRS
  ${MLIR_MAIN_INCLUDE_DIR}/mlir/Conversion/VectorToXeGPU

  DEPENDS
  MLIRConversionPassIncGen

  LINK_LIBS PUBLIC
  MLIRAffineDialect
  MLIRArithDialect
  MLIRMemRefDialect
  MLIRSCFDialect
  MLIRTransforms
  MLIRValueBoundsOpInterface
  MLIRVectorDialect
  MLIRVectorToGPU
  MLIRXeGPUDialect
  MLIRXeGPUUtils
  MLIRXeGPUuArch
  )
