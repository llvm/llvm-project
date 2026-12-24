add_mlir_dialect_library(MLIRXeGPUTransforms
  XeGPUArrayLengthOptimization.cpp
  XeGPUBlocking.cpp
  XeGPUContiguityAnalysis.cpp
  XeGPUSgToLaneDistribute.cpp
  XeGPUUnroll.cpp
  XeGPUWgToSgDistribute.cpp
  XeGPUPropagateLayout.cpp
  XeGPUVectorLinearize.cpp
  XeGPUPeepHoleOptimizer.cpp
  XeGPUInsertPrefetch.cpp
  XeGPULayoutImpl.cpp

  ADDITIONAL_HEADER_DIRS
  ${MLIR_MAIN_INCLUDE_DIR}/mlir/Dialect/XeGPU

  DEPENDS
  MLIRXeGPUPassIncGen

  LINK_LIBS PUBLIC
  MLIRAnalysisDataFlow
  MLIRAffineUtils
  MLIRIR
  MLIRIndexDialect
  MLIRMemRefDialect
  MLIRXeGPUDialect
  MLIRPass
  MLIRTransforms
  MLIRGPUDialect
  MLIRXeGPUUtils
  MLIRXeGPUuArch
  MLIRGPUUtils
  MLIRVectorTransforms
)
