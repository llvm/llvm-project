add_mlir_dialect_library(MLIROpenACCUtils
  OpenACCUtils.cpp
  OpenACCUtilsCG.cpp
  OpenACCParallelNest.cpp
  OpenACCLaunchPlan.cpp
  OpenACCParallelPlan.cpp
  OpenACCUtilsGPU.cpp
  OpenACCUtilsLoop.cpp
  OpenACCUtilsPrivatization.cpp
  OpenACCUtilsReduction.cpp
  OpenACCUtilsTiling.cpp
  OpenACCUtilsType.cpp
  OpenACCRuntimeUtils.cpp

  ADDITIONAL_HEADER_DIRS
  ${MLIR_MAIN_INCLUDE_DIR}/mlir/Dialect/OpenACC

  LINK_LIBS PUBLIC
  MLIRAnalysis
  MLIRArithDialect
  MLIRArithUtils
  MLIRCallInterfaces
  MLIRComplexDialect
  MLIRDataLayoutInterfaces
  MLIRFunctionInterfaces
  MLIRGPUDialect
  MLIRLLVMDialect
  MLIRMemRefDialect
  MLIROpenACCDialect
  MLIRIR
  MLIRSCFDialect
  MLIRSCFUtils
  MLIRSideEffectInterfaces
  MLIRSupport
  MLIRTransformUtils
  MLIRViewLikeInterface
)
