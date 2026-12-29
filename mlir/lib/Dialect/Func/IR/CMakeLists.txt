add_mlir_dialect_library(MLIRFuncDialect
  FuncOps.cpp

  ADDITIONAL_HEADER_DIRS
  ${MLIR_MAIN_INCLUDE_DIR}/mlir/Dialect/Func

  DEPENDS
  MLIRFuncOpsIncGen

  LINK_LIBS
  PRIVATE
  "$<COMPILE_ONLY:MLIRBufferizationDialect>"
  "$<COMPILE_ONLY:MLIRConvertToEmitC>"
  "$<COMPILE_ONLY:MLIRConvertToLLVMInterface>"
  "$<COMPILE_ONLY:MLIRTransformUtils>"
  PUBLIC
  MLIRCallInterfaces
  MLIRControlFlowInterfaces
  MLIRDLTIDialect
  MLIRFunctionInterfaces
  MLIRInferTypeOpInterface
  MLIRIR
  MLIRSideEffectInterfaces
  )
