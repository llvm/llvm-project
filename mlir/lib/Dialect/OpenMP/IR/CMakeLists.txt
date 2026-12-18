add_mlir_dialect_library(MLIROpenMPDialect
  OpenMPDialect.cpp

  ADDITIONAL_HEADER_DIRS
  ${MLIR_MAIN_INCLUDE_DIR}/mlir/Dialect/OpenMP

  DEPENDS
  omp_gen
  MLIROpenMPOpsIncGen
  MLIROpenMPOpsInterfacesIncGen
  MLIROpenMPTypeInterfacesIncGen

  LINK_COMPONENTS
  TargetParser

  LINK_LIBS
  PRIVATE
  "$<COMPILE_ONLY:MLIRConvertToLLVMInterface>"
  PUBLIC
  MLIRIR
  MLIRLLVMDialect
  MLIRFuncDialect
  MLIRLoopLikeInterface
  MLIROpenACCMPCommon
  )
