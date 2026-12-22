set(LLVM_OPTIONAL_SOURCES
  ArithOps.cpp
  ArithDialect.cpp
  InferIntDivisibilityOpInterfaceImpl.cpp
  InferIntRangeInterfaceImpls.cpp
  ValueBoundsOpInterfaceImpl.cpp
  )

set(LLVM_TARGET_DEFINITIONS ArithCanonicalization.td)
mlir_tablegen(ArithCanonicalization.inc -gen-rewriters)
add_public_tablegen_target(MLIRArithCanonicalizationIncGen)

add_mlir_dialect_library(MLIRArithDialect
  ArithOps.cpp
  ArithDialect.cpp
  InferIntDivisibilityOpInterfaceImpl.cpp
  InferIntRangeInterfaceImpls.cpp

  ADDITIONAL_HEADER_DIRS
  ${MLIR_MAIN_INCLUDE_DIR}/mlir/Dialect/Arith

  DEPENDS
  MLIRArithOpsIncGen
  MLIRArithOpsInterfacesIncGen

  LINK_LIBS
  PRIVATE
  "$<COMPILE_ONLY:MLIRBufferizationDialect>"
  "$<COMPILE_ONLY:MLIRConvertToEmitC>"
  "$<COMPILE_ONLY:MLIRConvertToLLVMInterface>"
  "$<COMPILE_ONLY:MLIRDestinationStyleOpInterface>"
  "$<COMPILE_ONLY:MLIRTransformUtils>"
  "$<COMPILE_ONLY:MLIRValueBoundsOpInterface>"
  PUBLIC
  # ArithOps.h.inc includes ControlFlowInterfaces.h.
  "$<COMPILE_ONLY:MLIRControlFlowInterfaces>"
  # ArithOps.h.inc includes VectorInterfaces.h.
  "$<COMPILE_ONLY:MLIRVectorInterfaces>"
  MLIRCastInterfaces
  MLIRDialect
  MLIRInferIntDivisibilityOpInterface
  MLIRInferIntRangeCommon
  MLIRInferIntRangeInterface
  MLIRInferTypeOpInterface
  MLIRIR
  MLIRSideEffectInterfaces
  MLIRUBDialect
  )

add_mlir_dialect_library(MLIRArithValueBoundsOpInterfaceImpl
  ValueBoundsOpInterfaceImpl.cpp

  ADDITIONAL_HEADER_DIRS
  ${MLIR_MAIN_INCLUDE_DIR}/mlir/Dialect/Arith

  LINK_LIBS PUBLIC
  MLIRArithDialect
  MLIRIR
  MLIRValueBoundsOpInterface
  )
