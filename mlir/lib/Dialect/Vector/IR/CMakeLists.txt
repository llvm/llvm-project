add_mlir_dialect_library(MLIRVectorDialect
  VectorOps.cpp
  ValueBoundsOpInterfaceImpl.cpp
  ScalableValueBoundsConstraintSet.cpp

  ADDITIONAL_HEADER_DIRS
  ${MLIR_MAIN_INCLUDE_DIR}/mlir/Dialect/Vector/IR

  DEPENDS
  MLIRVectorOpsIncGen
  MLIRVectorAttributesIncGen
  MLIRVectorIncGen

  LINK_LIBS
  PRIVATE
  "$<COMPILE_ONLY:MLIRBufferizationDialect>"
  "$<COMPILE_ONLY:MLIRConvertToLLVMInterface>"
  "$<COMPILE_ONLY:MLIRSubsetOpInterface>"
  "$<COMPILE_ONLY:MLIRTransformUtils>"
  PUBLIC
  # VectorOps.h.inc includes AlignmentAttrInterface.h.
  "$<COMPILE_ONLY:MLIRAlignmentAttrInterface>"
  MLIRAffineDialect
  MLIRArithDialect
  MLIRControlFlowInterfaces
  MLIRDataLayoutInterfaces
  MLIRDestinationStyleOpInterface
  MLIRDialectUtils
  MLIRIndexingMapOpInterface
  MLIRIR
  MLIRMaskableOpInterface
  MLIRMaskingOpInterface
  MLIRMemRefDialect
  MLIRMemRefUtils
  MLIRSideEffectInterfaces
  MLIRTensorDialect
  MLIRUBDialect
  MLIRValueBoundsOpInterface
  MLIRVectorInterfaces
  )
