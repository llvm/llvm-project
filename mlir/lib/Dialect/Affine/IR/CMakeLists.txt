add_mlir_dialect_library(MLIRAffineDialect
  AffineMemoryOpInterfaces.cpp
  AffineOps.cpp
  AffineValueMap.cpp
  InferIntDivisibilityOpInterfaceImpl.cpp
  InferIntRangeInterfaceImpls.cpp
  MemorySlot.cpp
  ValueBoundsOpInterfaceImpl.cpp

  ADDITIONAL_HEADER_DIRS
  ${MLIR_MAIN_INCLUDE_DIR}/mlir/Dialect/Affine

  DEPENDS
  MLIRAffineMemoryOpInterfacesIncGen
  MLIRAffineOpsIncGen

  LINK_LIBS
  PRIVATE
  "$<COMPILE_ONLY:MLIRTransformUtils>"
  PUBLIC
  # AffineOps.h.inc includes AlignmentAttrInterface.h.
  "$<COMPILE_ONLY:MLIRAlignmentAttrInterface>"
  MLIRArithDialect
  MLIRDialectUtils
  MLIRIR
  MLIRInferIntDivisibilityOpInterface
  MLIRInferIntRangeInterface
  MLIRInferTypeOpInterface
  MLIRLoopLikeInterface
  MLIRMemRefDialect
  MLIRMemorySlotUtils
  MLIRShapedOpInterfaces
  MLIRSideEffectInterfaces
  MLIRUBDialect
  MLIRValueBoundsOpInterface
  )
