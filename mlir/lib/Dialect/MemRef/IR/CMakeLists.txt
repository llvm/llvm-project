add_mlir_dialect_library(MLIRMemRefDialect
  MemRefDialect.cpp
  MemoryAccessOpInterfaces.cpp
  MemorySlotInterfacesImpl.cpp
  MemRefOps.cpp
  ValueBoundsOpInterfaceImpl.cpp

  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/inlude/mlir/Dialect/MemRef/IR

  DEPENDS
  MLIRMemRefOpsIncGen
  MLIRMemoryAccessOpInterfacesIncGen

  LINK_LIBS
  PRIVATE
  "$<COMPILE_ONLY:MLIRBufferizationDialect>"
  "$<COMPILE_ONLY:MLIRConvertToEmitC>"
  "$<COMPILE_ONLY:MLIRConvertToLLVMInterface>"
  "$<COMPILE_ONLY:MLIRRuntimeVerifiableOpInterface>"
  PUBLIC
  # MemRefOps.h.inc includes AlignmentAttrInterface.h.
  "$<COMPILE_ONLY:MLIRAlignmentAttrInterface>"
  MLIRArithDialect
  MLIRArithUtils
  MLIRControlFlowInterfaces
  MLIRDialect
  MLIRDialectUtils
  MLIRInferIntRangeCommon
  MLIRInferIntRangeInterface
  MLIRInferStridedMetadataInterface
  MLIRInferTypeOpInterface
  MLIRIR
  MLIRMemOpInterfaces
  MLIRMemorySlotInterfaces
  MLIRShapedOpInterfaces
  MLIRSideEffectInterfaces
  MLIRUBDialect
  MLIRValueBoundsOpInterface
  MLIRViewLikeInterface
)
