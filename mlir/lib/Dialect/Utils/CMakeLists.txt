add_mlir_library(MLIRDialectUtils
  IndexingUtils.cpp
  ReshapeOpsUtils.cpp
  ScaledContractionUtils.cpp
  StructuredOpsUtils.cpp
  StaticValueUtils.cpp
  VerificationUtils.cpp

  DEPENDS
  MLIRDialectUtilsIncGen
  MLIRArithOpsIncGen
  MLIRIndexingMapOpInterfaceIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRIndexingMapOpInterface
)
