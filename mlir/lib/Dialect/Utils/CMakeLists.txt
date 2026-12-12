add_mlir_library(MLIRDialectUtils
  IndexingUtils.cpp
  ReshapeOpsUtils.cpp
  StructuredOpsUtils.cpp
  StaticValueUtils.cpp
  VerificationUtils.cpp

  DEPENDS
  MLIRDialectUtilsIncGen

  LINK_LIBS PUBLIC
  # ReshapeOpsUtils.h includes Arith.h.
  "$<COMPILE_ONLY:MLIRArithDialect>"
  MLIRIR
)
