# Main API shared library.
add_mlir_upstream_c_api_library(MLIRCAPIIR
  AffineExpr.cpp
  AffineMap.cpp
  BuiltinAttributes.cpp
  BuiltinTypes.cpp
  Diagnostics.cpp
  DialectHandle.cpp
  Dominance.cpp
  ExtensibleDialect.cpp
  IntegerSet.cpp
  IR.cpp
  Pass.cpp
  Remarks.cpp
  Support.cpp

  LINK_LIBS
  PRIVATE
  MLIRInferTypeOpInterface
  PUBLIC
  MLIRBytecodeWriter
  MLIRIR
  MLIRParser
  MLIRRemarkStreamer
  MLIRSupport
  MLIRPass
)
