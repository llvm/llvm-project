set(MLIR_INCLUDE_DIR ${LLVM_MAIN_SRC_DIR}/../mlir/include )
set(MLIR_TABLEGEN_OUTPUT_DIR ${LLVM_BINARY_DIR}/tools/mlir/include)
include_directories(SYSTEM ${MLIR_INCLUDE_DIR})
include_directories(${MLIR_TABLEGEN_OUTPUT_DIR})

add_distinct_clang_unittest(CIRUnitTests
  CallOpTest.cpp
  CIRDiagnosticHandlerTest.cpp
  ControlFlowTest.cpp
  EnumAttrBytecodeTest.cpp
  FenvOpTest.cpp
  GetFloatingPointTypeTest.cpp
  IntTypeABIAlignTest.cpp
  PointerLikeTest.cpp
  RecordBytecodeTest.cpp
  RecordMemberKindTest.cpp
  RecordTypeMetadataTest.cpp
  RecordTypeVerifyTest.cpp
  UnionTypeSizeTest.cpp
  VectorTypeABIAlignTest.cpp
  LLVM_COMPONENTS
  Core

  LINK_LIBS
  clangBasic
  clangCIRFrontendAction
  MLIRCIR
  CIROpenACCSupport
  MLIRBytecodeReader
  MLIRBytecodeWriter
  MLIRIR
  MLIROpenACCDialect
  MLIRParser
  )
