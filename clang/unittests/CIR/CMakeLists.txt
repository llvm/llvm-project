include_directories(SYSTEM ${CLANG_CIR_MLIR_INCLUDE_DIRS})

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
