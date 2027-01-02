# Exclude tests from libMLIR.so
add_flang_library(FIRTestAnalysis
  TestAliasAnalysis.cpp

  LINK_LIBS
  FIRDialect
  FIRBuilder
  FIRSupport
  FIRTransforms
  FIRAnalysis
  MLIRTestAnalysis

  MLIR_LIBS
  MLIRFuncDialect
  MLIRLLVMDialect
  MLIRAnalysisBase
  )

target_include_directories(FIRTestAnalysis
  PRIVATE
  ${MLIR_MAIN_SRC_DIR}/..
  )
