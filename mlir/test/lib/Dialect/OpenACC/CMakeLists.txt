add_mlir_library(MLIROpenACCTestPasses
  TestOpenACC.cpp
  TestPointerLikeTypeInterface.cpp
  TestRecipePopulate.cpp
  TestOpenACCSupport.cpp
  TestACCAllocationEscapeAnalysis.cpp
  
  EXCLUDE_FROM_LIBMLIR
)
mlir_target_link_libraries(MLIROpenACCTestPasses PUBLIC
  MLIRIR
  MLIRArithDialect
  MLIRFuncDialect
  MLIRMemRefDialect
  MLIROpenACCDialect
  MLIROpenACCAnalysis
  MLIRPass
  MLIRSupport
)

