include_directories(${LLVM_MAIN_SRC_DIR}/../mlir/include)
include_directories(${LLVM_BINARY_DIR}/tools/mlir/include)

if(CLANG_INCLUDE_TESTS)
  set(cir_opt_test_libs
    CIRTestAnalysis
    MLIROpenACCTestPasses
    )
endif()

add_clang_tool(cir-opt
  cir-opt.cpp
)

if(CLANG_INCLUDE_TESTS)
  target_compile_definitions(cir-opt PRIVATE CLANG_INCLUDE_TESTS)
endif()

target_link_libraries(cir-opt
  PRIVATE
  ${cir_opt_test_libs}
  CIRRegisterAllDialects
  clangCIR
  clangCIRLoweringDirectToLLVM
  MLIRAnalysis
  MLIRCIR
  MLIRCIRTransforms
  MLIRCIROffloadOpt
  MLIRDialect
  MLIRGPUDialect
  MLIRIR
  MLIRLLVMDialect
  MLIRMemRefDialect
  MLIROpenACCTransforms
  MLIROpenMPTransforms
  MLIROptLib
  MLIRParser
  MLIRPass
  MLIRReconcileUnrealizedCasts
  MLIRSideEffectInterfaces
  MLIRTransforms
  MLIRTransformUtils
)
