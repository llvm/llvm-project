set(LLVM_LINK_COMPONENTS Support)
add_mlir_tool(vector-eqsat vector-eqsat.cpp)
target_link_libraries(vector-eqsat PRIVATE
  MLIRArithDialect
  MLIRFuncDialect
  MLIRIR
  MLIROptLib
  MLIRPass
  MLIRVectorDialect
)
llvm_update_compile_flags(vector-eqsat)
mlir_check_all_link_libraries(vector-eqsat)
