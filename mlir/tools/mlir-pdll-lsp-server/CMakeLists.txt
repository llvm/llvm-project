set(LIBS
  MLIRPdllLspServerLib
  )

add_mlir_tool(mlir-pdll-lsp-server
  mlir-pdll-lsp-server.cpp

  # PDLL doesn't link against the dylib, so none of its dependants may do so.
  DISABLE_LLVM_LINK_LLVM_DYLIB

  DEPENDS
  ${LIBS}
  )

target_link_libraries(mlir-pdll-lsp-server PRIVATE ${LIBS})
llvm_update_compile_flags(mlir-pdll-lsp-server)

mlir_check_all_link_libraries(mlir-pdll-lsp-server)
