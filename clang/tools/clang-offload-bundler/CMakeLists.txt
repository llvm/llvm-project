set(LLVM_LINK_COMPONENTS
  BinaryFormat
  Object
  Option
  Support
  TargetParser
  )

set(LLVM_TARGET_DEFINITIONS Opts.td)
llvm_tablegen(Opts.inc -gen-opt-parser-defs)
add_public_tablegen_target(ClangOffloadBundlerOptsTableGen)

add_clang_tool(clang-offload-bundler
  ClangOffloadBundler.cpp

  DEPENDS
  ClangOffloadBundlerOptsTableGen
  intrinsics_gen
  GENERATE_DRIVER
  )

set(CLANG_OFFLOAD_BUNDLER_LIB_DEPS
  clangBasic
  clangDriver
  )

clang_target_link_libraries(clang-offload-bundler
  PRIVATE
  ${CLANG_OFFLOAD_BUNDLER_LIB_DEPS}
  )
