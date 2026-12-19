set(LLVM_LINK_COMPONENTS
  BinaryFormat
  Object
  Option
  Support)

set(LLVM_TARGET_DEFINITIONS Opts.td)
llvm_tablegen(Opts.inc -gen-opt-parser-defs)
add_public_tablegen_target(OffloadBinaryOptsTableGen)

add_llvm_tool(llvm-offload-binary
  llvm-offload-binary.cpp

  DEPENDS
  OffloadBinaryOptsTableGen
  intrinsics_gen
  GENERATE_DRIVER
  )
# Legacy binary name to be removed at a later release.
add_llvm_tool_symlink(clang-offload-packager llvm-offload-binary)
