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

# Keep the deprecated name only for the standalone tool.
get_property(LLVM_DRIVER_TOOLS GLOBAL PROPERTY LLVM_DRIVER_TOOLS)
if(NOT "llvm-offload-binary" IN_LIST LLVM_DRIVER_TOOLS)
  add_llvm_tool_symlink(clang-offload-packager llvm-offload-binary)
endif()
