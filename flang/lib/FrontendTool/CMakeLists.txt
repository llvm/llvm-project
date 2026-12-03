add_flang_library(flangFrontendTool
  ExecuteCompilerInvocation.cpp

  LINK_LIBS
  flangFrontend
  flangPasses

  LINK_COMPONENTS
  Option
  Plugins
  Support

  MLIR_LIBS
  MLIRPass

  CLANG_LIBS
  clangBasic
  clangOptions
  clangDriver
)
