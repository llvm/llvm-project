add_clang_unittest(ClangDependencyScanningTests
  DependencyScanningFilesystemTest.cpp
  InProcessModuleCacheTest.cpp
  CLANG_LIBS
  clangBasic
  clangDependencyScanning
  clangDriver
  clangFrontend # For TextDiagnosticPrinter.
  clangSerialization
  LINK_LIBS
  LLVMTestingSupport
  LLVM_COMPONENTS
  ${LLVM_TARGETS_TO_BUILD}
  Option
  Support
  )
