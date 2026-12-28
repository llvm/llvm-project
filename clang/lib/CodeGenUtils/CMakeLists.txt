set(LLVM_LINK_COMPONENTS
  CodeGen
  Core
  Demangle
  Support
  TargetParser
  )

add_clang_library(clangCodeGenUtils
  BackendDiagnosticHandler.cpp
  CallUtils.cpp
  ClassUtils.cpp
  EHPersonality.cpp
  ExprUtils.cpp
  FunctionUtils.cpp
  ItaniumCXXABIUtils.cpp
  LoopAttributes.cpp
  ModuleUtils.cpp
  RecordLayoutUtils.cpp
  StmtUtils.cpp
  TBAAUtils.cpp
  TargetUtils.cpp

  LINK_LIBS
  clangAST
  clangBasic
  )
