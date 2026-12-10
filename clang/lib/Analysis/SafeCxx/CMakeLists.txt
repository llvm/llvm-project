add_clang_library(clangAnalysisSafeCxx
  MIR.cpp
  MIRBuilder.cpp

  LINK_LIBS
  clangAST
  clangAnalysis
  clangBasic
  )
