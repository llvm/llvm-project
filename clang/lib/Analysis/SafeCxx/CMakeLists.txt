add_clang_library(clangAnalysisSafeCxx
  InitAnalysis.cpp
  MIR.cpp
  MIRBuilder.cpp

  LINK_LIBS
  clangAST
  clangAnalysis
  clangBasic
  )
