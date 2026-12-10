add_clang_library(clangAnalysisSafeCxx
  BorrowCheck.cpp
  InitAnalysis.cpp
  MIR.cpp
  MIRBuilder.cpp
  RegionInference.cpp

  LINK_LIBS
  clangAST
  clangAnalysis
  clangBasic
  )
