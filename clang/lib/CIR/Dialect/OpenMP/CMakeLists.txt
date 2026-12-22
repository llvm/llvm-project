add_clang_library(CIROpenMPSupport
  RegisterOpenMPExtensions.cpp

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRCIR
  MLIROpenMPDialect
  )
