add_flang_library(FIRTestOpenACCInterfaces
  TestOpenACCInterfaces.cpp
  TestOpenACCSupport.cpp

  LINK_LIBS
  HLFIRDialect
  FIRDialect
  FIROpenACCAnalysis
  FIROpenACCSupport
  FIRSupport

  MLIR_LIBS
  MLIRDLTIDialect
  MLIRIR
  MLIROpenACCAnalysis
  MLIROpenACCDialect
  MLIROpenACCUtils
  MLIRPass
  MLIRSupport
)
