add_flang_library(FIROpenMPSupport
  FIROpenMPAttributes.cpp
  FIROpenMPOpsInterfaces.cpp
  RegisterOpenMPExtensions.cpp

  LINK_LIBS
  FIRBuilder
  FIRDialect

  MLIR_LIBS
  MLIROpenMPDialect
)
