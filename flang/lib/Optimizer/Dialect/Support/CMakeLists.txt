add_flang_library(FIRDialectSupport
  KindMapping.cpp
  FIRContext.cpp

  LINK_COMPONENTS
  TargetParser

  MLIR_LIBS
  MLIRLLVMDialect
)
