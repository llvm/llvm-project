# Keep CUF attributes as a separate library as FIR and HLFIR depend on it. 
add_flang_library(CUFAttrs
  CUFAttr.cpp

  DEPENDS
  CUFAttrsIncGen
  # CUFAttr.cpp includes CUFDialect.h, which includes the generated
  # CUFDialect.h.inc. Order on the generator rather than linking CUFDialect,
  # which depends on CUFAttrs and would create a library cycle.
  CUFOpsIncGen

  LINK_COMPONENTS
  AsmParser
  AsmPrinter
  Remarks

  MLIR_LIBS
  MLIRTargetLLVMIRExport
)
