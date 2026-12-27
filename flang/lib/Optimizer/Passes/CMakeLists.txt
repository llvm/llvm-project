add_flang_library(flangPasses
  CommandLineOpts.cpp
  Pipelines.cpp

  LINK_LIBS
  FIRCodeGen
  FIROpenACCTransforms
  FIRTransforms
  FlangOpenMPTransforms
  FortranSupport
  HLFIRTransforms

  LINK_COMPONENTS
  Passes

  MLIR_LIBS
  MLIRComplexToStandard
  MLIRGPUDialect
  MLIRLLVMDialect
  MLIRLLVMIRTransforms
  MLIRMathToFuncs
  MLIRMathToLLVM
  MLIROpenACCToLLVM
  MLIROpenMPTransforms
  MLIRPass
  MLIRReconcileUnrealizedCasts
  MLIRSCFToControlFlow
  MLIRSupport
  MLIRTransforms
)
