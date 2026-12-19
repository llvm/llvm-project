add_mlir_conversion_library(MLIROpenACCToLLVM
  ACCAllocPatterns.cpp
  ACCAtomicPatterns.cpp
  ACCDataDirectivePatterns.cpp
  ACCDataRuntime.cpp
  ACCExecutableDirectivePatterns.cpp
  ACCHostDataPatterns.cpp
  ACCKernelLaunchPatterns.cpp
  ACCToLLVMUtils.cpp
  ACCToLLVM.cpp

  ADDITIONAL_HEADER_DIRS
  ${MLIR_MAIN_INCLUDE_DIR}/mlir/Conversion/OpenACCToLLVM

  DEPENDS
  MLIRConversionPassIncGen

  LINK_LIBS PUBLIC
  MLIRArithToLLVM
  MLIRComplexDialect
  MLIRControlFlowToLLVM
  MLIRFuncDialect
  MLIRFuncToLLVM
  MLIRFunctionInterfaces
  MLIRGPUDialect
  MLIRIR
  MLIRLLVMCommonConversion
  MLIRLLVMDialect
  MLIRMemRefDialect
  MLIRMemRefToLLVM
  MLIROpenACCAnalysis
  MLIROpenACCDialect
  MLIROpenACCAllExtensions
  MLIROpenACCUtils
  MLIRTransforms
)
