add_mlir_conversion_library(MLIRSPIRVToLLVM
  ConvertLaunchFuncToLLVMCalls.cpp
  SPIRVToLLVM.cpp
  SPIRVToLLVMPass.cpp

  ADDITIONAL_HEADER_DIRS
  ${MLIR_MAIN_INCLUDE_DIR}/mlir/Conversion/SPIRVToLLVM

  DEPENDS
  MLIRConversionPassIncGen
  intrinsics_gen

  LINK_COMPONENTS
  Core
  TargetParser

  LINK_LIBS PUBLIC
  MLIRArithToLLVM
  MLIRDLTIDialect
  MLIRFuncToLLVM
  MLIRGPUDialect
  MLIRIR
  MLIRLLVMCommonConversion
  MLIRLLVMDialect
  MLIRMemRefToLLVM
  MLIRSPIRVAttrToLLVMConversion
  MLIRSPIRVDialect
  MLIRSPIRVUtils
  MLIRTargetLLVMIRImport
  MLIRTransforms
  )
