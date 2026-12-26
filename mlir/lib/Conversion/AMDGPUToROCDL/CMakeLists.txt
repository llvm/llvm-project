add_mlir_conversion_library(MLIRAMDGPUToROCDL
  AMDGPUToROCDL.cpp
  BufferPatterns.cpp
  ConvertPatterns.cpp
  DotPatterns.cpp
  LanePatterns.cpp
  LDSDMAPatterns.cpp
  MemoryPatterns.cpp
  MfmaPatterns.cpp
  SchedPatterns.cpp
  SyncPatterns.cpp
  WmmaPatterns.cpp

  ADDITIONAL_HEADER_DIRS
  ${MLIR_MAIN_INCLUDE_DIR}/mlir/Conversion/AMDGPUToROCDL

  DEPENDS
  MLIRConversionPassIncGen

  LINK_COMPONENTS
  Core

  LINK_LIBS PUBLIC
  MLIRAMDGPUDialect
  MLIRAMDGPUUtils
  MLIRGPUToGPURuntimeTransforms
  MLIRLLVMCommonConversion
  MLIRLLVMDialect
  MLIRPass
  MLIRROCDLDialect
  MLIRTransforms
  )
