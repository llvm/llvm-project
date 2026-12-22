if ("NVPTX" IN_LIST LLVM_TARGETS_TO_BUILD)
  set(NVPTX_LIBS
    NVPTXCodeGen
    NVPTXDesc
    NVPTXInfo
  )
endif()

if ("AMDGPU" IN_LIST LLVM_TARGETS_TO_BUILD)
  set(AMDGPU_LIBS
    AMDGPUCodeGen
    AMDGPUDesc
    AMDGPUInfo
  )
endif()

add_mlir_conversion_library(MLIRGPUToGPURuntimeTransforms
  AttrToSPIRVConverter.cpp
  GPUToLLVMConversion.cpp
  GPUOpsLowering.cpp
  IndexIntrinsicsOpLowering.cpp

  DEPENDS
  MLIRConversionPassIncGen
  intrinsics_gen

  LINK_COMPONENTS
  Core
  MC
  ${AMDGPU_LIBS}
  ${NVPTX_LIBS}

  LINK_LIBS PUBLIC
  # AttrToSPIRVConverter.h includes SPIRVEnums.h.
  "$<COMPILE_ONLY:MLIRSPIRVDialect>"
  MLIRArithToLLVM
  MLIRAsyncToLLVM
  MLIRControlFlowToLLVM
  MLIRConvertToLLVMPass
  MLIRFuncToLLVM
  MLIRGPUTransforms
  MLIRIR
  MLIRLLVMCommonConversion
  MLIRLLVMDialect
  MLIRMemRefToLLVM
  MLIRPass
  MLIRSupport
  MLIRVectorToLLVM
)
