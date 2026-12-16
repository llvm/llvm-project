add_flang_library(FIRSupport
  AllocationPolicy.cpp
  DataLayout.cpp
  InitFIR.cpp
  InternalNames.cpp
  Utils.cpp

  LINK_LIBS
  FIRDialect
  FIRDialectSupport
  MIFDialect

  LINK_COMPONENTS
  TargetParser

  MLIR_LIBS
  MLIRBuiltinToLLVMIRTranslation
  MLIRLLVMToLLVMIRTranslation
  MLIROpenMPToLLVMIRTranslation
  MLIRTargetLLVMIRExport
  MLIRTargetLLVMIRImport
)

# InitFIR.h provides inline dialect and pass registration helpers.
# The link is added here and not through LINK_LIBS: a keyword there would
# change the visibility of the LLVM components in shared-library exports.
target_link_libraries(FIRSupport PUBLIC HLFIRDialect)
mlir_target_link_libraries(FIRSupport PUBLIC
  MLIRAffineDialect
  MLIRAffineToStandard
  MLIRAffineTransforms
  MLIRArithDialect
  MLIRComplexDialect
  MLIRControlFlowDialect
  MLIRDLTIDialect
  MLIRFuncDialect
  MLIRFuncInlinerExtension
  MLIRGPUDialect
  MLIRIndexDialect
  MLIRLLVMDialect
  MLIRLLVMIRTransforms
  MLIRMathDialect
  MLIRNVVMDialect
  MLIROpenACCDialect
  MLIROpenACCTransforms
  MLIROpenMPDialect
  MLIROpenMPTransforms
  MLIRSCFDialect
  MLIRSCFTransforms
  MLIRTransforms
  MLIRVectorDialect
)
