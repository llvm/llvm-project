add_mlir_conversion_library(MLIRFuncToLLVM
  FuncToLLVM.cpp

  ADDITIONAL_HEADER_DIRS
  ${MLIR_MAIN_INCLUDE_DIR}/mlir/Conversion/FuncToLLVM

  DEPENDS
  MLIRConversionPassIncGen
  intrinsics_gen

  LINK_COMPONENTS
  Core

  LINK_LIBS
  PRIVATE
  "$<COMPILE_ONLY:MLIRConvertToLLVMInterface>"
  PUBLIC
  MLIRAnalysisBase
  MLIRArithToLLVM
  MLIRControlFlowToLLVM
  MLIRDataLayoutInterfaces
  MLIRDLTIDialect
  MLIRFuncDialect
  MLIRLLVMCommonConversion
  MLIRLLVMDialect
  MLIRLLVMIRDataLayout
  MLIRTransformUtils
  )
