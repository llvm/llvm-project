add_mlir_conversion_library(MLIRSPIRVAttrToLLVMConversion
  AttrToLLVMConverter.cpp

  LINK_LIBS PUBLIC
  # AttrToLLVMConverter.h includes SPIRVEnums.h.
  "$<COMPILE_ONLY:MLIRSPIRVDialect>"
)
