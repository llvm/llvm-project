# Keep CUF attributes as a separate library as FIR and HLFIR depend on it. 
add_flang_library(CUFAttrs
  CUFAttr.cpp

  DEPENDS
  CUFAttrsIncGen

  LINK_COMPONENTS
  AsmParser
  AsmPrinter
  Remarks

  MLIR_LIBS
  MLIRTargetLLVMIRExport
)

# CUFAttr.cpp includes the CUF dialect declarations. The link is added here
# and not through LINK_LIBS: a keyword there would change the visibility of
# the LLVM components in shared-library exports.
target_link_libraries(CUFAttrs PRIVATE
  "$<BUILD_LOCAL_INTERFACE:$<COMPILE_ONLY:CUFDialect>>")
llvm_add_generated_header_bridge(CUFAttrs)
