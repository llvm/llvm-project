add_mlir_library(MLIRRegionBranchOpInterfaceTestPasses
  TestRegionBranchOpInterface.cpp

  EXCLUDE_FROM_LIBMLIR
  )
mlir_target_link_libraries(MLIRRegionBranchOpInterfaceTestPasses PUBLIC
  MLIRControlFlowInterfaces
  MLIRPass
  )
