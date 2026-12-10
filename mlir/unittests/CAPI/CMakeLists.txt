add_mlir_unittest(MLIRCAPITests
  CallbackModelRegistryTest.cpp
)
mlir_target_link_libraries(MLIRCAPITests
  PRIVATE
  MLIRIR
  MLIRSideEffectInterfaces
)
