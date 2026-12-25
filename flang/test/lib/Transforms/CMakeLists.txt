add_flang_library(FIRTestTransforms
  TestDoConcurrentForwarding.cpp

  DEPENDS
  FIRDialect
  FIRTransforms

  LINK_LIBS
  FIRDialect
  FIRTransforms

  MLIR_LIBS
  MLIRIR
  MLIRPass
)
