set(LLVM_LINK_COMPONENTS
  Demangle
  )

add_clang_library(MLIRCIROffloadOpt
  KernelBindingTable.cpp
  DeadKernelElimination.cpp
  KernelArgConstantPropagation.cpp
  LaunchBoundsPropagation.cpp
  OffloadLaunch.cpp
  PointerFacts.cpp

  DEPENDS
  MLIRCIROpsIncGen
  MLIRCIRPassIncGen

  LINK_LIBS PUBLIC
  MLIRCIR
  MLIRCIRAnalysis
  MLIRIR
  MLIRPass
  MLIRSupport
  MLIRTransforms
  )
