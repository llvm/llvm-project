set(LLVM_LINK_COMPONENTS
  Demangle
  )

add_clang_library(MLIRCIROffloadOpt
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
