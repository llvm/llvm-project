add_flang_library(FlangOpenMPTransforms
  AutomapToTargetData.cpp
  DeviceThreadprivateRemoval.cpp
  DoConcurrentConversion.cpp
  GenericLoopConversion.cpp
  IndirectCallLookup.cpp
  MapsForPrivatizedSymbols.cpp
  MapInfoFinalization.cpp
  LowerWorkdistribute.cpp
  LowerWorkshare.cpp
  LowerNontemporal.cpp
  SimdOnly.cpp
  UnimplementedDeviceCheck.cpp

  DEPENDS
  FlangOpenMPPassesIncGen

  LINK_LIBS
  FIRAnalysis
  FIRBuilder
  FIRCodeGenDialect
  FIRDialect
  FIRDialectSupport
  FIRSupport
  FortranSupport
  HLFIRDialect
  FortranUtils

  MLIR_LIBS
  MLIRAnalysisBase
  MLIRArithDialect
  MLIRControlFlowDialect
  MLIRFuncDialect
  MLIRLLVMDialect
  MLIROpenMPDialect
  MLIROpenMPTransforms
  MLIRIR
  MLIRPass
  MLIRTransformUtils
)

add_subdirectory(Support)
