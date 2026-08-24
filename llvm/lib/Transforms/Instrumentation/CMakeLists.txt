set(LLVM_TABLEGEN_PROJECT LLVM_HEADERS)
set(LLVM_TARGET_DEFINITIONS InstrumentationOptions.td)
llvm_tablegen(InstrumentationOptions.inc -gen-opt-parser-defs)
add_public_tablegen_target(InstrumentationOptionsTableGen)

add_llvm_component_library(LLVMInstrumentation
  AddressSanitizer.cpp
  AllocToken.cpp
  BoundsChecking.cpp
  CGProfile.cpp
  ControlHeightReduction.cpp
  CopyProf.cpp
  DataFlowSanitizer.cpp
  RegionEncodedAddressSanitizer.cpp
  GCOVProfiling.cpp
  BlockCoverageInference.cpp
  MemProfInstrumentation.cpp
  MemProfUse.cpp
  MemorySanitizer.cpp
  NumericalStabilitySanitizer.cpp
  IndirectCallPromotion.cpp
  InstrProfiling.cpp
  InstrumentationOptions.cpp
  KCFI.cpp
  LowerAllowCheckPass.cpp
  PGOCtxProfFlattening.cpp
  PGOCtxProfLowering.cpp
  PGOForceFunctionAttrs.cpp
  PGOInstrumentation.cpp
  PGOMemOPSizeOpt.cpp
  SanitizerCoverage.cpp
  SanitizerBinaryMetadata.cpp
  ValueProfileCollector.cpp
  ThreadSanitizer.cpp
  ConcurrencySanitizer.cpp
  TypeSanitizer.cpp
  HWAddressSanitizer.cpp
  RealtimeSanitizer.cpp

  ADDITIONAL_HEADER_DIRS
  ${LLVM_MAIN_INCLUDE_DIR}/llvm/Transforms

  DEPENDS
  InstrumentationOptionsTableGen
  intrinsics_gen

  LINK_COMPONENTS
  Analysis
  Core
  Demangle
  MC
  Option
  Support
  TargetParser
  TransformUtils
  ProfileData
  )
