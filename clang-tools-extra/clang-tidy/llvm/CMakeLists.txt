set(LLVM_LINK_COMPONENTS
  FrontendOpenMP
  Support
  )

add_clang_library(clangTidyLLVMModule STATIC
  FormatvStringCheck.cpp
  HeaderGuardCheck.cpp
  IncludeOrderCheck.cpp
  LLVMTidyModule.cpp
  UseDebugLocOverDILocationChecks.cpp
  PreferIsaOrDynCastInConditionalsCheck.cpp
  PreferRegisterOverUnsignedCheck.cpp
  PreferStaticOverAnonymousNamespaceCheck.cpp
  RedundantCastingCheck.cpp
  InvalidRegexPatternCheck.cpp
  TwineLocalCheck.cpp
  TypeSwitchCaseTypesCheck.cpp
  UseNewMLIROpBuilderCheck.cpp
  UseRangesCheck.cpp
  UseVectorUtilsCheck.cpp

  LINK_LIBS
  clangTidy
  clangTidyReadabilityModule
  clangTidyUtils

  DEPENDS
  omp_gen
  ClangDriverOptions
  )

clang_target_link_libraries(clangTidyLLVMModule
  PRIVATE
  clangAST
  clangASTMatchers
  clangBasic
  clangLex
  clangTooling
  clangTransformer
  )
