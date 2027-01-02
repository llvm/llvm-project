set(LLVM_LINK_COMPONENTS
  FrontendOpenMP
  Support
  )

add_subdirectory(ConfusableTable)

setup_host_tool(clang-tidy-confusable-chars-gen CLANG_TIDY_CONFUSABLE_CHARS_GEN clang_tidy_confusable_chars_gen clang_tidy_confusable_chars_gen_target)

include_directories(BEFORE "${CMAKE_CURRENT_SOURCE_DIR}/../../include-cleaner/include")

add_custom_command(
    OUTPUT Confusables.inc
    COMMAND ${clang_tidy_confusable_chars_gen} ${CMAKE_CURRENT_SOURCE_DIR}/ConfusableTable/confusables.txt ${CMAKE_CURRENT_BINARY_DIR}/Confusables.inc
    DEPENDS ${clang_tidy_confusable_chars_gen_target} ${clang_tidy_confusable_chars_gen} ConfusableTable/confusables.txt)

add_custom_target(genconfusable DEPENDS Confusables.inc)
set_target_properties(genconfusable PROPERTIES
  FOLDER "Clang Tools Extra/Sourcegenning" LLVM_GENERATED_HEADER_TARGET FALSE)

add_clang_library(clangTidyMiscModule STATIC
  AnonymousNamespaceInHeaderCheck.cpp
  ConfusableIdentifierCheck.cpp
  ConstCorrectnessCheck.cpp
  CoroutineHostileRAIICheck.cpp
  DefinitionsInHeadersCheck.cpp
  ExplicitConstructorCheck.cpp
  GlobalUsingInHeaderCheck.cpp
  HeaderIncludeCycleCheck.cpp
  IncludeCleanerCheck.cpp
  MiscTidyModule.cpp
  MisleadingBidirectionalCheck.cpp
  MisleadingIdentifierCheck.cpp
  MisplacedConstCheck.cpp
  MultipleInheritanceCheck.cpp
  NewDeleteOverloadsCheck.cpp
  NoRecursionCheck.cpp
  NonCopyableObjectsCheck.cpp
  NonPrivateMemberVariablesInClassesCheck.cpp
  OverrideWithDifferentVisibilityCheck.cpp
  PredictableRandCheck.cpp
  RedundantExpressionCheck.cpp
  StaticAssertCheck.cpp
  StaticInitializationCycleCheck.cpp
  ThrowByValueCatchByReferenceCheck.cpp
  UnconventionalAssignOperatorCheck.cpp
  UniqueptrResetReleaseCheck.cpp
  UnusedAliasDeclsCheck.cpp
  UnusedParametersCheck.cpp
  UnusedUsingDeclsCheck.cpp
  UseAnonymousNamespaceCheck.cpp
  UseInternalLinkageCheck.cpp
  VirtualInheritanceCheck.cpp

  LINK_LIBS
  clangTidy
  clangTidyUtils

  DEPENDS
  omp_gen
  genconfusable
  ClangDriverOptions
  )

clang_target_link_libraries(clangTidyMiscModule
  PRIVATE
  clangAnalysis
  clangAST
  clangASTMatchers
  clangBasic
  clangFormat
  clangLex
  clangSerialization
  clangTooling
  clangToolingInclusions
  clangToolingInclusionsStdlib
  )
target_link_libraries(clangTidyMiscModule
  PRIVATE
  clangIncludeCleaner
  )
