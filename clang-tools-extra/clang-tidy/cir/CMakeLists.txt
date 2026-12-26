# The checks that analyze ClangIR are in a module that clang-tidy only
# registers when --experimental-cir-checks is given, and runs through
# createCIRConsumer. Only the clang-tidy tool links them.
if(CLANG_TIDY_ENABLE_CIR)
  add_clang_library(clangTidyCIRModule STATIC
    CIRTidyModule.cpp
    UseAfterMoveCheck.cpp

    LINK_LIBS
    clangCIR
    clangTidy
    clangTidyCIR
    MLIRCIR
    MLIRCIRAnalysis
    MLIRIR
    )

  clang_target_link_libraries(clangTidyCIRModule
    PRIVATE
    clangAST
    clangBasic
    )
endif()
