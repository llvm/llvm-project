add_lldb_library(lldbPluginTypeSystemClang PLUGIN
  TypeSystemClang.cpp

  LINK_COMPONENTS
    Support
  LINK_LIBS
    lldbCore
    lldbInterpreter
    lldbSymbol
    lldbTarget
    lldbUtility
    lldbPluginExpressionParserClang
    lldbPluginSymbolFileDWARF
    lldbPluginSymbolFileNativePDB
    lldbPluginObjCRuntime
    lldbPluginTypeSystemClike
  CLANG_LIBS
    clangAST
    clangBasic
    clangDriver
    clangFrontend
    clangSema
    clangSerialization
)
