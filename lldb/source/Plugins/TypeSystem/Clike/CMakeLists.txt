add_lldb_library(lldbPluginTypeSystemClike PLUGIN
  BuiltinTypes.cpp
  Context.cpp
  DeclarationContext.cpp
  Identifier.cpp
  LanguageOpts.cpp
  ScratchTypeSystemClike.cpp
  Type.cpp
  TypeName.cpp
  TypeSystemClike.cpp

  LINK_COMPONENTS
    Support
  LINK_LIBS
    lldbCore
    lldbSymbol
    lldbTarget
    lldbUtility
  CLANG_LIBS
    clangBasic
)
