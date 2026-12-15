add_lldb_library(lldbPluginTypeSystemCommon
  CStructTypeBuilder.cpp

  LINK_LIBS
    lldbSymbol
    lldbPluginTypeSystemClang
  )
