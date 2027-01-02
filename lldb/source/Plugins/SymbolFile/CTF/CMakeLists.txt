if(LLVM_ENABLE_ZLIB)
  list(APPEND LLDB_SYSTEM_LIBS ZLIB::ZLIB)
endif()

add_lldb_library(lldbPluginSymbolFileCTF PLUGIN
  SymbolFileCTF.cpp

  LINK_LIBS
    lldbCore
    lldbSymbol
    ${LLDB_SYSTEM_LIBS}
  )
