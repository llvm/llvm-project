set(LLVM_TARGET_DEFINITIONS LLGSOptions.td)
llvm_tablegen(LLGSOptions.inc -gen-opt-parser-defs)
add_public_tablegen_target(LLGSOptionsTableGen)

set(LLVM_TARGET_DEFINITIONS PlatformOptions.td)
llvm_tablegen(PlatformOptions.inc -gen-opt-parser-defs)
add_public_tablegen_target(PlatformOptionsTableGen)

set(LLDB_PLUGINS)

if(CMAKE_SYSTEM_NAME MATCHES "Linux|Android")
  list(APPEND LLDB_PLUGINS lldbPluginProcessLinux)
endif()

if(CMAKE_SYSTEM_NAME MATCHES "AIX")
    list(APPEND LLDB_PLUGINS lldbPluginProcessAIX)
endif()

if(CMAKE_SYSTEM_NAME MATCHES "FreeBSD")
  list(APPEND LLDB_PLUGINS lldbPluginProcessFreeBSD)
endif()

if(CMAKE_SYSTEM_NAME MATCHES "NetBSD")
  list(APPEND LLDB_PLUGINS lldbPluginProcessNetBSD)
endif()

if(CMAKE_SYSTEM_NAME MATCHES "OpenBSD")
  list(APPEND LLDB_PLUGINS lldbPluginProcessOpenBSD)
endif()

if(CMAKE_SYSTEM_NAME MATCHES "Darwin")
  list(APPEND LLDB_PLUGINS lldbPluginObjectFileMachO)
elseif(CMAKE_SYSTEM_NAME MATCHES "Windows")
  list(APPEND LLDB_PLUGINS lldbPluginObjectFilePECOFF)
elseif(CMAKE_SYSTEM_NAME MATCHES "AIX")
  list(APPEND LLDB_PLUGINS lldbPluginObjectFileXCOFF)
else()
  list(APPEND LLDB_PLUGINS lldbPluginObjectFileELF)
endif()

option(LLDB_ENABLE_MOCK_ACCELERATOR_PLUGIN
  "Enable the mock accelerator plugin in lldb-server. This compiles the plugin \
into the lldb-server binary and enables the associated tests. When enabled, \
lldb-server will advertise accelerator-plugins+ in qSupported." OFF)

add_subdirectory(Plugins)

set(LLDB_SERVER_PLUGINS)
set(LLDB_SERVER_PCH_OPTS)

if(LLDB_ENABLE_MOCK_ACCELERATOR_PLUGIN)
  list(APPEND LLDB_SERVER_PLUGINS lldbServerPluginMockAccelerator)
  # lldb-server defines LLDB_ENABLE_MOCK_ACCELERATOR_PLUGIN, which conflicts
  # with the reused PCH.
  set(LLDB_SERVER_PCH_OPTS DISABLE_PCH_REUSE)
endif()

if(APPLE_EMBEDDED)
  if(LLDB_CODESIGN_IDENTITY)
    # Use explicit LLDB identity
    set(LLVM_CODESIGNING_IDENTITY ${LLDB_CODESIGN_IDENTITY})
  else()
    # Use explicit LLVM identity or default to lldb_codesign if empty
    if(NOT LLVM_CODESIGNING_IDENTITY)
      set(LLVM_CODESIGNING_IDENTITY lldb_codesign)
    endif()
  endif()
endif()

add_lldb_tool(lldb-server
    ${LLDB_SERVER_PCH_OPTS}
    lldb-gdbserver.cpp
    lldb-platform.cpp
    lldb-server.cpp
    LLDBServerUtilities.cpp
    SystemInitializerLLGS.cpp

    LINK_COMPONENTS
      Option
      Support
    LINK_LIBS
      lldbHost
      lldbInitialization
      lldbVersion
      ${LLDB_PLUGINS}
      ${LLDB_SERVER_PLUGINS}
      lldbPluginInstructionARM
      lldbPluginInstructionLoongArch
      lldbPluginInstructionMIPS
      lldbPluginInstructionMIPS64
      lldbPluginInstructionRISCV
      ${LLDB_SYSTEM_LIBS}
)

add_dependencies(lldb-server
  LLGSOptionsTableGen
  PlatformOptionsTableGen
  ${tablegen_deps}
)
target_include_directories(lldb-server PRIVATE "${LLDB_SOURCE_DIR}/source")
target_link_libraries(lldb-server PRIVATE ${LLDB_SYSTEM_LIBS})

if(LLDB_ENABLE_MOCK_ACCELERATOR_PLUGIN)
  target_compile_definitions(lldb-server
    PRIVATE LLDB_ENABLE_MOCK_ACCELERATOR_PLUGIN)
endif()
