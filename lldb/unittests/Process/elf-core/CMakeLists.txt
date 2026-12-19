include(CheckSymbolExists)
include(CMakePushCheckState)

add_lldb_unittest(ProcessElfCoreTests
  # HAVE_GETTID is defined below, which conflicts the PCH.
  DISABLE_PCH_REUSE

  RegisterUtilitiesTest.cpp
  ThreadElfCoreTest.cpp

  LINK_COMPONENTS
    Support
  LINK_LIBS
    lldbCore
    lldbHost
    lldbRegister
    lldbTarget
    lldbUtilityHelpers
    lldbPluginProcessElfCore
    lldbPluginPlatformLinux

    LLVMTestingSupport
  )

cmake_push_check_state()
set(CMAKE_REQUIRED_DEFINITIONS -D_GNU_SOURCE)
check_symbol_exists(gettid "unistd.h" HAVE_GETTID)
if(HAVE_GETTID)
  target_compile_definitions(ProcessElfCoreTests PRIVATE HAVE_GETTID)
endif()
cmake_pop_check_state()
