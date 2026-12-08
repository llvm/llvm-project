set(FREEBSD_SOURCES
  RegisterInfoFreeBSDTest.cpp)
set(NETBSD_SOURCES
  RegisterInfoNetBSDTest_i386.cpp
  RegisterInfoNetBSDTest_x86_64.cpp)
set(OPENBSD_SOURCES
  RegisterInfoOpenBSDTest.cpp)

if (CMAKE_SYSTEM_NAME MATCHES "FreeBSD")
  list(APPEND PLATFORM_SOURCES ${FREEBSD_SOURCES})
elseif (CMAKE_SYSTEM_NAME MATCHES "NetBSD")
  list(APPEND PLATFORM_SOURCES ${NETBSD_SOURCES})
elseif (CMAKE_SYSTEM_NAME MATCHES "OpenBSD")
  list(APPEND PLATFORM_SOURCES ${OPENBSD_SOURCES})
endif()

set(LLVM_OPTIONAL_SOURCES
  ${FREEBSD_SOURCES}
  ${NETBSD_SOURCES}
  ${OPENBSD_SOURCES})

add_lldb_unittest(ProcessUtilityTests
  LinuxProcMapsTest.cpp
  MemoryTagManagerAArch64MTETest.cpp
  CoreFileMemoryRangesTest.cpp

  LINK_LIBS
    lldbPluginProcessUtility
    LLVMTestingSupport)
