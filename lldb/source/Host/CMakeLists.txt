if (APPLE AND LLVM_ENABLE_LOCAL_SUBMODULE_VISIBILITY)
  # The arpa/inet.h header used in the files here is providing a miscompiled
  # htonl function on macOS < 14 when local submodule visibility is active.
  if (CMAKE_OSX_DEPLOYMENT_TARGET VERSION_LESS 14.0)
    # Disabling modules in this directory.
    remove_module_flags()
  endif()
endif()

if (UNIX AND "${CMAKE_SYSTEM_NAME}" MATCHES "AIX")
  add_definitions("-D_ALL_SOURCE")
endif()

macro(add_host_subdirectory group)
  list(APPEND HOST_SOURCES ${ARGN})
  source_group(${group} FILES ${ARGN})
endmacro()

add_host_subdirectory(common
  common/DiagnosticsRendering.cpp
  common/DomainSocket.cpp
  common/FileAction.cpp
  common/FileCache.cpp
  common/File.cpp
  common/FileSystem.cpp
  common/GetOptInc.cpp
  common/Host.cpp
  common/HostInfoBase.cpp
  common/HostNativeThreadBase.cpp
  common/HostProcess.cpp
  common/HostThread.cpp
  common/JSONTransport.cpp
  common/LockFileBase.cpp
  common/MainLoopBase.cpp
  common/MemoryMonitor.cpp
  common/MonitoringProcessLauncher.cpp
  common/NativeProcessProtocol.cpp
  common/NativeRegisterContext.cpp
  common/NativeThreadProtocol.cpp
  common/NativeWatchpointList.cpp
  common/OptionParser.cpp
  common/PipeBase.cpp
  common/ProcessLaunchInfo.cpp
  common/ProcessRunLock.cpp
  common/PseudoTerminal.cpp
  common/StreamFile.cpp
  common/SocketAddress.cpp
  common/Socket.cpp
  common/TCPSocket.cpp
  common/Terminal.cpp
  common/ThreadLauncher.cpp
  common/UDPSocket.cpp
  common/XML.cpp
  common/XMLParser.cpp
  common/ZipFileResolver.cpp
  )

# The script interpreter runtime loader is built as a separate library, see
# below.
set(RUNTIME_LOADER_SOURCES
  common/ScriptInterpreterRuntimeLoader.cpp
  )
if (LLDB_ENABLE_PYTHON)
  list(APPEND RUNTIME_LOADER_SOURCES
    common/PythonRuntimeLoader.cpp
    )
endif()

if (LLDB_ENABLE_LIBEDIT)
  add_host_subdirectory(common
    common/Editline.cpp
    )
endif()

add_host_subdirectory(posix
  posix/ConnectionFileDescriptorPosix.cpp
  )

if (CMAKE_SYSTEM_NAME MATCHES "Windows")
  add_host_subdirectory(windows
    windows/ConPTYUtils.cpp
    windows/ConnectionConPTYWindows.cpp
    windows/ConnectionGenericFileWindows.cpp
    windows/DomainSocketWindows.cpp
    windows/FileSystem.cpp
    windows/FileWindows.cpp
    windows/Host.cpp
    windows/HostInfoWindows.cpp
    windows/HostProcessWindows.cpp
    windows/HostThreadWindows.cpp
    windows/LockFileWindows.cpp
    windows/MainLoopWindows.cpp
    windows/PipeWindows.cpp
    windows/ProcessLauncherWindows.cpp
    windows/PseudoConsole.cpp
    windows/ProcessRunLock.cpp
    windows/WindowsFileAction.cpp
    )
  if (LLDB_ENABLE_PYTHON)
    list(APPEND RUNTIME_LOADER_SOURCES
      windows/PythonRuntimeLoaderWindows.cpp
      )
  endif()
else()
  add_host_subdirectory(posix
    posix/DomainSocketPosix.cpp
    posix/FilePosix.cpp
    posix/FileSystemPosix.cpp
    posix/HostInfoPosix.cpp
    posix/HostProcessPosix.cpp
    posix/HostThreadPosix.cpp
    posix/LockFilePosix.cpp
    posix/MainLoopPosix.cpp
    posix/PipePosix.cpp
    posix/Support.cpp
    )

  if (NOT EMSCRIPTEN)
    add_host_subdirectory(posix
      posix/ProcessLauncherPosixFork.cpp
      )
  endif()

  # Darwin has its own framework-aware implementation.
  if (LLDB_ENABLE_PYTHON AND NOT CMAKE_SYSTEM_NAME MATCHES "Darwin")
    list(APPEND RUNTIME_LOADER_SOURCES
      posix/PythonRuntimeLoaderPosix.cpp
      )
  endif()

  if (CMAKE_SYSTEM_NAME MATCHES "Darwin")
    add_subdirectory(macosx/objcxx)
    set(LLDBObjCLibs lldbHostMacOSXObjCXX)
    add_host_subdirectory(macosx
      macosx/cfcpp/CFCBundle.cpp
      macosx/cfcpp/CFCData.cpp
      macosx/cfcpp/CFCMutableArray.cpp
      macosx/cfcpp/CFCMutableDictionary.cpp
      macosx/cfcpp/CFCMutableSet.cpp
      macosx/cfcpp/CFCString.cpp
      )
    if (LLDB_ENABLE_PYTHON)
      list(APPEND RUNTIME_LOADER_SOURCES
        macosx/PythonRuntimeLoaderDarwin.cpp
        )
    endif()
    if(APPLE_EMBEDDED)
      set_property(SOURCE macosx/Host.mm APPEND PROPERTY
               COMPILE_DEFINITIONS "NO_XPC_SERVICES=1")
    endif()
  elseif (CMAKE_SYSTEM_NAME MATCHES "Emscripten")
    add_host_subdirectory(emscripten
      emscripten/Host.cpp
      emscripten/HostInfoEmscripten.cpp
      )
  elseif (CMAKE_SYSTEM_NAME MATCHES "Linux|Android")
    add_host_subdirectory(linux
      linux/AbstractSocket.cpp
      linux/Host.cpp
      linux/HostInfoLinux.cpp
      linux/LibcGlue.cpp
      linux/Support.cpp
      )
    if (CMAKE_SYSTEM_NAME MATCHES "Android")
      add_host_subdirectory(android
        android/HostInfoAndroid.cpp
        )
    endif()
  elseif (CMAKE_SYSTEM_NAME MATCHES "FreeBSD")
    add_host_subdirectory(freebsd
      freebsd/Host.cpp
      freebsd/HostInfoFreeBSD.cpp
      )

  elseif (CMAKE_SYSTEM_NAME MATCHES "NetBSD")
    add_host_subdirectory(netbsd
      netbsd/HostNetBSD.cpp
      netbsd/HostInfoNetBSD.cpp
      )

  elseif (CMAKE_SYSTEM_NAME MATCHES "OpenBSD")
    add_host_subdirectory(openbsd
      openbsd/Host.cpp
      openbsd/HostInfoOpenBSD.cpp
      )

  elseif (CMAKE_SYSTEM_NAME MATCHES "AIX")
    add_host_subdirectory(aix
      aix/Host.cpp
      aix/HostInfoAIX.cpp
      aix/Support.cpp
      )
  endif()
endif()

set(EXTRA_LIBS)
if (CMAKE_SYSTEM_NAME MATCHES "NetBSD")
  list(APPEND EXTRA_LIBS kvm)
endif()
if (HAVE_LIBDL)
  list(APPEND EXTRA_LIBS ${CMAKE_DL_LIBS})
endif()
if (LLDB_ENABLE_LIBEDIT)
  list(APPEND EXTRA_LIBS LibEdit::LibEdit)
endif()
if (WIN32)
  list(APPEND LLDB_SYSTEM_LIBS psapi)
endif()

if (LLDB_ENABLE_LIBEDIT)
  list(APPEND LLDB_LIBEDIT_LIBS LibEdit::LibEdit)
  if (LLVM_BUILD_STATIC)
    list(APPEND LLDB_SYSTEM_LIBS gpm)
  endif()
endif()

# The script interpreter runtime loader only depends on LLVMSupport, so that
# tools which delay-load liblldb (e.g. lldb.exe, or third-party tools such as
# lldb-mi) can link it and load the script interpreter runtime before liblldb
# gets loaded. It is installed for that reason.
set(RUNTIME_LOADER_LIBS)
if (HAVE_LIBDL)
  list(APPEND RUNTIME_LOADER_LIBS ${CMAKE_DL_LIBS})
endif()
add_lldb_library(lldbHostScriptInterpreterRuntimeLoader NO_INTERNAL_DEPENDENCIES
  ${RUNTIME_LOADER_SOURCES}

  LINK_COMPONENTS
    Support
  LINK_LIBS
    ${RUNTIME_LOADER_LIBS}
  )
source_group(runtimeloader FILES ${RUNTIME_LOADER_SOURCES})

if (NOT LLVM_INSTALL_TOOLCHAIN_ONLY)
  install(TARGETS lldbHostScriptInterpreterRuntimeLoader
    COMPONENT lldbHostScriptInterpreterRuntimeLoader
    ARCHIVE DESTINATION lib${LLVM_LIBDIR_SUFFIX})
  if (NOT CMAKE_CONFIGURATION_TYPES)
    add_llvm_install_targets(install-lldbHostScriptInterpreterRuntimeLoader
                             DEPENDS lldbHostScriptInterpreterRuntimeLoader
                             COMPONENT lldbHostScriptInterpreterRuntimeLoader)
  endif()
endif()

add_lldb_library(lldbHost NO_PLUGIN_DEPENDENCIES
  ${HOST_SOURCES}

  ADDITIONAL_HEADER_DIRS
    ${LLDB_INCLUDE_DIR}/lldb/Host
  LINK_COMPONENTS
    Object
    Support
  LINK_LIBS
    lldbHostScriptInterpreterRuntimeLoader
    lldbUtility
    ${EXTRA_LIBS}
    ${LLDBObjCLibs}
    ${LLDB_LIBEDIT_LIBS}
  ALLOWED_INTERNAL_DEPENDENCIES
    lldbHostScriptInterpreterRuntimeLoader
    lldbUtility
    lldbHostMacOSXObjCXX
  )

if (WIN32 AND LLDB_ENABLE_PYTHON)
  if (DEFINED LLDB_PYTHON_RUNTIME_LIBRARY_FILENAME)
    target_compile_definitions(lldbHostScriptInterpreterRuntimeLoader PRIVATE
      LLDB_PYTHON_RUNTIME_LIBRARY_FILENAME="${LLDB_PYTHON_RUNTIME_LIBRARY_FILENAME}")
    message(STATUS "lldbHostScriptInterpreterRuntimeLoader: -DLLDB_PYTHON_RUNTIME_LIBRARY_FILENAME=\"${LLDB_PYTHON_RUNTIME_LIBRARY_FILENAME}\"")
  else()
    message(STATUS "lldbHostScriptInterpreterRuntimeLoader: LLDB_PYTHON_RUNTIME_LIBRARY_FILENAME is NOT defined in this scope")
  endif()
  if (DEFINED LLDB_PYTHON_DLL_RELATIVE_PATH)
    target_compile_definitions(lldbHostScriptInterpreterRuntimeLoader PRIVATE
      LLDB_PYTHON_DLL_RELATIVE_PATH="${LLDB_PYTHON_DLL_RELATIVE_PATH}")
    message(STATUS "lldbHostScriptInterpreterRuntimeLoader: -DLLDB_PYTHON_DLL_RELATIVE_PATH=\"${LLDB_PYTHON_DLL_RELATIVE_PATH}\"")
  else()
    message(STATUS "lldbHostScriptInterpreterRuntimeLoader: LLDB_PYTHON_DLL_RELATIVE_PATH is NOT defined in this scope")
  endif()
endif()

if (LLDB_ENABLE_LIBXML2)
  if ((WIN32 OR LLVM_USE_STATIC_LIBXML2) AND TARGET LibXml2::LibXml2Static)
    set(LLDB_LIBXML2_LIB LibXml2::LibXml2Static)
  else()
    set(LLDB_LIBXML2_LIB LibXml2::LibXml2)
  endif()
  # Only common/XML.cpp includes libxml2, so keep libxml2's compile definitions
  # scoped to that file to be able to use PCH for other lldbHost sources.
  target_link_libraries(lldbHost PRIVATE $<LINK_ONLY:${LLDB_LIBXML2_LIB}>)
  target_include_directories(lldbHost SYSTEM PRIVATE
    $<TARGET_PROPERTY:${LLDB_LIBXML2_LIB},INTERFACE_INCLUDE_DIRECTORIES>)
  set_source_files_properties(common/XML.cpp PROPERTIES
    SKIP_PRECOMPILE_HEADERS ON
    COMPILE_DEFINITIONS "$<TARGET_PROPERTY:${LLDB_LIBXML2_LIB},INTERFACE_COMPILE_DEFINITIONS>"
    COMPILE_OPTIONS "$<TARGET_PROPERTY:${LLDB_LIBXML2_LIB},INTERFACE_COMPILE_OPTIONS>")
endif()
