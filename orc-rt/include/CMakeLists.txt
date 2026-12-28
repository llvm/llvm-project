# Public headers are attached per library via FILE_SET HEADERS and installed
# with the runtime. Headers under orc-rt-internal/ are attached as PRIVATE file
# sets and are never installed.
#
# An installed header must not include an internal one, or the installed tree
# won't compile.

# --- Support ---
target_sources(orc-rt-support-headers
  INTERFACE
    FILE_SET HEADERS
    BASE_DIRS
      ${CMAKE_CURRENT_SOURCE_DIR}
      ${CMAKE_CURRENT_BINARY_DIR}
    FILES
      orc-rt-c/support/Compiler.h
      orc-rt-c/support/CoreTypes.h
      orc-rt-c/support/Error.h
      orc-rt-c/support/LogLevel.h
      orc-rt-c/support/Logging.h
      orc-rt-c/support/RTTI.h
      orc-rt-c/support/WrapperFunction.h
      orc-rt/support/AllocAction.h
      orc-rt/support/ArgForwardingTraits.h
      orc-rt/support/BitmaskEnum.h
      orc-rt/support/CCallback.h
      orc-rt/support/CallableTraitsHelper.h
      orc-rt/support/Compiler.h
      orc-rt/support/Error.h
      orc-rt/support/ExecutorAddress.h
      orc-rt/support/IntervalMap.h
      orc-rt/support/IntervalSet.h
      orc-rt/support/JITDylibLookupFlags.h
      orc-rt/support/LockedAccess.h
      orc-rt/support/MacroUtils.h
      orc-rt/support/Mangling.h
      orc-rt/support/MemoryFlags.h
      orc-rt/support/Proxy.h
      orc-rt/support/RTTI.h
      orc-rt/support/RemoteSymbolLookupSet.h
      orc-rt/support/StringPool.h
      orc-rt/support/SymbolLookupFlags.h
      orc-rt/support/SymbolLookupResult.h
      orc-rt/support/SymbolLookupSet.h
      orc-rt/support/WrapperFunction.h
      orc-rt/support/bind.h
      orc-rt/support/bit.h
      orc-rt/support/iterator_range.h
      orc-rt/support/move_only_function.h
      orc-rt/support/scope_exit.h
      orc-rt/support/span.h
      orc-rt/support/sps/SPSAllocAction.h
      orc-rt/support/sps/SPSJITDylibLookupFlags.h
      orc-rt/support/sps/SPSMemoryFlags.h
      orc-rt/support/sps/SPSSymbolLookupResult.h
      orc-rt/support/sps/SPSSymbolLookupSet.h
      orc-rt/support/sps/SPSWrapperFunction.h
      orc-rt/support/sps/SPSWrapperFunctionBuffer.h
      orc-rt/support/sps/SimplePackedSerialization.h
      ${CMAKE_CURRENT_BINARY_DIR}/orc-rt-c/config.h
)

target_sources(orc-rt-support-objects
  PRIVATE
    FILE_SET private_headers
    TYPE HEADERS
    BASE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}
    FILES
      orc-rt-internal/support/Endian.h
      orc-rt-internal/support/Environment.h
      orc-rt-internal/support/StringExtras.h
      orc-rt-internal/support/host/CacheControl.h
      orc-rt-internal/support/host/Errno.h
)
if(WIN32)
  target_sources(orc-rt-support-objects
    PRIVATE
      FILE_SET private_headers
      FILES
        orc-rt-internal/support/host/WinErrorToORCError.h
  )
endif()

# --- Bedrock ---
target_sources(orc-rt-bedrock
  PUBLIC
    FILE_SET HEADERS
    BASE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}
    FILES
      orc-rt-c/bedrock/ControllerHandlerTag.h
      orc-rt-c/bedrock/Session.h
      orc-rt-c/bedrock/sys/posix/DlfcnLoaderAdapter.h
      orc-rt-c/bedrock/sys/posix/dlfcn-types.h
      orc-rt/bedrock/BootstrapInfo.h
      orc-rt/bedrock/CallAsyncAndBlockCurrentThread.h
      orc-rt/bedrock/ExecutorProcessInfo.h
      orc-rt/bedrock/InProcessControllerAccess.h
      orc-rt/bedrock/LoaderEngine.h
      orc-rt/bedrock/NativeDylibManager.h
      orc-rt/bedrock/QueueingTaskDispatcher.h
      orc-rt/bedrock/Service.h
      orc-rt/bedrock/Session.h
      orc-rt/bedrock/SimpleNativeMemoryMap.h
      orc-rt/bedrock/SimpleSymbolTable.h
      orc-rt/bedrock/TaskDispatcher.h
      orc-rt/bedrock/TaskGroup.h
      orc-rt/bedrock/ThreadPoolTaskDispatcher.h
      orc-rt/bedrock/sps/AllSPSCI.h
      orc-rt/bedrock/sps/CallSPSCI.h
      orc-rt/bedrock/sps/GDBJITRegistrarSPSCI.h
      orc-rt/bedrock/sps/LoaderEngineSPSCI.h
      orc-rt/bedrock/sps/LookupInJITDylibSPS.h
      orc-rt/bedrock/sps/MemoryAccessSPSCI.h
      orc-rt/bedrock/sps/NativeDylibManagerSPSCI.h
      orc-rt/bedrock/sps/SessionSPSCI.h
      orc-rt/bedrock/sps/SimpleNativeMemoryMapSPSCI.h
      orc-rt/bedrock/sps/sys/posix/LoaderEngineDlfcnAdapterSPSCI.h
      orc-rt/bedrock/sys/posix/DlfcnLoaderAdapter.h
      orc-rt/bedrock/sys/posix/LoaderEngineDlfcnAdapter.h
)

target_sources(orc-rt-bedrock-objects
  PRIVATE
    FILE_SET private_headers
    TYPE HEADERS
    BASE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}
    FILES
      orc-rt-internal/bedrock/GDBJITRegistrar.h
      orc-rt-internal/bedrock/TargetDetails.h
      orc-rt-internal/bedrock/host/CPUFeatures.h
      orc-rt-internal/bedrock/host/DynamicLibrary.h
      orc-rt-internal/bedrock/host/Memory.h
      orc-rt-internal/bedrock/host/PageSize.h
      orc-rt-internal/bedrock/host/TargetTriple.h
)

if(ORC_RT_TARGET_POSIX)
  target_sources(orc-rt-bedrock
    PUBLIC
      FILE_SET HEADERS
      FILES
        orc-rt-c/bedrock/host/posix/dlfcn-host.h
        orc-rt/bedrock/sps/DWARFEHFrameRegistrarSPSCI.h
  )
  target_sources(orc-rt-bedrock-objects
    PRIVATE
      FILE_SET private_headers
      FILES
        orc-rt-internal/bedrock/host/posix/DWARFEHFrameRegistrar.h
  )
endif()

if(APPLE)
  target_sources(orc-rt-bedrock
    PUBLIC
      FILE_SET HEADERS
      FILES
        orc-rt/bedrock/sps/StandaloneMachOUnwindInfoRegistrarSPSCI.h
  )
  target_sources(orc-rt-bedrock-objects
    PRIVATE
      FILE_SET private_headers
      FILES
        orc-rt-internal/bedrock/host/darwin/StandaloneMachOUnwindInfoRegistrar.h
  )
endif()

# --- Connect ---
target_sources(orc-rt-connect
  PUBLIC
    FILE_SET HEADERS
    BASE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}
    FILES
      orc-rt/connect/ConnectionSpec.h
      orc-rt/connect/ConnectorRegistry.h
      orc-rt/connect/VettedPeer.h
      orc-rt/connect/sps/SimpleRemoteCA.h
)

if(TARGET orc-rt-connect-socket)
  target_sources(orc-rt-connect-socket
    PUBLIC
      FILE_SET HEADERS
      BASE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}
      FILES
        orc-rt/connect-socket/SocketConnector.h
        orc-rt/connect-socket/SocketHandle.h
        orc-rt/connect-socket/sps/SimpleRemoteCAOverSocket.h
  )
endif()

if(TARGET orc-rt-connect-tcp)
  target_sources(orc-rt-connect-tcp
    PUBLIC
      FILE_SET HEADERS
      BASE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}
      FILES
        orc-rt/connect-tcp/TCP.h
        orc-rt/connect-tcp/TCPConnector.h
  )
endif()

# --- Tools ---
target_sources(ogre
  PRIVATE
    FILE_SET private_headers
    TYPE HEADERS
    BASE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}
    FILES
      orc-rt-internal/tools/OptionParser.h
)

# LLVM prefers explicit file lists over globs, so use a glob only to verify
# that the installed public headers stay in sync with disk.
get_property(_install_targets GLOBAL PROPERTY ORC_RT_INSTALL_TARGETS)
set(ORC_RT_INSTALLED_HEADERS)
foreach(_target IN LISTS _install_targets)
  get_target_property(_headers ${_target} HEADER_SET)
  if(_headers)
    list(APPEND ORC_RT_INSTALLED_HEADERS ${_headers})
  endif()
endforeach()

list(REMOVE_ITEM ORC_RT_INSTALLED_HEADERS
  "${CMAKE_CURRENT_BINARY_DIR}/orc-rt-c/config.h")

if(NOT ORC_RT_INSTALLED_HEADERS)
  message(FATAL_ERROR "No public headers found in orc-rt FILE_SET HEADERS.")
endif()

string(REPLACE "${CMAKE_CURRENT_SOURCE_DIR}/" ""
  ORC_RT_INSTALLED_HEADERS "${ORC_RT_INSTALLED_HEADERS}")

file(GLOB_RECURSE ORC_RT_DISK_INCLUDES
  RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}"
  CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/*.h")
list(FILTER ORC_RT_DISK_INCLUDES EXCLUDE REGEX "^orc-rt-internal/")

if(NOT ORC_RT_TARGET_POSIX)
  list(REMOVE_ITEM ORC_RT_DISK_INCLUDES
    orc-rt-c/bedrock/host/posix/dlfcn-host.h
    orc-rt/bedrock/sps/DWARFEHFrameRegistrarSPSCI.h)
endif()
if(NOT APPLE)
  list(REMOVE_ITEM ORC_RT_DISK_INCLUDES
    orc-rt/bedrock/sps/StandaloneMachOUnwindInfoRegistrarSPSCI.h)
endif()
if(NOT TARGET orc-rt-connect-socket)
  list(FILTER ORC_RT_DISK_INCLUDES EXCLUDE REGEX "^orc-rt/connect-socket/")
endif()

set(ORC_RT_NOT_INCLUDED ${ORC_RT_DISK_INCLUDES})
list(REMOVE_ITEM ORC_RT_NOT_INCLUDED ${ORC_RT_INSTALLED_HEADERS})

set(ORC_RT_STALE ${ORC_RT_INSTALLED_HEADERS})
if(ORC_RT_DISK_INCLUDES)
  list(REMOVE_ITEM ORC_RT_STALE ${ORC_RT_DISK_INCLUDES})
endif()

if(ORC_RT_NOT_INCLUDED OR ORC_RT_STALE)
  set(_msg "orc-rt public headers are out of sync with ${CMAKE_CURRENT_SOURCE_DIR}.")
  if(ORC_RT_NOT_INCLUDED)
    string(JOIN "\n  " _s ${ORC_RT_NOT_INCLUDED})
    string(APPEND _msg "\nOn disk but not listed:\n  ${_s}")
  endif()
  if(ORC_RT_STALE)
    string(JOIN "\n  " _s ${ORC_RT_STALE})
    string(APPEND _msg "\nListed but not on disk:\n  ${_s}")
  endif()
  message(FATAL_ERROR "${_msg}")
endif()
