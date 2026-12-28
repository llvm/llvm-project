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
