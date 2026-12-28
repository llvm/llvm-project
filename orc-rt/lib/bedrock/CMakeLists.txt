
add_library(orc-rt-bedrock-objects OBJECT
  BootstrapInfo.cpp
  ExecutorProcessInfo.cpp
  GDBJITRegistrar.cpp
  InProcessControllerAccess.cpp
  LoaderEngine.cpp
  NativeDylibManager.cpp
  Service.cpp
  Session.cpp
  SimpleNativeMemoryMap.cpp
  SimpleSymbolTable.cpp
  TaskDispatcher.cpp
  ThreadPoolTaskDispatcher.cpp
  sps/AllSPSCI.cpp
  sps/CallSPSCI.cpp
  sps/GDBJITRegistrarSPSCI.cpp
  sps/LoaderEngineSPSCI.cpp
  sps/LookupInJITDylibSPS.cpp
  sps/MemoryAccessSPSCI.cpp
  sps/NativeDylibManagerSPSCI.cpp
  sps/SessionSPSCI.cpp
  sps/SimpleNativeMemoryMapSPSCI.cpp
  sps/sys/posix/LoaderEngineDlfcnAdapterSPSCI.cpp
  sys/posix/DlfcnLoaderAdapter.cpp
  sys/posix/LoaderEngineDlfcnAdapter.cpp
)

# Host implementations are composed, not merely selected: a target gets one
# source list per capability it has. POSIX systems share host/posix/, and add
# their OS-specific list on top; Windows shares nothing with them.
#
# A file belongs in a shared list only if it is uniform across every member of
# it. Where a function needs an OS conditional, it moves down into the
# per-OS lists instead of growing an #ifdef here -- or, if it wants to inline,
# becomes a header with per-host definitions under
# include/orc-rt-internal/support/ (see support/host/CacheControl.h and
# support/host/Errno.h).
#
# These live in Bedrock rather than Support because Support is embedded into
# SPIRE, which is JIT-linked on every execution of every JIT'd program. SPIRE
# reaches these services through Bedrock's C API instead of carrying its own
# copy of them.

if(ORC_RT_TARGET_POSIX)
  target_sources(orc-rt-bedrock-objects PRIVATE
    host/posix/DWARFEHFrameRegistrar.cpp
    host/posix/DynamicLibrary.cpp
    host/posix/Memory.cpp
    host/posix/PageSize.cpp
    host/posix/dlfcn-host.cpp
    host/posix/sps/DWARFEHFrameRegistrarSPSCI.cpp
  )
endif()

if(APPLE)
  target_sources(orc-rt-bedrock-objects PRIVATE
    host/darwin/CPUFeatures.cpp
    host/darwin/StandaloneMachOUnwindInfoRegistrar.cpp
    host/darwin/TargetTriple.cpp
    host/darwin/sps/StandaloneMachOUnwindInfoRegistrarSPSCI.cpp
  )
elseif(LINUX)
  target_sources(orc-rt-bedrock-objects PRIVATE
    host/linux/CPUFeatures.cpp
    host/linux/TargetTriple.cpp
  )
elseif(WIN32)
  target_sources(orc-rt-bedrock-objects PRIVATE
    host/windows/DynamicLibrary.cpp
    host/windows/Memory.cpp
    host/windows/CPUFeatures.cpp
    host/windows/PageSize.cpp
    host/windows/TargetTriple.cpp
  )
else()
  message(WARNING
    "orc-rt: no system implementation for ${CMAKE_SYSTEM_NAME}; "
    "add an orc-rt/lib/bedrock/host/<system>/ directory and compose it above")
endif()

target_link_libraries(orc-rt-bedrock-objects
  PUBLIC orc-rt-headers
  PRIVATE orc-rt-compile-options)

# The shipped library: Bedrock's objects plus Support's (Support is never
# shipped on its own).
add_library(orc-rt-bedrock ${ORC_RT_BEDROCK_LIBRARY_TYPE})

target_link_libraries(orc-rt-bedrock
  PUBLIC orc-rt-headers
  PRIVATE $<BUILD_INTERFACE:orc-rt-bedrock-objects>
          $<BUILD_INTERFACE:orc-rt-support-objects>)

# TODO: Use common runtimes infrastructure for output and install paths
install(TARGETS orc-rt-bedrock
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
          COMPONENT OrcRT_Development
  PUBLIC_HEADER DESTINATION include COMPONENT OrcRT_Development
)
