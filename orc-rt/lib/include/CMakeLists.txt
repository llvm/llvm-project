# Internal headers shared across orc-rt libraries, tools, and tests.
#
# Lives outside orc-rt/include/ and is linked PRIVATEly only by internal object,
# tool, and test targets (never PUBLICly by shipped libraries and never
# installed), so external consumers and public headers cannot include them.
add_library(orc-rt-internal-headers INTERFACE)
target_sources(orc-rt-internal-headers
  INTERFACE
    FILE_SET HEADERS
    BASE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}
    FILES
      orc-rt-internal/bedrock/GDBJITRegistrar.h
      orc-rt-internal/bedrock/TargetDetails.h
      orc-rt-internal/bedrock/host/CPUFeatures.h
      orc-rt-internal/bedrock/host/DynamicLibrary.h
      orc-rt-internal/bedrock/host/Memory.h
      orc-rt-internal/bedrock/host/PageSize.h
      orc-rt-internal/bedrock/host/TargetTriple.h
      orc-rt-internal/support/Endian.h
      orc-rt-internal/support/Environment.h
      orc-rt-internal/support/StringExtras.h
      orc-rt-internal/support/host/CacheControl.h
      orc-rt-internal/support/host/Errno.h
      orc-rt-internal/tools/OptionParser.h
)

if(ORC_RT_TARGET_POSIX)
  target_sources(orc-rt-internal-headers
    INTERFACE
      FILE_SET HEADERS
      FILES
        orc-rt-internal/bedrock/host/posix/DWARFEHFrameRegistrar.h
  )
endif()

if(APPLE)
  target_sources(orc-rt-internal-headers
    INTERFACE
      FILE_SET HEADERS
      FILES
        orc-rt-internal/bedrock/host/darwin/StandaloneMachOUnwindInfoRegistrar.h
  )
endif()

if(WIN32)
  target_sources(orc-rt-internal-headers
    INTERFACE
      FILE_SET HEADERS
      FILES
        orc-rt-internal/support/host/WinErrorToORCError.h
  )
endif()
