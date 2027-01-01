# Support: general-purpose utilities shared by the libraries that ship. Bedrock
# embeds this library, and SPIRE will too.
#
# Support has no per-host sources, and should stay that way: SPIRE is
# JIT-linked on every execution of every JIT'd program, so every object here is
# weight it may have to carry. Host wrappers with out-of-line implementations
# belong to Bedrock, which SPIRE reaches through the C API instead. Where a
# host wrapper is small enough to inline, it becomes a header under
# include/orc-rt-internal/support/ (see support/host/CacheControl.h,
# support/host/Errno.h and support/Environment.h).

# Support is always an object library: it is embedded into the libraries that
# ship, never shipped on its own.
add_library(orc-rt-support-objects OBJECT
  Error.cpp
  Logging.cpp
  RTTI.cpp
)

# The printf logging backend needs a runtime implementation; the none backend
# is header-only and the os_log backend is not yet implemented.
if(ORC_RT_LOG_BACKEND STREQUAL "printf")
  target_sources(orc-rt-support-objects PRIVATE Logging_printf.cpp)
elseif(ORC_RT_LOG_BACKEND STREQUAL "os_log")
  target_sources(orc-rt-support-objects PRIVATE Logging_oslog.cpp)
endif()

target_link_libraries(orc-rt-support-objects
  PUBLIC orc-rt-headers
  PRIVATE orc-rt-compile-options)
