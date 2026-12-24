add_libc_test(
  error_to_string_test
  SUITE
    libc-support-tests
  SRCS
    error_to_string_test.cpp
  DEPENDS
    libc.hdr.types.size_t
    libc.src.__support.CPP.limits
    libc.src.__support.CPP.string_view
    libc.src.__support.StringUtil.error_to_string
    libc.src.__support.StringUtil.platform_errors
    libc.src.__support.integer_to_string
)

# Only Linux has the real-time signals that signal_to_string needs.
if(LIBC_TARGET_OS_IS_LINUX AND
    TARGET libc.src.__support.StringUtil.signal_to_string)
  add_libc_test(
    signal_to_string_test
    SUITE
      libc-support-tests
    SRCS
      signal_to_string_test.cpp
    DEPENDS
      libc.hdr.signal_macros
      libc.hdr.types.size_t
      libc.src.__support.CPP.limits
      libc.src.__support.StringUtil.signal_to_string
      libc.src.__support.integer_to_string
  )
endif()
