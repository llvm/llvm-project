add_libc_test(
  timeout_test
  SUITE libc-support-time-tests
  SRCS timeout_test.cpp
  DEPENDS
    libc.hdr.time_macros
    libc.hdr.types.clockid_t
    libc.src.__support.CPP.expected
    libc.src.__support.CPP.optional
    libc.src.__support.time.abs_timeout
    libc.src.__support.time.clock_conversion
    libc.src.__support.time.monotonicity
)
