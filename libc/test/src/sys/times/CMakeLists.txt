add_libc_testsuite(libc-sys-times-tests)

add_libc_test(
  times_test
  SUITE
    libc-sys-times-tests
  SRCS
    times_test.cpp
  DEPENDS
    libc.hdr.types.clock_t
    libc.hdr.errno_macros
    libc.hdr.types.struct_tms
    libc.include.sys_times
    libc.src.__support.common
    libc.src.sys.times.times
    libc.test.UnitTest.ErrnoSetterMatcher
    libc.test.UnitTest.ErrnoCheckingTest
)
