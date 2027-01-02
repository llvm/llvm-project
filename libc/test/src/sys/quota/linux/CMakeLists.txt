add_libc_testsuite(libc-sys-quota-tests)

add_libc_test(
  quotactl_test
  SUITE
    libc-sys-quota-tests
  SRCS
    quotactl_test.cpp
  DEPENDS
    libc.hdr.errno_macros
    libc.hdr.sys_quota_macros
    libc.hdr.types.caddr_t
    libc.src.sys.quota.quotactl
    libc.test.UnitTest.ErrnoCheckingTest
)
