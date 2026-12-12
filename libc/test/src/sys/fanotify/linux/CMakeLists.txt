add_libc_testsuite(libc-sys-fanotify-tests)

add_libc_test(
  fanotify_init_test
  SUITE
    libc-sys-fanotify-tests
  SRCS
    fanotify_init_test.cpp
  DEPENDS
    libc.hdr.errno_macros
    libc.hdr.fcntl_macros
    libc.src.__support.CPP.scope
    libc.src.fcntl.fcntl
    libc.src.sys.fanotify.fanotify_init
    libc.src.unistd.close
    libc.test.UnitTest.ErrnoCheckingTest
    libc.test.UnitTest.ErrnoSetterMatcher
)

