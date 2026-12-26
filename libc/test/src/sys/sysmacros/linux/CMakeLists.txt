add_libc_testsuite(libc-sys-sysmacros-tests)

add_libc_test(
  sysmacros_test
  SUITE
    libc-sys-sysmacros-tests
  SRCS
    sysmacros_test.cpp
  DEPENDS
    libc.hdr.types.dev_t
    libc.include.llvm-libc-macros.sys_sysmacros_macros
    libc.src.sys.sysmacros.gnu_dev_makedev
    libc.src.sys.sysmacros.gnu_dev_major
    libc.src.sys.sysmacros.gnu_dev_minor
)
