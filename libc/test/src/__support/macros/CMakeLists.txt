add_libc_testsuite(libc-support-macros-tests PARENT libc-support-tests)

add_libc_test(
  optimization_test
  SUITE
    libc-support-macros-tests
  SRCS
    optimization_test.cpp
  DEPENDS
    libc.src.__support.CPP.optional
    libc.src.__support.CPP.type_traits
    libc.src.__support.macros.optimization
)
