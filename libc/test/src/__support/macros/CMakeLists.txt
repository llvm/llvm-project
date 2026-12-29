add_libc_testsuite(libc-macros-tests PARENT libc-support-tests)

add_fp_unittest(
  optimization_test
  SUITE
    libc-macros-tests
  SRCS
    optimization_test.cpp
  DEPENDS
    libc.hdr.fenv_macros
    libc.hdr.math_macros
    libc.src.__support.FPUtil.fenv_impl
    libc.src.__support.macros.attributes
    libc.src.__support.macros.config
    libc.src.__support.macros.optimization
    libc.src.__support.macros.properties.compiler
)
