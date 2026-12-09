add_libc_testsuite(libc-fputil-tests PARENT libc-support-tests)

add_fp_unittest(
  dyadic_float_test
  NEED_MPFR
  SUITE
    libc-fputil-tests
  SRCS
    dyadic_float_test.cpp
  DEPENDS
    libc.hdr.fenv_macros
    libc.src.__support.FPUtil.dyadic_float
    libc.src.__support.FPUtil.fp_bits
    libc.src.__support.macros.properties.types
  COMPILE_OPTIONS
    # Prevent constant folding with a default rounding mode.
    "-frounding-math"
)

add_libc_test(
  fpbits_test
  SUITE
    libc-fputil-tests
  SRCS
    fpbits_test.cpp
  DEPENDS
    libc.src.__support.FPUtil.fp_bits
    libc.src.__support.FPUtil.fpbits_str
    libc.src.__support.integer_literals
    libc.src.__support.macros.properties.types
    libc.src.__support.sign
)

add_fp_unittest(
  except_value_utils_test
  SUITE
    libc-fputil-tests
  SRCS
    except_value_utils_test.cpp
  DEPENDS
    libc.hdr.errno_macros
    libc.hdr.fenv_macros
    libc.hdr.math_macros
    libc.src.__support.FPUtil.bfloat16
    libc.src.__support.FPUtil.except_value_utils
    libc.src.__support.FPUtil.fenv_impl
    libc.src.__support.FPUtil.fp_bits
    libc.src.__support.libc_errno
    libc.src.__support.macros.attributes
    libc.src.__support.macros.config
    libc.src.__support.macros.properties.types
    libc.src.__support.sign
)

add_fp_unittest(
  fp_bitwise_test
  SUITE
    libc-fputil-tests
  SRCS
    fp_bitwise_test.cpp
  DEPENDS
    libc.src.__support.FPUtil.bfloat16
    libc.src.__support.FPUtil.fp_bits
    libc.src.__support.FPUtil.fp_bitwise
    libc.src.__support.macros.properties.types
)

add_fp_unittest(
  multiply_add_test
  SUITE
    libc-fputil-tests
  SRCS
    multiply_add_test.cpp
  DEPENDS
    libc.src.__support.FPUtil.double_double
    libc.src.__support.FPUtil.dyadic_float
    libc.src.__support.FPUtil.multiply_add
    libc.src.__support.frac128
)

add_fp_unittest(
  polyeval_test
  SUITE
    libc-fputil-tests
  SRCS
    polyeval_test.cpp
  DEPENDS
    libc.src.__support.FPUtil.double_double
    libc.src.__support.FPUtil.dyadic_float
    libc.src.__support.FPUtil.multiply_add
    libc.src.__support.FPUtil.polyeval
    libc.src.__support.frac128
)

add_fp_unittest(
  rounding_mode_test
  SUITE
    libc-fputil-tests
  SRCS
    rounding_mode_test.cpp
  DEPENDS
    libc.src.__support.FPUtil.rounding_mode
)

add_fp_unittest(
  double_double_test
  SUITE
    libc-fputil-tests
  SRCS
    double_double_test.cpp
  DEPENDS
    libc.src.__support.FPUtil.double_double
    libc.src.__support.macros.config
    libc.src.__support.macros.optimization
)

add_fp_unittest(
  float128_test
  SUITE
    libc-fputil-tests
  SRCS
    float128_test.cpp
  DEPENDS
    libc.hdr.limits_macros
    libc.src.__support.FPUtil.fenv_impl
    libc.src.__support.FPUtil.float128
    libc.src.__support.macros.properties.types
)

add_fp_unittest(
  float80_test
  NEED_MPFR_F80
  SUITE
    libc-fputil-tests
  SRCS
    float80_test.cpp
  DEPENDS
    libc.hdr.limits_macros
    libc.src.__support.FPUtil.fenv_impl
    libc.src.__support.FPUtil.float80
)

# TODO: Temporally disable bfloat16 test until MPCommon target is updated
# https://github.com/llvm/llvm-project/pull/149678
if(LLVM_LIBC_FULL_BUILD)
  return()
endif()

add_fp_unittest(
  bfloat16_test
  NEED_MPFR
  SUITE
    libc-fputil-tests
  SRCS
    bfloat16_test.cpp
  DEPENDS
    libc.src.__support.FPUtil.bfloat16
)

add_fp_unittest(
  float16_mpfr_test
  NEED_MPFR
  SUITE
    libc-fputil-tests
  SRCS
    float16_mpfr_test.cpp
  DEPENDS
    libc.src.__support.FPUtil.fp_bits
    libc.src.__support.macros.properties.types
  COMPILE_OPTIONS
    # Prevent constant folding with a default rounding mode.
    "-frounding-math"
)

add_fp_unittest(
  comparison_operations_test
  SUITE
    libc-fputil-tests
  SRCS
    comparison_operations_test.cpp
  DEPENDS
    libc.src.__support.FPUtil.bfloat16
    libc.src.__support.FPUtil.comparison_operations
    libc.src.__support.macros.properties.types
)

add_fp_unittest(
  is_integer_test
  SUITE
    libc-fputil-tests
  SRCS
    is_integer_test.cpp
  DEPENDS
    libc.src.__support.FPUtil.bfloat16
    libc.src.__support.FPUtil.float128
    libc.src.__support.FPUtil.fp_bits
    libc.src.__support.FPUtil.is_integer
    libc.src.__support.macros.properties.types
)
