# This file is licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""LLVM libc configuration options.
The canonical list of user options is in 'libc/config/config.json'.
These options are then processed by CMake and turned into preprocessor
definitions. We don't have this logic in Bazel yet but the list of definitions
is discoverable with the following command:

> git grep -hoE '\bLIBC_COPT_\\w*'  -- '*.h' '*.cpp' | sort -u
"""

# This list of definitions is used to customize LLVM libc.
LIBC_CONFIGURE_COMMON_OPTIONS = [
    # Documentation in libc/docs/dev/printf_behavior.rst
    # "LIBC_COPT_FLOAT_TO_STR_NO_SPECIALIZE_LD",
    # "LIBC_COPT_FLOAT_TO_STR_USE_DYADIC_FLOAT",
    # "LIBC_COPT_FLOAT_TO_STR_USE_DYADIC_FLOAT_LD",
    # "LIBC_COPT_FLOAT_TO_STR_USE_INT_CALC",
    # "LIBC_COPT_FLOAT_TO_STR_USE_MEGA_LONG_DOUBLE_TABLE",

    # Documentation in libc/src/string/memory_utils/...
    # "LIBC_COPT_MEMCPY_USE_EMBEDDED_TINY",
    # "LIBC_COPT_MEMCPY_X86_USE_REPMOVSB_FROM_SIZE",
    "LIBC_COPT_MEMCPY_X86_USE_NTA_STORES",
    "LIBC_COPT_MEMCPY_X86_USE_SOFTWARE_PREFETCHING",
    "LIBC_COPT_MEMSET_X86_USE_SOFTWARE_PREFETCHING",

    # Documentation in libc/docs/dev/printf_behavior.rst
    # "LIBC_COPT_PRINTF_CONV_ATLAS",
    # "LIBC_COPT_PRINTF_DISABLE_FIXED_POINT",
    # "LIBC_COPT_PRINTF_DISABLE_FLOAT",
    # "LIBC_COPT_PRINTF_DISABLE_INDEX_MODE",
    "LIBC_COPT_PRINTF_DISABLE_WRITE_INT",
    # "LIBC_COPT_PRINTF_HEX_LONG_DOUBLE",
    # "LIBC_COPT_PRINTF_INDEX_ARR_LEN",
    # "LIBC_COPT_PRINTF_NO_NULLPTR_CHECKS",
    # "LIBC_COPT_SCANF_DISABLE_FLOAT",
    # "LIBC_COPT_SCANF_DISABLE_INDEX_MODE",
    "LIBC_COPT_STRING_LENGTH_IMPL=clang_vector",
    "LIBC_COPT_FIND_FIRST_CHARACTER_IMPL=clang_vector",
    "LIBC_COPT_STRCMP_IMPL=clang_vector",
    "LIBC_COPT_STRSTR_TABLE",
    # "LIBC_COPT_STRTOFLOAT_DISABLE_CLINGER_FAST_PATH",
    # "LIBC_COPT_STRTOFLOAT_DISABLE_EISEL_LEMIRE",
    # "LIBC_COPT_STRTOFLOAT_DISABLE_SIMPLE_DECIMAL_CONVERSION",

    # Documentation in libc/src/__support/libc_assert.h
    # "LIBC_COPT_USE_C_ASSERT",

    # Documentation in libc/docs/configure.rst
    "LIBC_THREAD_MODE=LIBC_THREAD_MODE_PLATFORM",

    # Documentation in libc/src/__support/time/monotonicity.h
    "LIBC_COPT_TIMEOUT_ENSURE_MONOTONICITY",

    # Documentation in libc/src/__support/FPUtil/FEnvImpl.h
    # "LIBC_MATH_UNDERFLOW_BOUNDARY=LIBC_MATH_UNDERFLOW_BOUNDARY_DEFAULT",
]

LIBC_CONFIGURE_OVERLAY_OPTIONS = [
    # Documentation in libc/docs/dev/printf_behavior.rst
    "LIBC_COPT_STDIO_USE_SYSTEM_FILE",

    # Documentation in libc/src/__support/libc_errno.h
    "LIBC_ERRNO_MODE=LIBC_ERRNO_MODE_SYSTEM_INLINE",
]

LIBC_CONFIGURE_FULL_BUILD_OPTIONS = [
    # Documentation in libc/src/__support/libc_errno.h
    "LIBC_ERRNO_MODE=LIBC_ERRNO_MODE_THREAD_LOCAL",

    # Provide GNU-compatible aliases (e.g. __errno_location).
    "LIBC_COPT_PROVIDE_GNU_ALIASES",

    # Defined for targets which support threads.
    "LIBC_COPT_SUPPORT_THREADS",
]

LIBC_CONFIGURE_OPTIONS = LIBC_CONFIGURE_COMMON_OPTIONS + select({
    Label(":full_build"): LIBC_CONFIGURE_FULL_BUILD_OPTIONS,
    "//conditions:default": LIBC_CONFIGURE_OVERLAY_OPTIONS,
})
