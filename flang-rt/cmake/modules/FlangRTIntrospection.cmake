include(CMakePushCheckState)
include(CheckFortranSourceCompiles)

# Check whether the Fortran compiler supports real(16).
#
# Implementation notes:
#
#  * FORTRAN_SUPPORTS_REAL16 can be set externally to override detection.
#
#  * cmake_push_check_state/cmake_pop_check_state is insufficient to isolate
#    a compiler introspection environment, see
#    https://gitlab.kitware.com/cmake/cmake/-/issues/27419
#    Additionally wrap it in a function namespace.
#
function (check_fortran_quadmath_support)
  if (DEFINED FORTRAN_SUPPORTS_REAL16)
    return ()
  endif ()

  if (CMAKE_Fortran_COMPILER_TARGET)
    set(target "${CMAKE_Fortran_COMPILER_TARGET}")
  elseif (CMAKE_CROSSCOMPILING AND CMAKE_SYSTEM_PROCESSOR)
    set(target "${CMAKE_SYSTEM_PROCESSOR}")
  elseif (CMAKE_CROSSCOMPILING AND
          LLVM_DEFAULT_TARGET_TRIPLE STREQUAL LLVM_HOST_TRIPLE)
    # The runtimes triple can default to the host in a cross build.
    set(target "")
  else ()
    set(target "${LLVM_DEFAULT_TARGET_TRIPLE}")
  endif ()

  # fakeflang cannot probe the compiler until the actual Flang has been built.
  cmake_path(GET CMAKE_Fortran_COMPILER STEM compiler_name)
  if (target MATCHES "^(aarch64|x86_64)(-|$)" OR
      (compiler_name STREQUAL "fakeflang" AND
       (FLANG_RUNTIME_F128_MATH_LIB OR
        (target STREQUAL LLVM_HOST_TRIPLE AND HAVE_LDBL_MANT_DIG_113))))
    set(FORTRAN_SUPPORTS_REAL16 ON PARENT_SCOPE)
    return ()
  endif ()

  cmake_push_check_state(RESET)
  set(CMAKE_REQUIRED_FLAGS "-ffree-form")
  set(CMAKE_TRY_COMPILE_TARGET_TYPE "STATIC_LIBRARY") # Skip link step
  check_fortran_source_compiles([[
      subroutine test_quadmath
        real(16) :: var1
      end
    ]]
    FORTRAN_SUPPORTS_REAL16
  )
  cmake_pop_check_state()
endfunction ()

