! RUN: split-file %s %t
! RUN: cmake -Dmodule=%S/../cmake/modules/FlangRTIntrospection.cmake \
! RUN:   -Dtarget=aarch64-unknown-linux-gnu -Dexpected=ON -P %t/check.cmake
! RUN: cmake -Dmodule=%S/../cmake/modules/FlangRTIntrospection.cmake \
! RUN:   -Dtarget=powerpc64le-unknown-linux-gnu -Dfortran_target=x86_64-unknown-linux-gnu \
! RUN:   -Dcross=ON -Dprocessor=powerpc64le -Dexpected=ON -P %t/check.cmake
! RUN: cmake -Dmodule=%S/../cmake/modules/FlangRTIntrospection.cmake \
! RUN:   -Dtarget=aarch64-unknown-linux-gnu -Doverride=OFF -Dexpected=OFF -P %t/check.cmake
! RUN: cmake -Dmodule=%S/../cmake/modules/FlangRTIntrospection.cmake \
! RUN:   -Dtarget=powerpc64le-unknown-linux-gnu -Doverride=ON -Dexpected=ON -P %t/check.cmake
! RUN: cmake -Dmodule=%S/../cmake/modules/FlangRTIntrospection.cmake \
! RUN:   -Dtarget=aarch64-unknown-linux-gnu -Dold_probe=ON -Dexpected=OFF -P %t/check.cmake
! RUN: cmake -Dmodule=%S/../cmake/modules/FlangRTIntrospection.cmake \
! RUN:   -Dtarget=aarch64-unknown-linux-gnu -Dfortran_target=powerpc64le-unknown-linux-gnu \
! RUN:   -Dmath_lib=libquadmath -Dexpected=OFF -Dexpect_probe=ON -P %t/check.cmake
! RUN: cmake -Dmodule=%S/../cmake/modules/FlangRTIntrospection.cmake \
! RUN:   -Dtarget=x86_64-unknown-linux-gnu -Dcross=ON -Dprocessor=powerpc64le \
! RUN:   -Dexpected=OFF -Dexpect_probe=ON -P %t/check.cmake
! RUN: cmake -Dmodule=%S/../cmake/modules/FlangRTIntrospection.cmake \
! RUN:   -Dtarget=powerpc64le-unknown-linux-gnu -Dcross=ON -Dprocessor=aarch64 \
! RUN:   -Dexpected=ON -P %t/check.cmake
! RUN: cmake -Dmodule=%S/../cmake/modules/FlangRTIntrospection.cmake \
! RUN:   -Dtarget=x86_64-unknown-linux-gnu -Dhost=x86_64-unknown-linux-gnu \
! RUN:   -Dcross=ON -Dexpected=OFF -Dexpect_probe=ON -P %t/check.cmake
! RUN: cmake -Dmodule=%S/../cmake/modules/FlangRTIntrospection.cmake \
! RUN:   -Dtarget=powerpc64le-unknown-linux-gnu -Dcompiler=fakeflang -Dmath_lib=libquadmath \
! RUN:   -Dexpected=ON -P %t/check.cmake
! RUN: cmake -Dmodule=%S/../cmake/modules/FlangRTIntrospection.cmake \
! RUN:   -Dtarget=powerpc64le-unknown-linux-gnu -Dcompiler=fakeflang \
! RUN:   -Dhost=powerpc64le-unknown-linux-gnu -Dldbl113=ON -Dexpected=ON -P %t/check.cmake
! RUN: cmake -Dmodule=%S/../cmake/modules/FlangRTIntrospection.cmake \
! RUN:   -Dtarget=powerpc64le-unknown-linux-gnu -Dcompiler=fakeflang \
! RUN:   -Dhost=x86_64-unknown-linux-gnu -Dldbl113=ON \
! RUN:   -Dexpected=OFF -Dexpect_probe=ON -P %t/check.cmake

!--- check.cmake
cmake_minimum_required(VERSION 3.20)
include("${module}")

if (NOT compiler)
  set(compiler flang)
endif ()
set(CMAKE_Fortran_COMPILER "/test/${compiler}")
set(CMAKE_Fortran_COMPILER_TARGET "${fortran_target}")
set(CMAKE_CROSSCOMPILING "${cross}")
set(CMAKE_SYSTEM_PROCESSOR "${processor}")
set(LLVM_DEFAULT_TARGET_TRIPLE "${target}")
set(LLVM_HOST_TRIPLE "${host}")
set(FLANG_RUNTIME_F128_MATH_LIB "${math_lib}")
set(HAVE_LDBL_MANT_DIG_113 "${ldbl113}")
if (DEFINED override)
  set(FORTRAN_SUPPORTS_REAL16 "${override}" CACHE BOOL "Explicit setting")
elseif (old_probe)
  set(FORTRAN_SUPPORTS_REAL16 OFF CACHE INTERNAL "Test FORTRAN_SUPPORTS_REAL16")
endif ()

macro(check_fortran_source_compiles source result)
  set(probed ON PARENT_SCOPE)
  set(${result} OFF CACHE INTERNAL "Test FORTRAN_SUPPORTS_REAL16")
endmacro()

check_fortran_quadmath_support()
if ((expected AND NOT FORTRAN_SUPPORTS_REAL16) OR
    (NOT expected AND FORTRAN_SUPPORTS_REAL16))
  message(FATAL_ERROR "Unexpected REAL(16) result: ${FORTRAN_SUPPORTS_REAL16}")
endif ()
if ((expect_probe AND NOT probed) OR (NOT expect_probe AND probed))
  message(FATAL_ERROR "Unexpected Fortran compiler probe: ${probed}")
endif ()
