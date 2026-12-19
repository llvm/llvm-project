#===-- lib/openmp/CMakeLists.txt --------------------------------------------===#
#
# Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
#===------------------------------------------------------------------------===#

add_flangrt_library(flang_rt.openmp STATIC SHARED
  omp_alloc.cpp
  omp_util.cpp
  INSTALL_WITH_TOOLCHAIN
)

# The omp_* entry points used by this library are resolved when the application
# is linked with -fopenmp; only the Flang runtime is a build-time dependency.
if (TARGET flang_rt.openmp.static)
  target_link_libraries(flang_rt.openmp.static PUBLIC flang_rt.runtime.static)
endif ()
if (TARGET flang_rt.openmp.shared)
  target_link_libraries(flang_rt.openmp.shared PUBLIC flang_rt.runtime.shared)
endif ()
