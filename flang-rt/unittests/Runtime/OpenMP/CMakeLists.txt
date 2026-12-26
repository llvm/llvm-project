#===-- unittests/Runtime/OpenMP/CMakeLists.txt -----------------------------===#
#
# Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
#===------------------------------------------------------------------------===#

# The tests provide their own definitions of the omp_* device memory routines,
# so they do not need an OpenMP or offload runtime.
add_flangrt_unittest(FlangOpenMPRuntimeTests
  Allocator.cpp
  PointerDeviceMap.cpp
)

target_link_libraries(FlangOpenMPRuntimeTests
  PRIVATE
  flang_rt.openmp.default
)
