#===--------------------------------------------------------------------===//
#
# Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for details.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
#===--------------------------------------------------------------------===//

# Header-only support library for runtimes (runtimes/support).
if(NOT TARGET llvm-runtimes-support)
  add_library(llvm-runtimes-support INTERFACE)
  target_include_directories(llvm-runtimes-support INTERFACE
    ${CMAKE_CURRENT_LIST_DIR}/../../runtimes/support/include)
  target_compile_features(llvm-runtimes-support INTERFACE cxx_std_17)
endif()
