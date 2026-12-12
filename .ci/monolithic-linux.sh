#!/usr/bin/env bash
#===----------------------------------------------------------------------===##
#
# Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
#===----------------------------------------------------------------------===##

#
# This script performs a monolithic build of the monorepo and runs the tests of
# most projects on Linux.
#

source .ci/utils.sh

INSTALL_DIR="${BUILD_DIR}/install"

mkdir -p artifacts/reproducers

# Make sure any clang reproducers will end up as artifacts
export CLANG_CRASH_DIAGNOSTICS_DIR=`realpath artifacts/reproducers`

projects="${1}"
targets="${2}"
runtimes="${3}"
runtime_targets="${4}"
runtime_targets_needs_reconfig="${5}"

lit_args="-v --xunit-xml-output ${BUILD_DIR}/test-results.xml --use-unique-output-file-name --timeout=1200 --time-tests --succinct"

runtime_cmake_args=()
if [[ " ${runtime_targets} " == *" check-libclc "* ]]; then
  runtime_cmake_args+=(
    -D RUNTIMES_amdgcn-amd-amdhsa-llvm_LLVM_ENABLE_RUNTIMES=libclc
    -D LLVM_RUNTIME_TARGETS="default;amdgcn-amd-amdhsa-llvm"
  )
fi

if [[ " ${runtime_targets} " == *" check-libc "* ]]; then
  libc_kernel_headers="/usr/include"
  if [[ -d "/usr/include/$(uname -m)-linux-gnu" ]]; then
    libc_kernel_headers="${libc_kernel_headers};/usr/include/$(uname -m)-linux-gnu"
  fi
  runtime_cmake_args+=(
    -D LLVM_LIBC_FULL_BUILD=ON
    -D LLVM_LIBC_ENABLE_LINTING=ON
    -D LIBC_TEST_SKIP_DEATH_TESTS=ON
    -D LIBC_TEST_SKIP_SHARED_TESTS=ON
    -D LIBC_KERNEL_HEADERS="${libc_kernel_headers}"
  )
  runtime_targets="${runtime_targets} libc-lint"
fi

start-group "CMake"

# Set the system llvm-symbolizer as preferred.
export LLVM_SYMBOLIZER_PATH=`which llvm-symbolizer`
[[ ! -f "${LLVM_SYMBOLIZER_PATH}" ]] && echo "llvm-symbolizer not found!"

# Set up all runtimes either way. libcxx is a dependency of LLDB.
# It will not be built unless it is used.
cmake -S "${MONOREPO_ROOT}"/llvm -B "${BUILD_DIR}" \
      -D LLVM_ENABLE_PROJECTS="${projects}" \
      -D LLVM_ENABLE_RUNTIMES="${runtimes}" \
      -G Ninja \
      -D CMAKE_PREFIX_PATH="${HOME}/.local" \
      -D CMAKE_BUILD_TYPE=Release \
      -D LLVM_ENABLE_ASSERTIONS=ON \
      -D LLVM_BUILD_EXAMPLES=ON \
      -D COMPILER_RT_BUILD_LIBFUZZER=OFF \
      -D LLVM_LIT_ARGS="${lit_args}" \
      -D LLVM_ENABLE_LLD=ON \
      -D CMAKE_CXX_FLAGS=-gmlt \
      -D CMAKE_C_COMPILER_LAUNCHER=sccache \
      -D CMAKE_CXX_COMPILER_LAUNCHER=sccache \
      -D CMAKE_DISABLE_PRECOMPILE_HEADERS=ON \
      -D LIBCXX_CXX_ABI=libcxxabi \
      -D MLIR_ENABLE_BINDINGS_PYTHON=ON \
      -D LLDB_ENABLE_PYTHON=ON \
      -D LLDB_ENFORCE_STRICT_TEST_REQUIREMENTS=ON \
      -D CMAKE_INSTALL_PREFIX="${INSTALL_DIR}" \
      -D CMAKE_EXE_LINKER_FLAGS="-no-pie" \
      -D LLVM_ENABLE_WERROR=ON \
      -D LLVM_BINUTILS_INCDIR=/usr \
      "${runtime_cmake_args[@]}"

start-group "ninja"

if [[ -n "${targets}" ]]; then
  # Targets are not escaped as they are passed as separate arguments.
  ninja -C "${BUILD_DIR}" -k 0 ${targets} |& tee ninja.log
  cp ${BUILD_DIR}/.ninja_log ninja.ninja_log
fi

if [[ -n "${runtime_targets}" ]]; then
  start-group "ninja Runtimes"

  ninja -C "${BUILD_DIR}" ${runtime_targets} |& tee ninja_runtimes.log
  cp ${BUILD_DIR}/.ninja_log ninja_runtimes.ninja_log
fi

# Compiling runtimes with just-built Clang and running their tests
# as an additional testing for Clang.
if [[ -n "${runtime_targets_needs_reconfig}" ]]; then
  start-group "CMake Runtimes C++26"

  cmake \
    -D LIBCXX_TEST_PARAMS="std=c++26" \
    -D LIBCXXABI_TEST_PARAMS="std=c++26" \
    "${BUILD_DIR}"

  start-group "ninja Runtimes C++26"

  ninja -C "${BUILD_DIR}" ${runtime_targets_needs_reconfig} \
    |& tee ninja_runtimes_needs_reconfig1.log
  cp ${BUILD_DIR}/.ninja_log ninja_runtimes_needs_reconig.ninja_log

  start-group "CMake Runtimes Clang Modules"

  cmake \
    -D LIBCXX_TEST_PARAMS="enable_modules=clang" \
    -D LIBCXXABI_TEST_PARAMS="enable_modules=clang" \
    "${BUILD_DIR}"

  start-group "ninja Runtimes Clang Modules"

  ninja -C "${BUILD_DIR}" ${runtime_targets_needs_reconfig} \
    |& tee ninja_runtimes_needs_reconfig2.log
  cp ${BUILD_DIR}/.ninja_log ninja_runtimes_needs_reconfig2.ninja_log
fi

start-group "Check Build Dependencies"

# Run after building so Ninja has recorded the compiler dependencies.
# Include check targets, whose dependencies may be excluded from all.
ninja -C "${BUILD_DIR}" -t missingdeps all \
  ${targets} ${runtime_targets} ${runtime_targets_needs_reconfig} \
  |& tee ninja_missingdeps.log
