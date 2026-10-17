#!/usr/bin/env bash
#===-- build-gnustep.sh - Build a GNUstep stack for LLDB's tests ---------===##
#
# Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
#===----------------------------------------------------------------------===##
#
# Builds the GNUstep libobjc2 runtime into an install prefix, for configuring
# LLDB with
#
#   -DLLDB_TEST_OBJC_GNUSTEP=ON
#   -DLLDB_TEST_OBJC_GNUSTEP_DIR=<prefix>
#
# The version is pinned so that a change in libobjc2 does not show up as an
# LLDB failure. Distributions package libobjc2 rarely and at varying
# versions. Building it needs a compiler, CMake, Ninja and git.
#
# Usage: build-gnustep.sh <prefix> [<work-dir>]
#   CC and CXX select the compiler (default: clang, clang++).
#   JOBS sets the build parallelism (default: nproc).
#
#===----------------------------------------------------------------------===##

set -euo pipefail

PREFIX=${1:?usage: build-gnustep.sh <prefix> [<work-dir>]}
WORK=${2:-$(mktemp -d)}
CC=${CC:-clang}
CXX=${CXX:-clang++}
JOBS=${JOBS:-$(nproc)}

# libobjc2 v2.3 and the robin-map v1.4.0 it builds with.
LIBOBJC2_COMMIT=e877e782fb965c4e870d2ecf6aff58dddc6290ae
ROBIN_MAP_COMMIT=4ec1bf19c6a96125ea22062f38c2cf5b958e448e

mkdir -p "$PREFIX" "$WORK"
PREFIX=$(cd "$PREFIX" && pwd)
WORK=$(cd "$WORK" && pwd)

fetch() { # <owner/repo> <commit> <dir>
  rm -rf "$3"
  git init -q "$3"
  git -C "$3" fetch -q --depth 1 "https://github.com/$1.git" "$2"
  git -C "$3" checkout -q FETCH_HEAD
}

echo "== libobjc2"
fetch gnustep/libobjc2 "$LIBOBJC2_COMMIT" "$WORK/libobjc2"
# Without a robin-map it can find, libobjc2's CMake downloads one by tag at
# configure time. Supply the pinned one and forbid any other download.
fetch Tessil/robin-map "$ROBIN_MAP_COMMIT" "$WORK/robin-map"
cmake -G Ninja -S "$WORK/libobjc2" -B "$WORK/libobjc2/build" \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_C_COMPILER="$CC" -DCMAKE_CXX_COMPILER="$CXX" \
  -DCMAKE_INSTALL_PREFIX="$PREFIX" \
  -DFETCHCONTENT_SOURCE_DIR_ROBINMAP="$WORK/robin-map" \
  -DFETCHCONTENT_FULLY_DISCONNECTED=ON \
  -DGNUSTEP_INSTALL_TYPE=NONE \
  -DTESTS=OFF
ninja -C "$WORK/libobjc2/build" -j "$JOBS" install

fail() {
  echo "error: $*" >&2
  exit 1
}

# The tests find the runtime by its loader entry point; check for it rather
# than discover a broken prefix as skipped tests.
nm -D --defined-only "$PREFIX/lib/libobjc.so" | grep -w __objc_load > /dev/null ||
  fail "libobjc.so does not export __objc_load"
echo "== GNUstep installed in $PREFIX"
