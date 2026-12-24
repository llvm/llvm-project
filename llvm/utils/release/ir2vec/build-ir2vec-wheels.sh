#!/usr/bin/env bash
#===-- build-ir2vec-wheels.sh - Build manylinux wheels for the ir2vec bindings -===#
#
# Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
#===------------------------------------------------------------------------===#
#
# Builds the `ir2vec` Python wheels (llvm/tools/llvm-ir2vec/Bindings) from an
# llvm-project source tree. LLVM is configured once with a minimal
# configuration, then the extension module is rebuilt for every requested
# CPython and packaged into a wheel (one wheel per Python version).
#
# Intended to run inside a manylinux container (see
# .github/workflows/release-ir2vec-wheels.yml), but it also works on any Linux
# host with CPython installations laid out like /opt/python/cpXY-cpXY/ when
# --skip-auditwheel is given.
#
# Usage:
#   build-ir2vec-wheels.sh [--version VER] [--pythons "cp311-cp311 ..."]
#       [--python-root DIR] [--src DIR] [--build-dir DIR] [--out-dir DIR]
#       [--jobs N] [--plat TAG] [--skip-auditwheel]
#
# VER is a release version such as 25.1.0 or 25.1.0-rc1 (an llvmorg tag without
# the prefix). Its X.Y.Z part must match cmake/Modules/LLVMVersion.cmake. If
# omitted, a development version X.Y.Z.dev0 is built.
#
#===------------------------------------------------------------------------===#

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
VERSION=""
PYTHONS="cp311-cp311 cp312-cp312 cp313-cp313 cp314-cp314 cp315-cp315"
PYTHON_ROOT="/opt/python"
BUILD_DIR=""
OUT_DIR=""
JOBS="$(nproc)"
PLAT="${AUDITWHEEL_PLAT:-manylinux_2_28_$(uname -m)}"  # set by the manylinux images
SKIP_AUDITWHEEL=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --version) VERSION="$2"; shift 2 ;;
    --pythons) PYTHONS="$2"; shift 2 ;;
    --python-root) PYTHON_ROOT="$2"; shift 2 ;;
    --src) SRC="$(cd "$2" && pwd)"; shift 2 ;;
    --build-dir) BUILD_DIR="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --jobs) JOBS="$2"; shift 2 ;;
    --plat) PLAT="$2"; shift 2 ;;
    --skip-auditwheel) SKIP_AUDITWHEEL=1; shift ;;
    -h|--help) sed -n '2,/^#===---.*---===#$/p' "$0" | sed -n '1,30p'; exit 0 ;;
    *) echo "error: unknown argument: $1" >&2; exit 2 ;;
  esac
done

BUILD_DIR="${BUILD_DIR:-$PWD/ir2vec-wheel-build}"
OUT_DIR="${OUT_DIR:-$PWD/ir2vec-wheelhouse}"
mkdir -p "$BUILD_DIR" "$OUT_DIR"
BUILD_DIR="$(cd "$BUILD_DIR" && pwd)"
OUT_DIR="$(cd "$OUT_DIR" && pwd)"

BINDINGS_PKG="Bindings/python"
LLVM_BUILD="$BUILD_DIR/llvm"
RAW_DIR="$BUILD_DIR/raw-wheels"

die() { echo "error: $*" >&2; exit 1; }

# ---------------------------------------------------------------- version ---
read_cmake_version() {
  local f="$SRC/cmake/Modules/LLVMVersion.cmake" part
  for part in MAJOR MINOR PATCH; do
    sed -n "s/^[[:space:]]*set(LLVM_VERSION_${part} \([0-9]*\))/\1/p" "$f" | head -n1
  done | paste -sd.
}

CMAKE_VERSION_XYZ="$(read_cmake_version)"
[[ "$CMAKE_VERSION_XYZ" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] \
  || die "could not read the LLVM version from cmake/Modules/LLVMVersion.cmake"

if [[ -z "$VERSION" ]]; then
  WHEEL_VERSION="${CMAKE_VERSION_XYZ}.dev0"
else
  [[ "$VERSION" =~ ^([0-9]+\.[0-9]+\.[0-9]+)(-rc([0-9]+))?$ ]] \
    || die "version '$VERSION' is not X.Y.Z or X.Y.Z-rcN"
  [[ "${BASH_REMATCH[1]}" == "$CMAKE_VERSION_XYZ" ]] \
    || die "version ${BASH_REMATCH[1]} does not match LLVMVersion.cmake ($CMAKE_VERSION_XYZ)"
  WHEEL_VERSION="${BASH_REMATCH[1]}"
  [[ -n "${BASH_REMATCH[3]}" ]] && WHEEL_VERSION="${WHEEL_VERSION}rc${BASH_REMATCH[3]}"
fi
echo "== ir2vec wheel version: $WHEEL_VERSION"
echo "$WHEEL_VERSION" > "$BUILD_DIR/wheel-version.txt"

# ----------------------------------------------------------- driver tools ---
# cmake, ninja, auditwheel and twine come from a hash-locked venv so the result
# does not depend on whatever the build image happens to ship.
DRIVER_PY="$PYTHON_ROOT/cp312-cp312/bin/python"
[[ -x "$DRIVER_PY" ]] || DRIVER_PY="$(command -v python3)"
DRIVER_VENV="$BUILD_DIR/driver-venv"
if [[ ! -x "$DRIVER_VENV/bin/cmake" ]]; then
  "$DRIVER_PY" -m venv "$DRIVER_VENV"
  "$DRIVER_VENV/bin/python" -m pip install --quiet --require-hashes --no-deps \
    -r "$SCRIPT_DIR/ir2vec-wheel-driver-requirements.txt"
fi
CMAKE="$DRIVER_VENV/bin/cmake"
NINJA="$DRIVER_VENV/bin/ninja"
echo "== cmake $("$CMAKE" --version | head -n1), ninja $("$NINJA" --version)"

# ------------------------------------------------------------ LLVM config ---
configure() {  # configure <python executable> <nanobind cmake dir>
  # Python_*/nanobind variables are cached by FindPython and nanobind; clear
  # them so every iteration of the loop sees its own interpreter.
  "$CMAKE" -G Ninja -S "$SRC/llvm" -B "$LLVM_BUILD" \
    -DCMAKE_MAKE_PROGRAM="$NINJA" \
    -DCMAKE_BUILD_TYPE=Release \
    -DLLVM_ENABLE_PROJECTS= \
    -DLLVM_TARGETS_TO_BUILD=host \
    -DLLVM_ENABLE_PIC=ON \
    -DLLVM_ENABLE_ASSERTIONS=OFF \
    -DLLVM_ENABLE_ZLIB=OFF -DLLVM_ENABLE_ZSTD=OFF -DLLVM_ENABLE_LIBXML2=OFF \
    -DLLVM_ENABLE_TERMINFO=OFF \
    -DLLVM_INCLUDE_TESTS=OFF -DLLVM_INCLUDE_BENCHMARKS=OFF \
    -DLLVM_INCLUDE_EXAMPLES=OFF -DLLVM_INCLUDE_DOCS=OFF \
    -DLLVM_IR2VEC_ENABLE_PYTHON_BINDINGS=ON \
    -U '*Python*' -U 'NB_*' -U 'nanobind_*' \
    -DPython_EXECUTABLE="$1" \
    -Dnanobind_DIR="$2" \
    > "$BUILD_DIR/configure.log" 2>&1 \
    || { tail -n 40 "$BUILD_DIR/configure.log" >&2; die "cmake configure failed"; }
}

# --------------------------------------------------------- per-Python loop ---
# Print the path of the only *.whl in a directory; fail if there are none or
# several, so a stray file can never be picked up silently.
single_wheel() {
  local dir="$1" wheels=()
  shopt -s nullglob
  wheels=("$dir"/*.whl)
  shopt -u nullglob
  [[ ${#wheels[@]} -eq 1 ]] \
    || die "expected exactly one wheel in $dir, found ${#wheels[@]}"
  printf '%s\n' "${wheels[0]}"
}

rm -rf "$RAW_DIR"; mkdir -p "$RAW_DIR"
BUILT=()
for TAG in $PYTHONS; do
  PY="$PYTHON_ROOT/$TAG/bin/python"
  [[ -x "$PY" ]] || die "no interpreter for $TAG at $PY"
  echo "== [$TAG] $("$PY" --version 2>&1)"

  VENV="$BUILD_DIR/venv-$TAG"
  rm -rf "$VENV"
  "$PY" -m venv "$VENV"
  "$VENV/bin/python" -m pip install --quiet --require-hashes --no-deps \
    -r "$SCRIPT_DIR/ir2vec-wheel-target-requirements.txt"
  NB_DIR="$("$VENV/bin/python" -m nanobind --cmake_dir)"

  configure "$VENV/bin/python" "$NB_DIR"

  # The module is written into the same directory the package is staged to, so
  # remove any extension left by a previous iteration before building.
  STAGE="$LLVM_BUILD/tools/llvm-ir2vec/$BINDINGS_PKG"
  rm -rf "$STAGE"
  "$NINJA" -C "$LLVM_BUILD" -j "$JOBS" ir2vec-python-staging

  # Stamp the release version into the staged copy (the source tree is left
  # untouched); the stamp replaces the whole __version__ line.
  INIT="$STAGE/ir2vec/__init__.py"
  sed -i "s/^__version__ = .*/__version__ = \"$WHEEL_VERSION\"/" "$INIT"
  grep -q "^__version__ = \"$WHEEL_VERSION\"\$" "$INIT" || die "version stamp failed"

  rm -rf "$STAGE/build" "$STAGE"/*.egg-info "$STAGE/dist"
  ( cd "$STAGE" && "$VENV/bin/python" -m build --wheel --no-isolation \
      --outdir "$RAW_DIR/$TAG" . ) > "$BUILD_DIR/build-$TAG.log" 2>&1 \
    || { tail -n 40 "$BUILD_DIR/build-$TAG.log" >&2; die "wheel build failed for $TAG"; }

  RAW_WHEEL="$(single_wheel "$RAW_DIR/$TAG")"
  if [[ "$SKIP_AUDITWHEEL" -eq 1 ]]; then
    cp "$RAW_WHEEL" "$OUT_DIR/"
    FINAL="$OUT_DIR/$(basename "$RAW_WHEEL")"
  else
    # Repair into a fresh per-tag directory so the repaired wheel is identified
    # by construction, not by guessing at the contents of $OUT_DIR.
    REPAIRED_DIR="$BUILD_DIR/repaired-wheels/$TAG"
    rm -rf "$REPAIRED_DIR"; mkdir -p "$REPAIRED_DIR"
    "$DRIVER_VENV/bin/auditwheel" repair --plat "$PLAT" -w "$REPAIRED_DIR" "$RAW_WHEEL" \
      > "$BUILD_DIR/auditwheel-$TAG.log" 2>&1 \
      || { tail -n 40 "$BUILD_DIR/auditwheel-$TAG.log" >&2; die "auditwheel failed for $TAG"; }
    REPAIRED_WHEEL="$(single_wheel "$REPAIRED_DIR")"
    cp "$REPAIRED_WHEEL" "$OUT_DIR/"
    FINAL="$OUT_DIR/$(basename "$REPAIRED_WHEEL")"
  fi

  # Wheel contents: exactly one extension module, and it matches the wheel tag.
  EXT_COUNT="$(unzip -Z1 "$FINAL" | grep -c '^ir2vec/ir2vec\..*\.so$' || true)"
  [[ "$EXT_COUNT" -eq 1 ]] || die "$FINAL contains $EXT_COUNT extension modules"
  PYTAG="${TAG%%-*}"                       # cp311
  EXT_TAG="cpython-${PYTAG#cp}"            # cpython-311
  unzip -Z1 "$FINAL" | grep -q "^ir2vec/ir2vec\.${EXT_TAG}-.*\.so\$" \
    || die "$FINAL: extension module does not match $PYTAG"
  unzip -Z1 "$FINAL" | grep -q '^ir2vec/seedEmbeddingVocab75D.json$' \
    || die "$FINAL: missing seed vocabulary"
  META_VERSION="$(unzip -p "$FINAL" '*.dist-info/METADATA' | sed -n 's/^Version: //p')"
  [[ "$META_VERSION" == "$WHEEL_VERSION" ]] \
    || die "$FINAL: METADATA Version '$META_VERSION' != '$WHEEL_VERSION'"
  BUILT+=("$FINAL")
  echo "== [$TAG] built $(basename "$FINAL")"
done

"$DRIVER_VENV/bin/twine" check --strict "${BUILT[@]}"
echo "== done: ${#BUILT[@]} wheel(s) in $OUT_DIR"
