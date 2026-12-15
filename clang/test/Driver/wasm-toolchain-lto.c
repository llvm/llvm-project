// A basic C link command-line with optimization with known OS and LTO enabled.

// RUN: %clang -### -O2 -flto --target=wasm32-wasi --sysroot=/foo %s 2>&1 \
// RUN:   | FileCheck -check-prefix=LINK_OPT_KNOWN %s
// LINK_OPT_KNOWN: "-cc1" {{.*}} "-o" "[[temp:[^"]*]]"
// LINK_OPT_KNOWN: wasm-ld{{.*}}" "-L/foo/lib/wasm32-wasi/llvm-lto/

// With LTO, '-mllvm -wasm-enable-sjlj' and '-mllvm -wasm-use-legacy-eh' are
// also passed to the linker, since code is generated at link time.
// RUN: %clang -### --target=wasm32-wasi --sysroot=/foo %s -flto \
// RUN:     -mllvm -wasm-enable-sjlj -mllvm -wasm-use-legacy-eh=false 2>&1 \
// RUN:   | FileCheck -check-prefix=EH_OPTS %s
// EH_OPTS: "-cc1" {{.*}} "-mllvm" "-wasm-enable-sjlj" "-mllvm" "-wasm-use-legacy-eh=false"
// EH_OPTS: wasm-ld{{.*}}" "--mllvm=-wasm-enable-sjlj" "--mllvm=-wasm-use-legacy-eh=false"

// Without LTO, they're only passed when compiling.
// RUN: %clang -### --target=wasm32-wasi --sysroot=/foo %s \
// RUN:     -mllvm -wasm-enable-sjlj -mllvm -wasm-use-legacy-eh=false 2>&1 \
// RUN:   | FileCheck -check-prefix=NO_LTO_EH_OPTS %s
// NO_LTO_EH_OPTS: wasm-ld
// NO_LTO_EH_OPTS-NOT: --mllvm=

// Other '-mllvm' options aren't passed to the linker.
// RUN: %clang -### --target=wasm32-wasi --sysroot=/foo %s -flto \
// RUN:     -mllvm -wasm-enable-sjlj -mllvm -some-other-option 2>&1 \
// RUN:   | FileCheck -check-prefix=OTHER_OPTS %s
// OTHER_OPTS: wasm-ld{{.*}}" "--mllvm=-wasm-enable-sjlj"
// OTHER_OPTS-NOT: --mllvm=-some-other-option

// wasm-component-ld gets the options too.
// RUN: %clang -### --target=wasm32-wasip2 --sysroot=/foo %s -flto \
// RUN:     -mllvm -wasm-enable-sjlj 2>&1 \
// RUN:   | FileCheck -check-prefix=COMPONENT_EH_OPTS %s
// COMPONENT_EH_OPTS: wasm-component-ld{{.*}}" "--mllvm=-wasm-enable-sjlj"

// Options given to the linker with '-Wl,' come after them, so they win.
// RUN: %clang -### --target=wasm32-wasi --sysroot=/foo %s -flto \
// RUN:     -mllvm -wasm-use-legacy-eh=false -Wl,--mllvm=-wasm-use-legacy-eh 2>&1 \
// RUN:   | FileCheck -check-prefix=WL_OVERRIDE %s
// WL_OVERRIDE: wasm-ld{{.*}}" "--mllvm=-wasm-use-legacy-eh=false" {{.*}}"--mllvm=-wasm-use-legacy-eh"
