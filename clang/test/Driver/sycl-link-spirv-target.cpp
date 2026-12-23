// Tests the driver when linking LLVM IR bitcode files and targeting SPIR-V
// architecture.
//
// REQUIRES: spirv-registered-target
//
// Test that -Xlinker options are being passed to clang-sycl-linker.
// RUN: touch %t.bc
// RUN: %clangxx -### --target=spirv64 --sycl-link -Xlinker --test-arg-1 -Xlinker --test-arg-2=value1,value2 %t.bc 2>&1 \
// RUN:   | FileCheck %s -check-prefix=XLINKEROPTS
// XLINKEROPTS: "{{.*}}clang-sycl-linker{{.*}}" "--test-arg-1" "--test-arg-2=value1,value2" "{{.*}}.bc" "-o" "a.out"

// Test that -v is forwarded to clang-sycl-linker when --sycl-link is used.
// RUN: touch %t.bc
// RUN: %clangxx -### --target=spirv64 --sycl-link -v %t.bc 2>&1 \
// RUN:   | FileCheck %s -check-prefix=VERBOSE
// VERBOSE: "{{.*}}clang-sycl-linker{{.*}}" {{.*}}"-v"

// Test that -triple is propagated from --target and passed to clang-sycl-linker.
// Test that no -march= results in no -arch= in clang-sycl-linker command line.
// RUN: %clangxx -### --target=spirv64-unknown-unknown --sycl-link %t.bc 2>&1 \
// RUN:   | FileCheck %s -check-prefix=FINALIZE --implicit-check-not=-arch
// FINALIZE: "{{.*}}clang-sycl-linker{{.*}}" "-triple=spirv64-unknown-unknown" "{{.*}}.bc" "-o" "a.out"{{$}}

// Test -triple=/-arch= passed to clang-sycl-linker, when they are
// passed via -Xlinker, and derived from --target/-march=.
// Test that the target triple is passed on as spelled rather than padded out to a full triple.
// RUN: %clangxx -### --target=spirv64 --sycl-link -march=bmg_g21 -Xlinker -triple=spirv64-unknown-unknown -Xlinker -arch=bar %t.bc 2>&1 \
// RUN:   | FileCheck %s -check-prefix=OVERRIDE
// OVERRIDE: "{{.*}}clang-sycl-linker{{.*}}" "-triple=spirv64" "-arch=bmg_g21" "-triple=spirv64-unknown-unknown" "-arch=bar" "{{.*}}.bc" "-o" "a.out"{{$}}

// Device compiler options are translated for clang-sycl-linker, without
// splitting values or checking which tool is run.
// RUN: %clang -### --target=spirv64 --sycl-link -march=xe-bmg-g21 %t.bc \
// RUN:   -Xintel-backend "-a b" -Xocloc -options -Xocloc "-c d" -Xopencl-aot -f \
// RUN:   2>&1 | FileCheck %s --check-prefix=BACKEND --implicit-check-not="argument unused"
// BACKEND: clang-sycl-linker{{.*}} "--backend-options=-a b" "--ocloc-options=-options" "--ocloc-options=-c d" "--opencl-aot-options=-f"

// The options are not for SPIR-V for AMD GPUs.
// RUN: %clang -### --target=spirv64-amd-amdhsa --sycl-link %t.bc \
// RUN:   -Xintel-backend -a 2>&1 | FileCheck %s --check-prefix=AMD --implicit-check-not=--backend-options=
// AMD: warning: argument unused during compilation: '-Xintel-backend -a'

// The standalone SPIR-V link has no consumer for Intel backend options.
// RUN: %clang -### --target=spirv64-intel %t.bc -Xintel-backend -a -Xocloc -b 2>&1 \
// RUN:   | FileCheck %s --check-prefix=SPIRV-LINK --implicit-check-not='"-a"'
// SPIRV-LINK: warning: argument unused during compilation: '-Xintel-backend -a'
// SPIRV-LINK: warning: argument unused during compilation: '-Xocloc -b'
// SPIRV-LINK: spirv-link
