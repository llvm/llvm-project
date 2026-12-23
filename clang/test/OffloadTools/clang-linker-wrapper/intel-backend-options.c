// Verify that clang-linker-wrapper forwards Intel device compiler options to the
// SYCL device link.

// REQUIRES: x86-registered-target

// RUN: touch %t.device.o
// RUN: llvm-offload-binary -o %t.sycl.bundle \
// RUN:   --image=file=%t.device.o,triple=spirv64-unknown-unknown,arch=generic,kind=sycl
// RUN: %clang -cc1 %s -triple x86_64-unknown-linux-gnu -emit-obj \
// RUN:   -o %t.sycl.o -fembed-offload-object=%t.sycl.bundle

// `<triple>=` is an empty argument, it doesn't turn into the triple.
// RUN: clang-linker-wrapper --host-triple=x86_64-unknown-linux-gnu --dry-run \
// RUN:   --linker-path=/usr/bin/ld %t.sycl.o -o a.out \
// RUN:   --device-compiler=spirv64-unknown-unknown=-Xintel-backend \
// RUN:   "--device-compiler=spirv64-unknown-unknown=-first a" \
// RUN:   --device-compiler=spirv64-unknown-unknown=-Xintel-backend \
// RUN:   --device-compiler=spirv64-unknown-unknown= \
// RUN:   --device-compiler=spirv64-unknown-unknown=-Xocloc \
// RUN:   --device-compiler=spirv64-unknown-unknown=-v \
// RUN:   2>&1 | FileCheck %s --check-prefix=SYCL --strict-whitespace
// SYCL: clang{{.*}} --sycl-link -Xintel-backend -first a -Xintel-backend  -Xocloc -v{{$}}
