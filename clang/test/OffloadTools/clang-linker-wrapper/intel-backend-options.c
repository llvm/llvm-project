// Verify that clang-linker-wrapper embeds --device-backend-options= values in
// OpenMP device images for spirv64-intel, and only forwards clang options for
// SYCL.

// REQUIRES: x86-registered-target

// RUN: touch %t.device.o
// RUN: llvm-offload-binary -o %t.openmp.bundle \
// RUN:   --image=file=%t.device.o,triple=spirv64-intel,arch=generic,kind=openmp
// RUN: %clang -cc1 %s -triple x86_64-unknown-linux-gnu -emit-obj \
// RUN:   -o %t.openmp.o -fembed-offload-object=%t.openmp.bundle

// Values are joined with spaces and are not passed to clang. An empty value is
// kept, and a value for another triple is ignored.
// RUN: clang-linker-wrapper --host-triple=x86_64-unknown-linux-gnu --dry-run \
// RUN:   --print-wrapped-module --linker-path=/usr/bin/ld %t.openmp.o -o a.out \
// RUN:   "--device-backend-options=spirv64-intel=-first a" \
// RUN:   --device-backend-options=spirv64-intel= \
// RUN:   --device-backend-options=spirv64-unknown-unknown=-other \
// RUN:   --device-compiler=spirv64-intel=-O2 \
// RUN:   --device-backend-options=spirv64-intel=-second=b \
// RUN:   2>&1 | FileCheck %s --check-prefix=OPENMP
// OPENMP: clang{{.*}} --target=spirv64-intel {{.*}} -O2{{$}}
// OPENMP: @{{.*}}device_image{{.*}} = {{.*}}compile-opts\00{{.*}}-first a  -second=b\00

// Without the option, no compile-opts entry is added.
// RUN: clang-linker-wrapper --host-triple=x86_64-unknown-linux-gnu --dry-run \
// RUN:   --print-wrapped-module --linker-path=/usr/bin/ld %t.openmp.o -o a.out \
// RUN:   --device-compiler=spirv64-intel=-O2 2>&1 \
// RUN:   | FileCheck %s --check-prefix=NONE --implicit-check-not=compile-opts
// NONE: @{{.*}}device_image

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
