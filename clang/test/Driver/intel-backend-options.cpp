/// Tests for -Xintel-backend, -Xocloc and -Xopencl-aot.

/// For SYCL, all options are forwarded to the device link, which knows the
/// architecture of each device image. Values are passed on unsplit.
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fsycl %s \
// RUN:   -Xintel-backend "-a b" -Xintel-backend -c=d -Xocloc -e -Xopencl-aot -f \
// RUN:   2>&1 | FileCheck %s --check-prefix=SYCL --implicit-check-not="argument unused"
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fsycl -fno-gpu-rdc -c %s \
// RUN:   --offload-arch=xe-bmg-g21 \
// RUN:   -Xintel-backend "-a b" -Xintel-backend -c=d -Xocloc -e -Xopencl-aot -f \
// RUN:   2>&1 | FileCheck %s --check-prefix=SYCL --implicit-check-not="argument unused"
// SYCL: clang-linker-wrapper
// SYCL-SAME: "--device-compiler=spirv64-unknown-unknown=-Xintel-backend" "--device-compiler=spirv64-unknown-unknown=-a b" "--device-compiler=spirv64-unknown-unknown=-Xintel-backend" "--device-compiler=spirv64-unknown-unknown=-c=d" "--device-compiler=spirv64-unknown-unknown=-Xocloc" "--device-compiler=spirv64-unknown-unknown=-e" "--device-compiler=spirv64-unknown-unknown=-Xopencl-aot" "--device-compiler=spirv64-unknown-unknown=-f"

/// An empty value is passed on as an empty argument.
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fsycl %s \
// RUN:   -Xintel-backend "" 2>&1 | FileCheck %s --check-prefix=EMPTY
// EMPTY: "--device-compiler=spirv64-unknown-unknown=-Xintel-backend" "--device-compiler=spirv64-unknown-unknown="

/// For OpenMP, clang-linker-wrapper embeds the build flags in the device image.
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fopenmp=libomp \
// RUN:   -fopenmp-targets=spirv64-intel -nogpulib %s \
// RUN:   -Xintel-backend "-a b" -Xintel-backend -c=d \
// RUN:   2>&1 | FileCheck %s --check-prefix=OPENMP --implicit-check-not='=-Xintel-backend"'
// OPENMP: clang-linker-wrapper
// OPENMP-SAME: "--device-backend-options=spirv64-intel=-a b" "--device-backend-options=spirv64-intel=-c=d"

/// With -fopenmp-target-jit, the device image can't carry the build flags, so
/// the device link reports the option as unused.
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fopenmp=libomp \
// RUN:   -fopenmp-targets=spirv64-intel -nogpulib %s -fopenmp-target-jit \
// RUN:   -Xintel-backend -a 2>&1 \
// RUN:   | FileCheck %s --check-prefix=OPENMP-JIT --implicit-check-not=--device-backend-options=
// OPENMP-JIT: clang-linker-wrapper
// OPENMP-JIT-SAME: "--device-compiler=spirv64-intel=-Xintel-backend" "--device-compiler=spirv64-intel=-a"

/// The options are unused without offloading.
// RUN: %clang -### --target=x86_64-unknown-linux-gnu %s -Xintel-backend -a \
// RUN:   2>&1 | FileCheck %s --check-prefix=HOST
// HOST: warning: argument unused during compilation: '-Xintel-backend -a'

/// clang-cl accepts them too.
// RUN: %clang_cl -### --target=x86_64-pc-windows-msvc -fsycl \
// RUN:   --offload-arch=xe-bmg-g21 -Xintel-backend -a -Xocloc -e -- %s \
// RUN:   2>&1 | FileCheck %s --check-prefix=CL
// CL: clang-linker-wrapper
// CL-SAME: "--device-compiler=spirv64-unknown-unknown=-Xintel-backend" "--device-compiler=spirv64-unknown-unknown=-a" "--device-compiler=spirv64-unknown-unknown=-Xocloc" "--device-compiler=spirv64-unknown-unknown=-e"
