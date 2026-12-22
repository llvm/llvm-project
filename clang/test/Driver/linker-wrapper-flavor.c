// The driver passes '--linker-flavor=msvc' to clang-linker-wrapper when the
// host link line is built by an MSVC-style linker tool. The tool decides, not
// the linker name or the target triple.

// RUN: rm -rf %t && mkdir -p %t && touch %t/my-msvc-link.exe
// RUN: touch %t/ld.bfd %t/ld.bfd.exe && chmod +x %t/ld.bfd %t/ld.bfd.exe

// RUN: %clang -### --target=x86_64-pc-windows-msvc -fopenmp=libomp \
// RUN:   --offload-arch=gfx90a -nogpulib -nogpuinc %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=MSVC
// RUN: %clang -### --target=x86_64-pc-windows-msvc -fopenmp=libomp \
// RUN:   --offload-arch=gfx90a -nogpulib -nogpuinc -fuse-ld=lld %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=MSVC
// RUN: %clang -### --target=x86_64-pc-windows-msvc -fopenmp=libomp \
// RUN:   --offload-arch=gfx90a -nogpulib -nogpuinc \
// RUN:   -fuse-ld=%t/my-msvc-link.exe %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=MSVC
// RUN: %clang_cl -### --target=x86_64-pc-windows-msvc -clang:-fopenmp=libomp \
// RUN:   -clang:--offload-arch=gfx90a -clang:-nogpulib -clang:-nogpuinc \
// RUN:   -- %s 2>&1 | FileCheck %s --check-prefix=MSVC

// MSVC: clang-linker-wrapper{{.*}} "--linker-flavor=msvc"

// '-fuse-ld=bfd' on an MSVC target builds a GNU-style link line.
// RUN: %clang -### --target=x86_64-pc-windows-msvc -fopenmp=libomp \
// RUN:   --offload-arch=gfx90a -nogpulib -nogpuinc -fuse-ld=bfd -B %t %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=GNU
// RUN: %clang -### --target=x86_64-w64-windows-gnu -fopenmp=libomp \
// RUN:   --offload-arch=gfx90a -nogpulib -nogpuinc %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=GNU
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fopenmp=libomp \
// RUN:   --offload-arch=gfx90a -nogpulib -nogpuinc %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=GNU

// GNU: clang-linker-wrapper
// GNU-NOT: --linker-flavor
