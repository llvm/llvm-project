! Check the LTO options of the OpenMP device jobs, and that -foffload-lto
! controls their LTO mode.

! RUN: %flang -### -fopenmp --offload-arch=sm_70 -nogpulib \
! RUN:   --target=x86_64-unknown-linux-gnu %s 2>&1 \
! RUN:   | FileCheck %s --check-prefix=NVPTX-NOLTO
! NVPTX-NOLTO: "-fc1" "-triple" "nvptx64-nvidia-cuda" "-S"
! NVPTX-NOLTO-NOT: "-flto
! NVPTX-NOLTO: ptxas"
! NVPTX-NOLTO-NOT: "--device-compiler=nvptx64-nvidia-cuda=-flto
! NVPTX-NOLTO: clang-linker-wrapper"

! RUN: %flang -### -fopenmp --offload-arch=sm_70 -nogpulib -foffload-lto \
! RUN:   --target=x86_64-unknown-linux-gnu %s 2>&1 \
! RUN:   | FileCheck %s --check-prefix=NVPTX-FULL
! RUN: %flang -### -fopenmp --offload-arch=sm_70 -nogpulib -foffload-lto=full \
! RUN:   --target=x86_64-unknown-linux-gnu %s 2>&1 \
! RUN:   | FileCheck %s --check-prefix=NVPTX-FULL
! NVPTX-FULL: "-fc1" "-triple" "x86_64-unknown-linux-gnu"
! NVPTX-FULL-NOT: "-flto
! NVPTX-FULL: "-fc1" "-triple" "nvptx64-nvidia-cuda" "-emit-llvm-bc" {{.*}}"-flto=full"
! NVPTX-FULL-NOT: ptxas"
! NVPTX-FULL: "-fc1" "-triple" "x86_64-unknown-linux-gnu" "-emit-obj"
! NVPTX-FULL-NOT: "-flto
! NVPTX-FULL: clang-linker-wrapper"{{.*}}"--device-compiler=nvptx64-nvidia-cuda=-flto=full"

! The last flag wins.
! RUN: %flang -### -fopenmp --offload-arch=sm_70 -nogpulib -foffload-lto \
! RUN:   -fno-offload-lto --target=x86_64-unknown-linux-gnu %s 2>&1 \
! RUN:   | FileCheck %s --check-prefix=NVPTX-NOLTO

! Host -flto does not leak into the device job.
! RUN: %flang -### -fopenmp --offload-arch=sm_70 -nogpulib -flto=thin \
! RUN:   --target=x86_64-unknown-linux-gnu %s 2>&1 \
! RUN:   | FileCheck %s --check-prefix=HOST-LTO
! HOST-LTO: "-fc1" "-triple" "x86_64-unknown-linux-gnu" "-emit-llvm-bc" {{.*}}"-flto=thin"
! HOST-LTO: "-fc1" "-triple" "nvptx64-nvidia-cuda" "-S"
! HOST-LTO-NOT: "-flto
! HOST-LTO: ptxas"

! RUN: %flang -### -fopenmp --offload-arch=sm_70 -nogpulib -flto \
! RUN:   -ffat-lto-objects --target=x86_64-unknown-linux-gnu %s 2>&1 \
! RUN:   | FileCheck %s --check-prefix=HOST-FAT
! HOST-FAT: "-fc1" "-triple" "x86_64-unknown-linux-gnu" {{.*}}"-ffat-lto-objects"
! HOST-FAT: "-fc1" "-triple" "nvptx64-nvidia-cuda" "-S"
! HOST-FAT-NOT: "-ffat-lto-objects"
! HOST-FAT: ptxas"

! -ffat-lto-objects and -fsplit-lto-unit need LTO.
! RUN: %flang -### -ffat-lto-objects -fsplit-lto-unit \
! RUN:   --target=x86_64-unknown-linux-gnu %s 2>&1 \
! RUN:   | FileCheck %s --check-prefix=HOST-NOLTO-FAT
! HOST-NOLTO-FAT: "-fc1" "-triple" "x86_64-unknown-linux-gnu"
! HOST-NOLTO-FAT-NOT: "-ffat-lto-objects"
! HOST-NOLTO-FAT-NOT: "-fsplit-lto-unit"

! AMDGPU uses full LTO for the device by default, whatever the host uses.
! RUN: %flang -### -fopenmp --offload-arch=gfx90a -nogpulib \
! RUN:   --target=x86_64-unknown-linux-gnu %s 2>&1 \
! RUN:   | FileCheck %s --check-prefix=AMDGPU-FULL
! RUN: %flang -### -fopenmp --offload-arch=gfx90a -nogpulib -flto=thin \
! RUN:   --target=x86_64-unknown-linux-gnu %s 2>&1 \
! RUN:   | FileCheck %s --check-prefix=AMDGPU-FULL
! RUN: %flang -### -fopenmp --offload-arch=gfx90a -nogpulib -foffload-lto \
! RUN:   --target=x86_64-unknown-linux-gnu %s 2>&1 \
! RUN:   | FileCheck %s --check-prefix=AMDGPU-FULL
! AMDGPU-FULL: "-fc1" "-triple" "amdgpu{{[^"]*}}-amd-amdhsa" "-emit-llvm-bc" {{.*}}"-flto=full"
! AMDGPU-FULL: clang-linker-wrapper"{{.*}}"--device-compiler=amdgpu-amd-amdhsa=-flto=full"

! RUN: %flang -### -fopenmp --offload-arch=gfx90a -nogpulib -ffat-lto-objects \
! RUN:   --target=x86_64-unknown-linux-gnu %s 2>&1 \
! RUN:   | FileCheck %s --check-prefix=AMDGPU-FAT
! AMDGPU-FAT: "-fc1" "-triple" "x86_64-unknown-linux-gnu"
! AMDGPU-FAT-NOT: "-ffat-lto-objects"
! AMDGPU-FAT: "-fc1" "-triple" "amdgpu{{[^"]*}}-amd-amdhsa" "-emit-llvm-bc" {{.*}}"-flto=full"
! AMDGPU-FAT-SAME: "-ffat-lto-objects"
! AMDGPU-FAT: "-fc1" "-triple" "x86_64-unknown-linux-gnu" "-emit-obj"
! AMDGPU-FAT-NOT: "-ffat-lto-objects"
! AMDGPU-FAT: clang-linker-wrapper"

! RUN: not %flang -### -fopenmp --offload-arch=sm_70 -nogpulib -foffload-lto=bad \
! RUN:   --target=x86_64-unknown-linux-gnu %s 2>&1 \
! RUN:   | FileCheck %s --check-prefix=BAD
! BAD: error: unsupported argument 'bad' to option '-foffload-lto='

program p
  !$omp target
  !$omp end target
end program
