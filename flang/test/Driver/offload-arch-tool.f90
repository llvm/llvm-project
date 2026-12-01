! Test that the tools that detect the architecture of the GPUs of the system
! can be given to the flang driver.

! Needs chmod
! UNSUPPORTED: system-windows
! On macOS CI, running the fake arch tools can take longer than
! CLANG_TOOLCHAIN_PROGRAM_TIMEOUT, see
! https://github.com/llvm/llvm-project/issues/238903.
! UNSUPPORTED: system-darwin
! XFAIL: target={{.*}}-zos{{.*}}

! The architecture is detected with the given tool.
! RUN: %flang -### -fopenmp --offload-arch=native \
! RUN:   --offload-arch-tool=%S/Inputs/nvptx-arch/nvptx_arch_sm_70 \
! RUN:   --target=x86_64-unknown-linux-gnu -nogpulib %s 2>&1 \
! RUN:   | FileCheck %s --check-prefix=DETECTED
! DETECTED: "-fc1" "-triple" "nvptx64-nvidia-cuda"
! DETECTED-SAME: "-target-cpu" "sm_70"
