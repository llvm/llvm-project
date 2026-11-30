! Test that the tools that detect the architecture of the GPUs of the system
! can be given to the flang driver, like they can to the clang driver.

! Needs chmod
! UNSUPPORTED: system-windows
! On macOS CI, running the fake arch tools can take longer than
! CLANG_TOOLCHAIN_PROGRAM_TIMEOUT, see
! https://github.com/llvm/llvm-project/issues/238903.
! UNSUPPORTED: system-darwin
! XFAIL: target={{.*}}-zos{{.*}}

! RUN: rm -rf %t && mkdir -p %t
! RUN: printf '#!/bin/sh\necho sm_70\n' > %t/arch_sm_70
! RUN: printf '#!/bin/sh\nexit 1\n' > %t/arch_fail
! RUN: chmod +x %t/arch_sm_70 %t/arch_fail

! The architecture is detected with the given tool.
! RUN: %flang -### -fopenmp --offload-arch=native \
! RUN:   --offload-arch-tool=%t/arch_sm_70 \
! RUN:   --target=x86_64-unknown-linux-gnu -nogpulib %s 2>&1 \
! RUN:   | FileCheck %s --check-prefix=DETECTED
! DETECTED: "-fc1" "-triple" "nvptx64-nvidia-cuda"
! DETECTED-SAME: "-target-cpu" "sm_70"

! The detection fails.
! RUN: not %flang -### -fopenmp --offload-arch=native \
! RUN:   --offload-arch-tool=%t/arch_fail \
! RUN:   --target=x86_64-unknown-linux-gnu -nogpulib %s 2>&1 \
! RUN:   | FileCheck %s --check-prefix=FAILED
! FAILED: error: cannot determine {{.*}} architecture
