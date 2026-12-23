! Test that -Xintel-backend is passed to the clang-linker-wrapper for OpenMP
! offloading to Intel SPIR-V.

! RUN: %flang -### %s -o %t 2>&1 -fopenmp -fopenmp-targets=spirv64-intel \
! RUN:   --target=x86_64-unknown-linux-gnu -nogpulib -Xintel-backend "-a b" \
! RUN:   | FileCheck %s

! CHECK: clang-linker-wrapper{{.*}} "--device-backend-options=spirv64-intel=-a b"

end program
