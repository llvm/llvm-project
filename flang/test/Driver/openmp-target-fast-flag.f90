! REQUIRES: amdgpu-registered-target

! -fopenmp-target-fast is a meta-flag. It implies
! -fopenmp-assume-teams-oversubscription and
! -fopenmp-assume-threads-oversubscription on both the host and the OpenMP
! offload device compilation, so that both agree on SPMD-no-loop promotion. On
! the device compilation it also implies -fopenmp-assume-no-thread-state and
! -fopenmp-assume-no-nested-parallelism, and forces -O3 unless an explicit
! optimization level is requested. It is enabled by default with -Ofast when
! OpenMP is enabled with the libomp or libiomp5 runtime.
! -fno-openmp-target-fast disables it, and each implied flag can be disabled
! individually.

! RUN: %flang -### -fopenmp --offload-arch=gfx90a -nogpulib -O0 %s 2>&1 \
! RUN:   | FileCheck -check-prefixes=DefaultOVS,DefaultTState,DefaultNoNestParallel %s

! RUN: %flang -### -fopenmp --offload-arch=gfx90a -nogpulib -O0 -fopenmp-target-fast %s 2>&1 \
! RUN:   | FileCheck -check-prefixes=OVS,TState,NestParallel %s

! RUN: %flang -### -fopenmp --offload-arch=gfx90a -nogpulib -fopenmp-target-fast %s 2>&1 \
! RUN:   | FileCheck -check-prefixes=OVS,O3,TState,NestParallel %s

! RUN: %flang -### -fopenmp --offload-arch=gfx90a -nogpulib -O3 -fno-openmp-target-fast %s 2>&1 \
! RUN:   | FileCheck -check-prefixes=DefaultOVS,DefaultTState,DefaultNoNestParallel %s

! -Ofast enables target-fast.
! RUN: %flang -### -fopenmp --offload-arch=gfx90a -nogpulib -Ofast %s 2>&1 \
! RUN:   | FileCheck -check-prefixes=OVS,TState,NestParallel %s

! RUN: %flang -### -fopenmp --offload-arch=gfx90a -nogpulib -Ofast -fno-openmp-target-fast %s 2>&1 \
! RUN:   | FileCheck -check-prefixes=DefaultOVS,DefaultTState,DefaultNoNestParallel %s

! The libomp and libiomp5 runtimes can also be selected explicitly.
! RUN: %flang -### -fopenmp=libomp --offload-arch=gfx90a -nogpulib -Ofast %s 2>&1 \
! RUN:   | FileCheck -check-prefixes=OVS,TState,NestParallel %s
! RUN: %flang -### -fopenmp=libiomp5 --offload-arch=gfx90a -nogpulib -Ofast %s 2>&1 \
! RUN:   | FileCheck -check-prefixes=OVS,TState,NestParallel %s

! Without -fopenmp, neither -Ofast nor -fopenmp-target-fast has any effect.
! RUN: %flang -### -Ofast %s 2>&1 \
! RUN:   | FileCheck -check-prefixes=DefaultOVS,DefaultTState,DefaultNoNestParallel %s
! RUN: %flang -### -fopenmp-target-fast %s 2>&1 \
! RUN:   | FileCheck -check-prefixes=DefaultOVS,DefaultTState,DefaultNoNestParallel %s

! Neither -Ofast nor -fopenmp-target-fast has any effect with an OpenMP runtime
! library that Flang does not generate OpenMP code for.
! RUN: %flang -### -fopenmp=libgomp -Ofast %s 2>&1 \
! RUN:   | FileCheck -check-prefixes=DefaultOVS,DefaultTState,DefaultNoNestParallel %s
! RUN: %flang -### -fopenmp=libgomp -fopenmp-target-fast %s 2>&1 \
! RUN:   | FileCheck -check-prefixes=DefaultOVS,DefaultTState,DefaultNoNestParallel %s

! The OpenMP runtime is not looked up (and an invalid -fopenmp= value is not
! diagnosed) when OpenMP is disabled.
! RUN: %flang -### -fopenmp=invalid -fno-openmp -Ofast %s 2>&1 \
! RUN:   | FileCheck -check-prefixes=NoError,DefaultOVS,DefaultTState,DefaultNoNestParallel %s

! Implied flags can be disabled individually.
! RUN: %flang -### -fopenmp --offload-arch=gfx90a -nogpulib -fopenmp-target-fast \
! RUN:   -fno-openmp-assume-teams-oversubscription %s 2>&1 \
! RUN:   | FileCheck -check-prefixes=NoTeamsOVS,TState,NestParallel %s
! RUN: %flang -### -fopenmp --offload-arch=gfx90a -nogpulib -fopenmp-target-fast \
! RUN:   -fno-openmp-assume-threads-oversubscription %s 2>&1 \
! RUN:   | FileCheck -check-prefixes=NoThreadsOVS,TState,NestParallel %s
! RUN: %flang -### -fopenmp --offload-arch=gfx90a -nogpulib -fopenmp-target-fast \
! RUN:   -fno-openmp-assume-no-thread-state %s 2>&1 \
! RUN:   | FileCheck -check-prefixes=OVS,NoTState %s
! RUN: %flang -### -fopenmp --offload-arch=gfx90a -nogpulib -fopenmp-target-fast \
! RUN:   -fno-openmp-assume-no-nested-parallelism %s 2>&1 \
! RUN:   | FileCheck -check-prefixes=OVS,TState,NoNestParallel %s

! OVS: "-fc1" {{.*}} "-fopenmp-assume-teams-oversubscription" "-fopenmp-assume-threads-oversubscription"
! OVS: "-fc1"{{.*}} "-fopenmp-assume-teams-oversubscription" "-fopenmp-assume-threads-oversubscription" "-fopenmp-is-target-device"
! OVS-NOT: "-fno-openmp-assume-{{(teams|threads)}}-oversubscription"
! DefaultOVS-NOT: "-f{{(no-)?}}openmp-assume-{{(teams|threads)}}-oversubscription"

! NoTeamsOVS-NOT: "-fopenmp-assume-teams-oversubscription"
! NoTeamsOVS: "-fopenmp-assume-threads-oversubscription" "-fopenmp-is-target-device"
! NoTeamsOVS-NOT: "-fopenmp-assume-teams-oversubscription"

! NoThreadsOVS-NOT: "-fopenmp-assume-threads-oversubscription"
! NoThreadsOVS: "-fopenmp-assume-teams-oversubscription" "-fopenmp-is-target-device"
! NoThreadsOVS-NOT: "-fopenmp-assume-threads-oversubscription"

! NoError-NOT: error:

! O3: "-O3"

! TState: "-fopenmp-assume-no-thread-state"
! TState-NOT: "-fno-openmp-assume-no-thread-state"
! DefaultTState-NOT: "-f{{(no-)?}}openmp-assume-no-thread-state"

! NoTState-NOT: "-fopenmp-assume-no-thread-state"
! NoTState: "-fopenmp-assume-no-nested-parallelism"
! NoTState-NOT: "-fopenmp-assume-no-thread-state"

! NestParallel: "-fopenmp-assume-no-nested-parallelism"
! NestParallel-NOT: "-fno-openmp-assume-no-nested-parallelism"
! DefaultNoNestParallel-NOT: "-f{{(no-)?}}openmp-assume-no-nested-parallelism"

! NoNestParallel-NOT: "-fopenmp-assume-no-nested-parallelism"

end program
