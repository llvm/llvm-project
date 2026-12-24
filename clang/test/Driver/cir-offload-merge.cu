// The host and device modules are compiled to ClangIR, merged by one
// cir-offload-merge job, and each compilation resumes from its own module.

// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fclangir \
// RUN:   --clangir-offload-merge --offload-arch=sm_80 -nogpuinc -nogpulib \
// RUN:   -c %s 2>&1 | FileCheck %s --check-prefix=MERGE

// MERGE:      "-cc1" "-triple" "x86_64-unknown-linux-gnu" "-aux-triple" "nvptx64-nvidia-cuda"{{.*}} "-emit-cir=pristine"
// MERGE-SAME: "-o" "[[HOST:[^"]+\.cir]]" "-x" "cuda"
// MERGE:      "-cc1" "-triple" "nvptx64-nvidia-cuda" "-aux-triple" "x86_64-unknown-linux-gnu"{{.*}} "-emit-cir=pristine"
// MERGE-SAME: "-fcuda-is-device"
// MERGE-SAME: "-target-cpu" "sm_80"
// MERGE-SAME: "-o" "[[DEV:[^"]+\.cir]]" "-x" "cuda"
// MERGE:      "{{.*}}cir-offload-merge{{(\.exe)?}}" "-combine" "-opt" "-split" "[[HOST]]" "[[DEV]]" "-o" "[[PREFIX:[^"]+]]"
// MERGE-NOT:  "-combine"
// MERGE:      "-cc1" "-triple" "nvptx64-nvidia-cuda"{{.*}} "-S"
// MERGE-SAME: "-fcuda-is-device"
// MERGE-SAME: "-target-cpu" "sm_80"
// MERGE-SAME: "-o" "[[PTX:[^"]+\.s]]" "-x" "cir" "[[PREFIX]]-cuda-nvptx64-nvidia-cuda.cir"
// MERGE:      ptxas{{.*}} "--output-file" "[[CUBIN:[^"]+]]" "[[PTX]]"
// MERGE:      fatbinary{{.*}} "--create" "[[FATBIN:[^"]+\.fatbin]]" {{.*}}file=[[CUBIN]]"
// MERGE:      "-cc1" "-triple" "x86_64-unknown-linux-gnu"{{.*}} "-emit-obj"
// MERGE-SAME: "-foffload-include-binary" "[[FATBIN]]"
// MERGE-SAME: "-x" "cir" "[[PREFIX]]-host-x86_64-unknown-linux-gnu.cir"
// MERGE-NOT:  "-cc1"

// The merge is one action that both compilations depend on.
// RUN: %clang -ccc-print-phases --target=x86_64-unknown-linux-gnu -fclangir \
// RUN:   --clangir-offload-merge --offload-arch=sm_80 -c %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=PHASES

// PHASES:      2: compiler, {1}, cir, (host-cuda)
// PHASES:      5: compiler, {4}, cir, (device-cuda, sm_80)
// PHASES-NEXT: 6: cir-offload-merge, {2, 5}, cir
// PHASES-NEXT: 7: compiler, {6}, ir, (host-cuda)
// PHASES-NEXT: 8: compiler, {6}, ir, (device-cuda, sm_80)

// With -save-temps the split modules must not overwrite the merge inputs.
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fclangir -save-temps \
// RUN:   --clangir-offload-merge --offload-arch=sm_80 -nogpuinc -nogpulib \
// RUN:   -c %s 2>&1 | FileCheck %s --check-prefix=SAVE-TEMPS

// SAVE-TEMPS: "-combine" "-opt" "-split" "cir-offload-merge-host-x86_64-unknown-linux-gnu.cir" "cir-offload-merge-cuda-nvptx64-nvidia-cuda-sm_80.cir" "-o" "cir-offload-merge-split"
// SAVE-TEMPS: "-x" "cir" "cir-offload-merge-split-cuda-nvptx64-nvidia-cuda.cir"
// SAVE-TEMPS: "-x" "cir" "cir-offload-merge-split-host-x86_64-unknown-linux-gnu.cir"

// Compilations that do not lower past ClangIR, or do not use it, are unchanged.
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fclangir -emit-cir \
// RUN:   --clangir-offload-merge --offload-arch=sm_80 -nogpuinc -nogpulib \
// RUN:   %s 2>&1 | FileCheck %s --check-prefix=NO-MERGE
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fclangir \
// RUN:   --offload-arch=sm_80 -nogpuinc -nogpulib -c %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=NO-MERGE

// NO-MERGE-NOT: "-emit-cir=pristine"
// NO-MERGE-NOT: cir-offload-merge{{(\.exe)?}}" "-combine"

// RUN: not %clang -### --target=x86_64-unknown-linux-gnu -fclangir \
// RUN:   --clangir-offload-merge --offload-arch=sm_70,sm_80 -nogpuinc \
// RUN:   -nogpulib -c %s 2>&1 | FileCheck %s --check-prefix=ERR
// RUN: not %clang -### --target=x86_64-unknown-linux-gnu -fclangir \
// RUN:   --clangir-offload-merge --offload-arch=sm_80 -fgpu-rdc -nogpuinc \
// RUN:   -nogpulib -c %s 2>&1 | FileCheck %s --check-prefix=ERR
// RUN: not %clang -### --target=x86_64-unknown-linux-gnu -fclangir -x hip \
// RUN:   --clangir-offload-merge --offload-arch=gfx90a -nogpuinc -nogpulib \
// RUN:   -c %s 2>&1 | FileCheck %s --check-prefix=ERR

// ERR: error: '--clangir-offload-merge' only supports CUDA compilations for a single offload architecture without '-fgpu-rdc'

// The flag is unused without -fclangir.
// RUN: %clang -### --target=x86_64-unknown-linux-gnu --clangir-offload-merge \
// RUN:   --offload-arch=sm_80 -nogpuinc -nogpulib -c %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=NO-CIR

// NO-CIR: warning: argument unused during compilation: '--clangir-offload-merge'
// NO-CIR-NOT: cir-offload-merge"
