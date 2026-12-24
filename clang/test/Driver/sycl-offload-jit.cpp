/// Perform several driver tests for SYCL offloading for JIT

/// Check the phases graph with -fsycl -fgpu-rdc.
// RUN: %clang -ccc-print-phases --target=x86_64-unknown-linux-gnu -fsycl --offload-arch=igca_30r -fgpu-rdc %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-PHASES %s
// RUN: %clang_cl -ccc-print-phases --target=x86_64-pc-windows-msvc -fsycl --offload-arch=igca_30r -fgpu-rdc -- %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-PHASES %s
// CHK-PHASES: 0: input, "[[INPUT:.+\.cpp]]", c++, (host-sycl)
// CHK-PHASES-NEXT: 1: preprocessor, {0}, c++-cpp-output, (host-sycl)
// CHK-PHASES-NEXT: 2: compiler, {1}, ir, (host-sycl)
// CHK-PHASES-NEXT: 3: input, "[[INPUT]]", c++, (device-sycl, igca_30r)
// CHK-PHASES-NEXT: 4: preprocessor, {3}, c++-cpp-output, (device-sycl, igca_30r)
// CHK-PHASES-NEXT: 5: compiler, {4}, ir, (device-sycl, igca_30r)
// CHK-PHASES-NEXT: 6: backend, {5}, ir, (device-sycl, igca_30r)
// CHK-PHASES-NEXT: 7: offload, "device-sycl (spirv64-unknown-unknown:igca_30r)" {6}, ir
// CHK-PHASES-NEXT: 8: llvm-offload-binary, {7}, image, (device-sycl)
// CHK-PHASES-NEXT: 9: offload, "host-sycl (x86_64{{.*}})" {2}, "device-sycl (x86_64{{.*}})" {8}, ir
// CHK-PHASES-NEXT: 10: backend, {9}, assembler, (host-sycl)
// CHK-PHASES-NEXT: 11: assembler, {10}, object, (host-sycl)
// CHK-PHASES-NEXT: 12: clang-linker-wrapper, {11}, image, (host-sycl)

/// Check expected default values for device compilation when using -fsycl as
/// well as llvm-offload-binary inputs.
// RUN: %clang -### -fsycl --offload-arch=igca_30r -c --target=x86_64-unknown-linux-gnu %s 2>&1 \
// RUN:   | FileCheck -check-prefix=CHK-DEVICE-TRIPLE %s
// CHK-DEVICE-TRIPLE: "-cc1"{{.*}} "-triple" "spirv64-unknown-unknown"
// CHK-DEVICE-TRIPLE-SAME: "-aux-triple" "x86_64-unknown-linux-gnu"
// CHK-DEVICE-TRIPLE-SAME: "-fsycl-is-device"
// CHK-DEVICE-TRIPLE-SAME: "-O2"
// CHK-DEVICE-TRIPLE: llvm-offload-binary{{.*}} "--image=file={{.*}}.bc,triple=spirv64-unknown-unknown,arch=igca_30r,kind=sycl"

// Check that -fsycl -fno-sycl does not pass libLLVMSYCL.so to the linker.
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fsycl --offload-arch=igca_30r -fno-sycl %s 2>&1 \
// RUN:   | FileCheck -check-prefix=CHECK-NO-SYCL-RT %s
// CHECK-NO-SYCL-RT-NOT: libLLVMSYCL.so

/// Check -fsycl-is-device is passed when compiling for the device.
/// Check -fsycl-is-host is passed when compiling for host.
// RUN: %clang -### -fsycl --offload-arch=igca_30r -c %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-FSYCL-IS-DEVICE,CHK-FSYCL-IS-HOST %s
// RUN: %clang -### -fsycl --offload-arch=igca_30r -fsycl-device-only %s 2>&1 \
// RUN:   | FileCheck -check-prefix=CHK-FSYCL-IS-DEVICE %s
// RUN: %clang_cl -### -fsycl --offload-arch=igca_30r -c -- %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-FSYCL-IS-DEVICE,CHK-FSYCL-IS-HOST %s
// RUN: %clang -### -fsycl --offload-arch=igca_30r -fsycl-host-only %s 2>&1 \
// RUN:   | FileCheck -check-prefix=CHK-FSYCL-IS-HOST %s
// CHK-FSYCL-IS-DEVICE: "-cc1"{{.*}} "-fsycl-is-device" {{.*}} "-emit-llvm-bc"
// CHK-FSYCL-IS-HOST: "-cc1"{{.*}} "-fsycl-is-host"

/// Check that -S with a device-only compilation produces textual SPIR-V, while
/// -S -emit-llvm continues to produce textual LLVM IR.
// RUN: %clang -### -fsycl --offload-arch=igca_30r -fsycl-device-only -S %s 2>&1 \
// RUN:   | FileCheck -check-prefix=CHK-DEVICE-ONLY-ASM %s
// RUN: %clang -### -fsycl --offload-arch=igca_30r -fsycl-device-only -S -emit-llvm %s 2>&1 \
// RUN:   | FileCheck -check-prefix=CHK-DEVICE-ONLY-LL %s
// CHK-DEVICE-ONLY-ASM: "-cc1"{{.*}} "-fsycl-is-device"
// CHK-DEVICE-ONLY-ASM-NOT: "-emit-llvm"
// CHK-DEVICE-ONLY-ASM-SAME: "-S"
// CHK-DEVICE-ONLY-ASM-SAME: "-o" "{{[^"]*}}.s"
// CHK-DEVICE-ONLY-LL: "-cc1"{{.*}} "-fsycl-is-device" {{.*}} "-emit-llvm"
// CHK-DEVICE-ONLY-LL-SAME: "-o" "{{[^"]*}}.ll"

/// Without -fsycl-device-only, the SYCL device code is embedded in the host
/// output, so it stays bitcode with -S. The host output is still assembly, or
/// LLVM IR with -emit-llvm.
// RUN: %clang -### -fsycl --offload-arch=igca_30r -fgpu-rdc -S %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-S-DEVICE-BC,CHK-S-HOST-ASM %s
// RUN: %clang -### -fsycl --offload-arch=igca_30r -S %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-S-DEVICE-BC,CHK-S-HOST-ASM %s
// RUN: %clang -### -fsycl --offload-arch=igca_30r -fgpu-rdc -S -emit-llvm %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-S-DEVICE-BC,CHK-S-HOST-LL %s
// RUN: %clang -### -fsycl --offload-arch=igca_30r -S -emit-llvm %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-S-DEVICE-BC,CHK-S-HOST-LL %s
// CHK-S-DEVICE-BC: "-cc1"{{.*}} "-fsycl-is-device" {{.*}} "-emit-llvm-bc"
// CHK-S-DEVICE-BC-SAME: "-o" "[[DEVICE_BC:[^"]*\.bc]]"
// CHK-S-DEVICE-BC: llvm-offload-binary{{.*}} "--image=file=[[DEVICE_BC]],
// CHK-S-HOST-ASM: "-cc1"{{.*}} "-fsycl-is-host"{{.*}} "-S"
// CHK-S-HOST-ASM-SAME: "-o" "{{[^"]*}}.s"
// CHK-S-HOST-LL: "-cc1"{{.*}} "-fsycl-is-host"{{.*}} "-emit-llvm"
// CHK-S-HOST-LL-SAME: "-o" "{{[^"]*}}.ll"

/// Check that SYCL compilation defaults to non-relocatable device code, as for
/// CUDA and HIP, and that -fgpu-rdc passes -fgpu-rdc to both the device and the
/// host -cc1 invocation.
// RUN: %clang -### -fsycl --offload-arch=igca_30r -c %s 2>&1 \
// RUN:   | FileCheck -check-prefix=CHK-SYCL-NORDC %s
// RUN: %clang -### -fsycl --offload-arch=igca_30r -fno-gpu-rdc -c %s 2>&1 \
// RUN:   | FileCheck -check-prefix=CHK-SYCL-NORDC %s
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fsycl \
// RUN:   --offload-arch=igca_30r,xe-bmg-g21 -c %s 2>&1 \
// RUN:   | FileCheck -check-prefix=CHK-SYCL-NORDC %s
// RUN: %clang -### -fsycl --offload-arch=igca_30r -fgpu-rdc -c %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-SYCL-RDC,CHK-SYCL-RDC-HOST %s
// RUN: %clang -### -fsycl --offload-arch=igca_30r -fno-gpu-rdc -fgpu-rdc -c %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-SYCL-RDC,CHK-SYCL-RDC-HOST %s
// CHK-SYCL-RDC: "-cc1"{{.*}} "-fsycl-is-device" {{.*}} "-fgpu-rdc"
// CHK-SYCL-RDC-HOST: "-cc1"{{.*}} "-fsycl-is-host" {{.*}} "-fgpu-rdc"
// CHK-SYCL-NORDC-NOT: "-fgpu-rdc"
// CHK-SYCL-NORDC: clang-linker-wrapper{{.*}} "--emit-fatbin-only"
// CHK-SYCL-NORDC: "-cc1"{{.*}} "-fsycl-is-host" {{.*}} "-foffload-include-binary"
// CHK-SYCL-NORDC-NOT: "-fgpu-rdc"

/// -Xarch_device -fgpu-rdc decides for the device compilation.
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fsycl --offload-arch=igca_30r -fsycl-device-only \
// RUN:   -Xarch_device -fgpu-rdc -c %s 2>&1 \
// RUN:   | FileCheck -check-prefix=CHK-SYCL-RDC %s

/// Check the phases graph in non-RDC mode.
// RUN: %clang -ccc-print-phases --target=x86_64-unknown-linux-gnu -fsycl --offload-arch=igca_30r %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-PHASES-NORDC %s
// CHK-PHASES-NORDC: 6: backend, {5}, ir, (device-sycl, igca_30r)
// CHK-PHASES-NORDC-NEXT: 7: offload, "device-sycl (spirv64-unknown-unknown:igca_30r)" {6}, ir
// CHK-PHASES-NORDC-NEXT: 8: llvm-offload-binary, {7}, image, (device-sycl)
// CHK-PHASES-NORDC-NEXT: 9: clang-linker-wrapper, {8}, sycl-fatbin, (device-sycl)
// CHK-PHASES-NORDC-NEXT: 10: offload, "host-sycl (x86_64{{.*}})" {2}, "device-sycl (spirv64{{.*}})" {9}, ir
// CHK-PHASES-NORDC-NEXT: 11: backend, {10}, assembler, (host-sycl)
// CHK-PHASES-NORDC-NEXT: 12: assembler, {11}, object, (host-sycl)
// CHK-PHASES-NORDC-NEXT: 13: clang-linker-wrapper, {12}, image, (host-sycl)

/// With multiple architectures the packaged binary holds an entry per
/// architecture, and a single fat binary is expected to reach the host.
// RUN: %clang -ccc-print-phases --target=x86_64-unknown-linux-gnu -fsycl \
// RUN:   --offload-targets=spirv64-unknown-unknown --offload-arch=xe-pvc --offload-arch=xe-bmg-g21 \
// RUN:   -c %s 2>&1 | FileCheck -check-prefixes=CHK-PHASES-NORDC-ARCHS %s
// CHK-PHASES-NORDC-ARCHS: 7: offload, "device-sycl (spirv64-unknown-unknown:igca_20ca)" {6}, ir
// CHK-PHASES-NORDC-ARCHS: 12: offload, "device-sycl (spirv64-unknown-unknown:igca_40r)" {11}, ir
// CHK-PHASES-NORDC-ARCHS-NEXT: 13: llvm-offload-binary, {7, 12}, image, (device-sycl)
// CHK-PHASES-NORDC-ARCHS-NEXT: 14: clang-linker-wrapper, {13}, sycl-fatbin, (device-sycl)

/// Clang does not support SYCL offloading to NVIDIA GPUs without
/// -foffload-via-llvm.
// RUN: not %clang -### --target=x86_64-unknown-linux-gnu -fsycl \
// RUN:   --offload-arch=sm_80 -c %s 2>&1 \
// RUN:   | FileCheck -check-prefix=CHK-NVPTX %s
// RUN: not %clang -### --target=x86_64-unknown-linux-gnu -fsycl --offload-arch=igca_30r \
// RUN:   --offload-targets=nvptx64-nvidia-cuda -c %s 2>&1 \
// RUN:   | FileCheck -check-prefix=CHK-NVPTX %s
// CHK-NVPTX: error: invalid or unsupported offload target: 'nvptx64-nvidia-cuda'

/// With -foffload-via-llvm, as for HIP, the device code is not finalized at
/// compile time; it is linked when the program is linked.
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fsycl -foffload-via-llvm \
// RUN:   --offload-arch=sm_80 -c %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-NVPTX-VIA-LLVM,CHK-VIA-LLVM-NORDC %s \
// RUN:     --implicit-check-not=clang-linker-wrapper
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fsycl -foffload-via-llvm \
// RUN:   --offload-arch=gfx90a -c %s 2>&1 \
// RUN:   | FileCheck -check-prefix=CHK-VIA-LLVM-NORDC %s \
// RUN:     --implicit-check-not=clang-linker-wrapper
// CHK-NVPTX-VIA-LLVM-NOT: error:
// CHK-NVPTX-VIA-LLVM: "-cc1" "-triple" "nvptx64-nvidia-cuda-llvm"
// CHK-VIA-LLVM-NORDC: llvm-offload-binary"
// CHK-VIA-LLVM-NORDC: "-cc1" "-triple" "x86_64-unknown-linux-gnu"{{.*}} "-foffload-include-binary"

/// Non-RDC mode supports several IGCA targets: each IGCA target gets its own
/// device compile, and all device images go into one fat binary.
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fsycl \
// RUN:   --offload-arch=igca_30r,igca_20 -c %s 2>&1 \
// RUN:   | FileCheck -check-prefix=CHK-NORDC-MULTI-ARCH %s \
// RUN:     --implicit-check-not=error:
// CHK-NORDC-MULTI-ARCH-DAG: "-cc1" "-triple" "spirv64-unknown-unknown"{{.*}} "-fsycl-is-device"{{.*}}-igca_20-
// CHK-NORDC-MULTI-ARCH-DAG: "-cc1" "-triple" "spirv64-unknown-unknown"{{.*}} "-fsycl-is-device"{{.*}}-igca_30r-
// CHK-NORDC-MULTI-ARCH: llvm-offload-binary"
// CHK-NORDC-MULTI-ARCH-SAME: "--image=file={{[^"]*}},triple=spirv64-unknown-unknown,arch=igca_20,
// CHK-NORDC-MULTI-ARCH-SAME: "--image=file={{[^"]*}},triple=spirv64-unknown-unknown,arch=igca_30r,
// CHK-NORDC-MULTI-ARCH: clang-linker-wrapper"{{.*}} "--emit-fatbin-only"
// CHK-NORDC-MULTI-ARCH: "-cc1"{{.*}} "-fsycl-is-host" {{.*}} "-foffload-include-binary"

/// A single target repeated is one target.
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fsycl --offload-arch=igca_30r \
// RUN:   --offload-targets=spirv64-unknown-unknown,spirv64-unknown-unknown -c %s 2>&1 \
// RUN:   | FileCheck -check-prefix=CHK-NORDC-DUP-TRIPLE %s
// CHK-NORDC-DUP-TRIPLE-NOT: error:
// CHK-NORDC-DUP-TRIPLE: clang-linker-wrapper{{.*}} "--emit-fatbin-only"

/// Check that in non-RDC mode clang-linker-wrapper finalizes the packaged
/// device images into a fat binary rather than a host object, and that the
/// binary is included into the host compilation via -foffload-include-binary.
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fsycl --offload-arch=igca_30r -c %s 2>&1 \
// RUN:   | FileCheck -check-prefix=CHK-NORDC-INCLUDE %s \
// RUN:     --implicit-check-not='"-fembed-offload-object='
// CHK-NORDC-INCLUDE: clang-linker-wrapper{{.*}} "--linker-path={{.*}}clang-sycl-linker" "--emit-fatbin-only" "-o" "[[FB:.*]].syclfb"
// CHK-NORDC-INCLUDE: "-cc1"{{.*}} "-fsycl-is-host"{{.*}} "-foffload-include-binary" "[[FB]].syclfb"

/// Conversely, RDC mode embeds unlinked device code via -fembed-offload-object.
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fsycl --offload-arch=igca_30r -fgpu-rdc %s 2>&1 \
// RUN:   | FileCheck -check-prefix=CHK-RDC-EMBED %s \
// RUN:     --implicit-check-not='"-foffload-include-binary"' \
// RUN:     --implicit-check-not='"--emit-fatbin-only"'
// CHK-RDC-EMBED: "-cc1"{{.*}} "-fsycl-is-host"{{.*}} "-fembed-offload-object=

/// -v reaches the per-TU device finalize and the wrapper itself.
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fsycl --offload-arch=igca_30r -v -c %s 2>&1 \
// RUN:   | FileCheck -check-prefix=CHK-NORDC-VERBOSE %s
// CHK-NORDC-VERBOSE: clang-linker-wrapper{{.*}} "--device-compiler=spirv64-unknown-unknown=-v"
// CHK-NORDC-VERBOSE-SAME: "--wrapper-verbose"
// CHK-NORDC-VERBOSE-SAME: "--emit-fatbin-only"

/// -flto on a SYCL command line requests *host* LTO. It must not divert the
/// per-TU device finalize to llvm-lto, which would write bitcode where a
/// finalized device image is expected; the device link is unaffected and the
/// binary is still included at compile time.
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fsycl --offload-arch=igca_30r \
// RUN:   -flto -c %s 2>&1 | FileCheck -check-prefix=CHK-NORDC-LTO %s \
// RUN:     --implicit-check-not=llvm-lto
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fsycl --offload-arch=igca_30r \
// RUN:   -flto %s 2>&1 | FileCheck -check-prefix=CHK-NORDC-LTO %s \
// RUN:     --implicit-check-not=llvm-lto
// CHK-NORDC-LTO: clang-linker-wrapper{{.*}} "--linker-path={{.*}}clang-sycl-linker" "--emit-fatbin-only"
// CHK-NORDC-LTO: "-cc1"{{.*}} "-fsycl-is-host"{{.*}} "-foffload-include-binary"

// Check that --allow-partial-linkage and --create-library are not passed to
// clang-linker-wrapper for SYCL (they are spirv-link flags, not clang-sycl-linker flags).
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fsycl --offload-arch=igca_30r %s 2>&1 \
// RUN:   | FileCheck -check-prefix=CHECK-NO-SPIRVLINK-FLAGS %s
// CHECK-NO-SPIRVLINK-FLAGS-NOT: --device-linker=spirv64-unknown-unknown=--allow-partial-linkage
// CHECK-NO-SPIRVLINK-FLAGS-NOT: --device-linker=spirv64-unknown-unknown=--create-library

/// Check -fsycl-device-image-split= is forwarded to clang-sycl-linker as the
/// corresponding --module-split-mode= value.
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fsycl --offload-arch=igca_30r -fsycl-device-image-split=kernel %s 2>&1 \
// RUN:   | FileCheck -check-prefix=CHK-SPLIT-KERNEL %s
// CHK-SPLIT-KERNEL: clang-linker-wrapper{{.*}}"--device-linker=spirv64-unknown-unknown=--module-split-mode=kernel"
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fsycl --offload-arch=igca_30r -fsycl-device-image-split=translation_unit %s 2>&1 \
// RUN:   | FileCheck -check-prefix=CHK-SPLIT-TU %s
// CHK-SPLIT-TU: clang-linker-wrapper{{.*}}"--device-linker=spirv64-unknown-unknown=--module-split-mode=translation_unit"
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fsycl --offload-arch=igca_30r -fsycl-device-image-split=link_unit %s 2>&1 \
// RUN:   | FileCheck -check-prefix=CHK-SPLIT-LU %s
// CHK-SPLIT-LU: clang-linker-wrapper{{.*}}"--device-linker=spirv64-unknown-unknown=--module-split-mode=link_unit"

/// Check the bare -fsycl-device-image-split flag aliases to 'translation_unit'.
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fsycl --offload-arch=igca_30r -fsycl-device-image-split %s 2>&1 \
// RUN:   | FileCheck -check-prefix=CHK-SPLIT-TU %s

/// Check that without -fsycl-device-image-split, no --module-split-mode= is passed.
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fsycl --offload-arch=igca_30r %s 2>&1 \
// RUN:   | FileCheck -check-prefix=CHK-NO-SPLIT %s
// CHK-NO-SPLIT-NOT: --module-split-mode=

/// Check an invalid -fsycl-device-image-split= value is diagnosed.
// RUN: not %clang -### --target=x86_64-unknown-linux-gnu -fsycl --offload-arch=igca_30r -fsycl-device-image-split=bogus %s 2>&1 \
// RUN:   | FileCheck -check-prefix=CHK-SPLIT-INVALID %s
// CHK-SPLIT-INVALID: error: invalid value 'bogus' in '-fsycl-device-image-split='

/// Check -fsycl-device-image-split is unused with -fgpu-rdc when not linking
/// (e.g. -c).
// RUN: %clang -### -c --target=x86_64-unknown-linux-gnu -fsycl --offload-arch=igca_30r -fgpu-rdc -fsycl-device-image-split=kernel %s 2>&1 \
// RUN:   | FileCheck -check-prefix=CHK-SPLIT-UNUSED %s
// CHK-SPLIT-UNUSED: warning: argument unused during compilation: '-fsycl-device-image-split=kernel'

/// In non-RDC mode the split does happen while compiling.
// RUN: %clang -### -c --target=x86_64-unknown-linux-gnu -fsycl --offload-arch=igca_30r \
// RUN:   -fsycl-device-image-split=kernel %s 2>&1 \
// RUN:   | FileCheck -check-prefix=CHK-SPLIT-KERNEL %s \
// RUN:     --implicit-check-not='argument unused during compilation'

/// Check for option incompatibility with -fsycl
// RUN: not %clang -### -fsycl --offload-arch=igca_30r -ffreestanding %s 2>&1 \
// RUN:   | FileCheck -check-prefix=CHK-INCOMPATIBILITY %s -DINCOMPATOPT=-ffreestanding
// RUN: not %clang -### -fsycl --offload-arch=igca_30r -static-libstdc++ %s 2>&1 \
// RUN:   | FileCheck -check-prefix=CHK-INCOMPATIBILITY %s -DINCOMPATOPT=-static-libstdc++
// CHK-INCOMPATIBILITY: error: invalid argument '[[INCOMPATOPT]]' not allowed with '-fsycl'

/// SYCL has no default device, so compiling a source file needs
/// --offload-arch or --offload-targets.
// RUN: not %clang -### --target=x86_64-unknown-linux-gnu -fsycl -c %s 2>&1 \
// RUN:   | FileCheck -check-prefix=CHK-NO-DEVICE %s
// CHK-NO-DEVICE: error: '-fsycl' requires '--offload-arch' or '--offload-targets'

/// An Intel GPU has no default device, so --offload-targets alone is an error
/// for each target.
// RUN: not %clang -### --target=x86_64-unknown-linux-gnu -fsycl \
// RUN:   --offload-targets=spirv64-unknown-unknown,spirv64-intel -c %s 2>&1 \
// RUN:   | FileCheck -check-prefix=CHK-TARGET-NO-ARCH %s
// CHK-TARGET-NO-ARCH-DAG: error: SYCL target 'spirv64-unknown-unknown' requires '--offload-arch'
// CHK-TARGET-NO-ARCH-DAG: error: SYCL target 'spirv64-intel' requires '--offload-arch'

/// Linking object files and host-only compiles need neither option.
// RUN: touch %t.o
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fsycl %t.o 2>&1 \
// RUN:   | FileCheck -check-prefix=CHK-LINK-OK %s --implicit-check-not=error:
// CHK-LINK-OK: clang-linker-wrapper"
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fsycl \
// RUN:   --offload-host-only -c %s 2>&1 \
// RUN:   | FileCheck -check-prefix=CHK-NO-DEVICE-OK %s \
// RUN:     --implicit-check-not=error:
// CHK-NO-DEVICE-OK: "-cc1"
