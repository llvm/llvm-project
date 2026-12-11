// Fixed vector lengths, which differ between streaming and non-streaming mode.
// RUN: %clang_cc1 -triple aarch64-none-linux-gnu -target-feature +sve \
// RUN:   -target-feature +sme -mvscale-min=2 -mvscale-max=2 \
// RUN:   -mvscale-streaming-min=4 -mvscale-streaming-max=4 \
// RUN:   -fclangir -emit-cir %s -o %t-fixed.cir
// RUN: FileCheck --check-prefix=CIR-FIXED --input-file=%t-fixed.cir %s
// RUN: %clang_cc1 -triple aarch64-none-linux-gnu -target-feature +sve \
// RUN:   -target-feature +sme -mvscale-min=2 -mvscale-max=2 \
// RUN:   -mvscale-streaming-min=4 -mvscale-streaming-max=4 \
// RUN:   -fclangir -emit-llvm %s -o %t-fixed-cir.ll
// RUN: FileCheck --check-prefix=LLVM-FIXED --input-file=%t-fixed-cir.ll %s
// RUN: %clang_cc1 -triple aarch64-none-linux-gnu -target-feature +sve \
// RUN:   -target-feature +sme -mvscale-min=2 -mvscale-max=2 \
// RUN:   -mvscale-streaming-min=4 -mvscale-streaming-max=4 \
// RUN:   -emit-llvm %s -o %t-fixed.ll
// RUN: FileCheck --check-prefix=LLVM-FIXED --input-file=%t-fixed.ll %s

// The default range for SVE.
// RUN: %clang_cc1 -triple aarch64-none-linux-gnu -target-feature +sve \
// RUN:   -target-feature +sme -fclangir -emit-cir %s -o %t-default.cir
// RUN: FileCheck --check-prefix=CIR-DEFAULT --input-file=%t-default.cir %s
// RUN: %clang_cc1 -triple aarch64-none-linux-gnu -target-feature +sve \
// RUN:   -target-feature +sme -fclangir -emit-llvm %s -o %t-default-cir.ll
// RUN: FileCheck --check-prefix=LLVM-DEFAULT --input-file=%t-default-cir.ll %s
// RUN: %clang_cc1 -triple aarch64-none-linux-gnu -target-feature +sve \
// RUN:   -target-feature +sme -emit-llvm %s -o %t-default.ll
// RUN: FileCheck --check-prefix=LLVM-DEFAULT --input-file=%t-default.ll %s

// Without SVE, only streaming functions have a range.
// RUN: %clang_cc1 -triple aarch64-none-linux-gnu -target-feature +sme \
// RUN:   -fclangir -emit-cir %s -o %t-sme.cir
// RUN: FileCheck --check-prefix=CIR-SME --input-file=%t-sme.cir %s
// RUN: %clang_cc1 -triple aarch64-none-linux-gnu -target-feature +sme \
// RUN:   -fclangir -emit-llvm %s -o %t-sme-cir.ll
// RUN: FileCheck --check-prefix=LLVM-SME --input-file=%t-sme-cir.ll %s
// RUN: %clang_cc1 -triple aarch64-none-linux-gnu -target-feature +sme \
// RUN:   -emit-llvm %s -o %t-sme.ll
// RUN: FileCheck --check-prefix=LLVM-SME --input-file=%t-sme.ll %s

void func(void) {}
__arm_locally_streaming void func2(void) {}
void func3(void) __arm_streaming_compatible {}

// CIR-FIXED: cir.func {{.*}} @func() attributes {{{.*}}vscale_range = #cir.vscale_range<min = 2, max = 2>}
// CIR-FIXED: cir.func {{.*}} @func2() attributes {{{.*}}vscale_range = #cir.vscale_range<min = 4, max = 4>}
// CIR-FIXED: cir.func {{.*}} @func3() attributes {{{.*}}vscale_range = #cir.vscale_range<min = 2, max = 4>}

// LLVM-FIXED: define {{.*}} @func() #[[FUNC:[0-9]+]]
// LLVM-FIXED: define {{.*}} @func2() #[[FUNC2:[0-9]+]]
// LLVM-FIXED: define {{.*}} @func3() #[[FUNC3:[0-9]+]]
// LLVM-FIXED: attributes #[[FUNC]] = { {{.*}}vscale_range(2,2)
// LLVM-FIXED: attributes #[[FUNC2]] = { {{.*}}vscale_range(4,4)
// LLVM-FIXED: attributes #[[FUNC3]] = { {{.*}}vscale_range(2,4)

// CIR-DEFAULT: cir.func {{.*}} @func() attributes {{{.*}}vscale_range = #cir.vscale_range<min = 1, max = 16>}
// CIR-DEFAULT: cir.func {{.*}} @func2() attributes {{{.*}}vscale_range = #cir.vscale_range<min = 1, max = 16>}
// CIR-DEFAULT: cir.func {{.*}} @func3() attributes {{{.*}}vscale_range = #cir.vscale_range<min = 1, max = 16>}

// LLVM-DEFAULT: define {{.*}} @func() #[[FUNC:[0-9]+]]
// LLVM-DEFAULT: attributes #[[FUNC]] = { {{.*}}vscale_range(1,16)

// CIR-SME: cir.func {{.*}} @func()
// CIR-SME-NOT: vscale_range
// CIR-SME: cir.func {{.*}} @func2() attributes {{{.*}}vscale_range = #cir.vscale_range<min = 1, max = 16>}
// CIR-SME: cir.func {{.*}} @func3()
// CIR-SME-NOT: vscale_range

// LLVM-SME: define {{.*}} @func() #[[FUNC:[0-9]+]]
// LLVM-SME: define {{.*}} @func2() #[[FUNC2:[0-9]+]]
// LLVM-SME: attributes #[[FUNC]] = {
// LLVM-SME-NOT: vscale_range
// LLVM-SME: attributes #[[FUNC2]] = { {{.*}}vscale_range(1,16)
