// REQUIRES: hexagon-registered-target

// Packaged Hexagon builtins are found in <resource-dir>/lib/hexagon/<variant>
// for every Hexagon target that links compiler-rt builtins. The variant is
// derived from the CPU and the -G0 / -fpic flags. The resource dir is captured
// from the -resource-dir argument, so each check matches the full path.
//
// Linux (musl) still links -lclang_rt.builtins-hexagon; see the TODO in
// Hexagon.cpp.

// -----------------------------------------------------------------------------
// Builtins archive for each Hexagon OS and libc
// -----------------------------------------------------------------------------
// RUN: %clang --target=hexagon-none-elf -mcpu=hexagonv68 --rtlib=compiler-rt --sysroot= \
// RUN:   -ccc-install-dir %S/Inputs/hexagon_tree/Tools/bin -### %s 2>&1 | FileCheck -check-prefix=CHECK-NONE %s
// CHECK-NONE: "-resource-dir" "[[RESOURCE:[^"]+]]"
// CHECK-NONE: "[[RESOURCE]]{{/|\\\\}}lib{{/|\\\\}}hexagon{{/|\\\\}}v68{{/|\\\\}}libclang_rt.builtins.a"

// RUN: %clang --target=hexagon-unknown-elf -mcpu=hexagonv68 --rtlib=compiler-rt --sysroot= \
// RUN:   -ccc-install-dir %S/Inputs/hexagon_tree/Tools/bin -### %s 2>&1 | FileCheck -check-prefix=CHECK-UNKNOWN-ELF %s
// CHECK-UNKNOWN-ELF: "-resource-dir" "[[RESOURCE:[^"]+]]"
// CHECK-UNKNOWN-ELF: "[[RESOURCE]]{{/|\\\\}}lib{{/|\\\\}}hexagon{{/|\\\\}}v68{{/|\\\\}}libclang_rt.builtins.a"

// RUN: %clang --target=hexagon-none-elf --cstdlib=picolibc -mcpu=hexagonv68 --sysroot= \
// RUN:   -ccc-install-dir %S/Inputs/hexagon_tree/Tools/bin -### %s 2>&1 | FileCheck -check-prefix=CHECK-PICOLIBC %s
// CHECK-PICOLIBC: "-resource-dir" "[[RESOURCE:[^"]+]]"
// CHECK-PICOLIBC: "[[RESOURCE]]{{/|\\\\}}lib{{/|\\\\}}hexagon{{/|\\\\}}v68{{/|\\\\}}libclang_rt.builtins.a"

// RUN: %clang --target=hexagon-h2-elf --cstdlib=picolibc -mcpu=hexagonv68 --sysroot= \
// RUN:   -ccc-install-dir %S/Inputs/hexagon_tree/Tools/bin -### %s 2>&1 | FileCheck -check-prefix=CHECK-H2 %s
// CHECK-H2: "-resource-dir" "[[RESOURCE:[^"]+]]"
// CHECK-H2: "[[RESOURCE]]{{/|\\\\}}lib{{/|\\\\}}hexagon{{/|\\\\}}v68{{/|\\\\}}libclang_rt.builtins.a"

// -----------------------------------------------------------------------------
// Variant selection: -G0 and -fpic select the matching packaged directory
// -----------------------------------------------------------------------------
// RUN: %clang --target=hexagon-none-elf -mcpu=hexagonv68 -G0 -fpic --rtlib=compiler-rt --sysroot= \
// RUN:   -ccc-install-dir %S/Inputs/hexagon_tree/Tools/bin -### %s 2>&1 | FileCheck -check-prefix=CHECK-VARIANT-NONE %s
// CHECK-VARIANT-NONE: "-resource-dir" "[[RESOURCE:[^"]+]]"
// CHECK-VARIANT-NONE: "[[RESOURCE]]{{/|\\\\}}lib{{/|\\\\}}hexagon{{/|\\\\}}v68-G0-pic{{/|\\\\}}libclang_rt.builtins.a"

// RUN: %clang --target=hexagon-none-elf --cstdlib=picolibc -mcpu=hexagonv68 -G0 --sysroot= \
// RUN:   -ccc-install-dir %S/Inputs/hexagon_tree/Tools/bin -### %s 2>&1 | FileCheck -check-prefix=CHECK-VARIANT-PICOLIBC %s
// CHECK-VARIANT-PICOLIBC: "-resource-dir" "[[RESOURCE:[^"]+]]"
// CHECK-VARIANT-PICOLIBC: "[[RESOURCE]]{{/|\\\\}}lib{{/|\\\\}}hexagon{{/|\\\\}}v68-G0{{/|\\\\}}libclang_rt.builtins.a"

// -----------------------------------------------------------------------------
// Runtime selection: -lgcc by default, builtins archive with --rtlib=compiler-rt
// -----------------------------------------------------------------------------
// RUN: %clang --target=hexagon-none-elf -mcpu=hexagonv68 --sysroot= \
// RUN:   -ccc-install-dir %S/Inputs/hexagon_tree/Tools/bin -### %s 2>&1 | FileCheck -check-prefix=CHECK-RT-DEFAULT %s
// CHECK-RT-DEFAULT: "-lgcc"
// CHECK-RT-DEFAULT-NOT: "{{.*}}libclang_rt.builtins.a"
// CHECK-RT-DEFAULT-NOT: "-lgcc_s"
// CHECK-RT-DEFAULT-NOT: "-lunwind"

// RUN: %clang --target=hexagon-none-elf -mcpu=hexagonv68 --rtlib=compiler-rt --sysroot= \
// RUN:   -ccc-install-dir %S/Inputs/hexagon_tree/Tools/bin -### %s 2>&1 | FileCheck -check-prefix=CHECK-RT-COMPILER-RT %s
// CHECK-RT-COMPILER-RT: "-resource-dir" "[[RESOURCE:[^"]+]]"
// CHECK-RT-COMPILER-RT: "[[RESOURCE]]{{/|\\\\}}lib{{/|\\\\}}hexagon{{/|\\\\}}v68{{/|\\\\}}libclang_rt.builtins.a"
// CHECK-RT-COMPILER-RT-NOT: "-lgcc"
// CHECK-RT-COMPILER-RT-NOT: "-lgcc_s"
// CHECK-RT-COMPILER-RT-NOT: "-lunwind"

// RUN: %clang --target=hexagon-none-elf --cstdlib=picolibc -mcpu=hexagonv68 --sysroot= \
// RUN:   -ccc-install-dir %S/Inputs/hexagon_tree/Tools/bin -### %s 2>&1 | FileCheck -check-prefix=CHECK-RT-PICOLIBC %s
// CHECK-RT-PICOLIBC: "-resource-dir" "[[RESOURCE:[^"]+]]"
// CHECK-RT-PICOLIBC: "[[RESOURCE]]{{/|\\\\}}lib{{/|\\\\}}hexagon{{/|\\\\}}v68{{/|\\\\}}libclang_rt.builtins.a"
// CHECK-RT-PICOLIBC: "-lunwind"
// CHECK-RT-PICOLIBC-NOT: "-lgcc"
// CHECK-RT-PICOLIBC-NOT: "-lgcc_s"
