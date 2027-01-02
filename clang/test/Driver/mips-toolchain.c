// UNSUPPORTED: system-windows

// Verify that mips*-*-elf triples are handled by the BareMetal toolchain.

// GNU ld for mips*-elf only has the elf32ebmip and elf32elmip emulations, so
// there is no -m, only -EB or -EL.

// RUN: %clang -### %s -fuse-ld=lld -B%S/Inputs/lld --target=mips-none-elf --sysroot= 2>&1 \
// RUN:   | FileCheck -check-prefix=MIPS-BAREMETAL %s
// MIPS-BAREMETAL: "-cc1" "-triple" "mips-unknown-none-elf"
// MIPS-BAREMETAL: "{{.*}}/Inputs/lld/ld.lld"
// MIPS-BAREMETAL-SAME: "-Bstatic" "-EB"

// RUN: %clang -### %s -fuse-ld=lld -B%S/Inputs/lld --target=mipsel-none-elf --sysroot= 2>&1 \
// RUN:   | FileCheck -check-prefix=MIPSEL-BAREMETAL %s
// MIPSEL-BAREMETAL: "-cc1" "-triple" "mipsel-unknown-none-elf"
// MIPSEL-BAREMETAL: "{{.*}}/Inputs/lld/ld.lld"
// MIPSEL-BAREMETAL-SAME: "-Bstatic" "-EL"

// RUN: %clang -### %s -fuse-ld=lld -B%S/Inputs/lld --target=mips64-elf --sysroot= 2>&1 \
// RUN:   | FileCheck -check-prefix=MIPS64-BAREMETAL %s
// MIPS64-BAREMETAL: "-cc1" "-triple" "mips64-unknown-unknown-elf"
// MIPS64-BAREMETAL: "{{.*}}/Inputs/lld/ld.lld"
// MIPS64-BAREMETAL-SAME: "-Bstatic" "-EB"

// RUN: %clang -### %s -fuse-ld=lld -B%S/Inputs/lld --target=mips64el-elf --sysroot= 2>&1 \
// RUN:   | FileCheck -check-prefix=MIPS64EL-BAREMETAL %s
// MIPS64EL-BAREMETAL: "-cc1" "-triple" "mips64el-unknown-unknown-elf"
// MIPS64EL-BAREMETAL: "{{.*}}/Inputs/lld/ld.lld"
// MIPS64EL-BAREMETAL-SAME: "-Bstatic" "-EL"

// GNU ld for mips*-mti-elf and mips*-img-elf has the usual emulations.

// RUN: %clang -### %s -fuse-ld=lld -B%S/Inputs/lld --target=mips-mti-elf --sysroot= 2>&1 \
// RUN:   | FileCheck -check-prefix=MIPS-MTI-BAREMETAL %s
// MIPS-MTI-BAREMETAL: "-cc1" "-triple" "mips-mti-unknown-elf"
// MIPS-MTI-BAREMETAL: "{{.*}}/Inputs/lld/ld.lld"
// MIPS-MTI-BAREMETAL-SAME: "-Bstatic" "-m" "elf32btsmip" "-EB"

// RUN: %clang -### %s -fuse-ld=lld -B%S/Inputs/lld --target=mipsel-img-elf --sysroot= 2>&1 \
// RUN:   | FileCheck -check-prefix=MIPSEL-IMG-BAREMETAL %s
// MIPSEL-IMG-BAREMETAL: "-cc1" "-triple" "mipsel-img-unknown-elf"
// MIPSEL-IMG-BAREMETAL: "{{.*}}/Inputs/lld/ld.lld"
// MIPSEL-IMG-BAREMETAL-SAME: "-Bstatic" "-m" "elf32ltsmip" "-EL"

// RUN: %clang -### %s -fuse-ld=lld -B%S/Inputs/lld --target=mips64-mti-elf -mabi=n32 --sysroot= 2>&1 \
// RUN:   | FileCheck -check-prefix=MIPS64-MTI-N32-BAREMETAL %s
// MIPS64-MTI-N32-BAREMETAL: "-cc1" "-triple" "mips64-mti-unknown-elf"
// MIPS64-MTI-N32-BAREMETAL: "{{.*}}/Inputs/lld/ld.lld"
// MIPS64-MTI-N32-BAREMETAL-SAME: "-Bstatic" "-m" "elf32btsmipn32" "-EB"

// Without a GCC toolchain, crt0.o and the C library are linked.

// RUN: %clang -### %s -fuse-ld=lld -B%S/Inputs/lld --target=mipsel-elf --sysroot=%S/Inputs/basic_mips_elf_tree/mipsel-elf 2>&1 \
// RUN:   | FileCheck -check-prefix=MIPSEL-NOGCC %s
// MIPSEL-NOGCC: "{{.*}}/Inputs/lld/ld.lld"
// MIPSEL-NOGCC-SAME: "{{.*}}/Inputs/basic_mips_elf_tree/mipsel-elf/lib{{/|\\\\}}crt0.o"
// MIPSEL-NOGCC-SAME: "--start-group" "{{.*}}libclang_rt.builtins{{.*}}.a" "-lc" "--end-group"

// With a GCC toolchain, link as GCC does for mips*-elf: crti.o, crtbegin.o,
// crtend.o and crtn.o, and only libgcc. crt0.o and the C library come from
// the linker script given with -T, which goes last.

// RUN: %clang -### %s -fuse-ld=ld --target=mipsel-elf --rtlib=platform --sysroot= \
// RUN:   --gcc-toolchain=%S/Inputs/basic_mips_elf_tree -T idt.ld 2>&1 \
// RUN:   | FileCheck -check-prefix=MIPSEL-GCC %s
// MIPSEL-GCC-NOT: warning:
// MIPSEL-GCC: "-internal-isystem" "{{.*}}/Inputs/basic_mips_elf_tree/lib/gcc/mipsel-elf/16.2.0/../../..{{/|\\\\}}..{{/|\\\\}}mipsel-elf{{/|\\\\}}include"
// MIPSEL-GCC-SAME: "-internal-isystem" "{{.*}}/Inputs/basic_mips_elf_tree/lib/gcc/mipsel-elf/16.2.0/../../..{{/|\\\\}}..{{/|\\\\}}mipsel-elf{{/|\\\\}}sys-include"
// MIPSEL-GCC: "{{.*}}/Inputs/basic_mips_elf_tree/lib/gcc/mipsel-elf/16.2.0/../../..{{/|\\\\}}..{{/|\\\\}}mipsel-elf/bin{{/|\\\\}}ld"
// MIPSEL-GCC-SAME: "-Bstatic" "-EL"
// MIPSEL-GCC-NOT: crt0.o
// MIPSEL-GCC-SAME: "{{.*}}/Inputs/basic_mips_elf_tree/lib/gcc/mipsel-elf/16.2.0{{/|\\\\}}crti.o"
// MIPSEL-GCC-SAME: "{{.*}}/Inputs/basic_mips_elf_tree/lib/gcc/mipsel-elf/16.2.0{{/|\\\\}}crtbegin.o"
// MIPSEL-GCC-SAME: "-L{{.*}}/Inputs/basic_mips_elf_tree/lib/gcc/mipsel-elf/16.2.0"
// MIPSEL-GCC-SAME: "-L{{.*}}/Inputs/basic_mips_elf_tree/lib/gcc/mipsel-elf/16.2.0/../../..{{/|\\\\}}..{{/|\\\\}}mipsel-elf/lib"
// MIPSEL-GCC-SAME: "--start-group" "-lgcc" "--end-group"
// MIPSEL-GCC-SAME: "{{.*}}/Inputs/basic_mips_elf_tree/lib/gcc/mipsel-elf/16.2.0{{/|\\\\}}crtend.o"
// MIPSEL-GCC-SAME: "{{.*}}/Inputs/basic_mips_elf_tree/lib/gcc/mipsel-elf/16.2.0{{/|\\\\}}crtn.o" "-T" "idt.ld"

// RUN: %clang -### %s -fuse-ld=ld --target=mipsel-elf --rtlib=platform --sysroot= -msoft-float \
// RUN:   --gcc-toolchain=%S/Inputs/basic_mips_elf_tree 2>&1 \
// RUN:   | FileCheck -check-prefix=MIPSEL-GCC-SOFT %s
// MIPSEL-GCC-SOFT-NOT: warning:
// MIPSEL-GCC-SOFT: "-Bstatic" "-EL"
// MIPSEL-GCC-SOFT-SAME: "{{.*}}/Inputs/basic_mips_elf_tree/lib/gcc/mipsel-elf/16.2.0/soft-float{{/|\\\\}}crti.o"
// MIPSEL-GCC-SOFT-SAME: "{{.*}}/Inputs/basic_mips_elf_tree/lib/gcc/mipsel-elf/16.2.0/soft-float{{/|\\\\}}crtbegin.o"
// MIPSEL-GCC-SOFT-SAME: "-L{{.*}}/Inputs/basic_mips_elf_tree/lib/gcc/mipsel-elf/16.2.0/soft-float"
// MIPSEL-GCC-SOFT-SAME: "-L{{.*}}/Inputs/basic_mips_elf_tree/lib/gcc/mipsel-elf/16.2.0/../../..{{/|\\\\}}..{{/|\\\\}}mipsel-elf/lib/soft-float"
// MIPSEL-GCC-SOFT-SAME: "--start-group" "-lgcc" "--end-group"
// MIPSEL-GCC-SOFT-SAME: "{{.*}}/Inputs/basic_mips_elf_tree/lib/gcc/mipsel-elf/16.2.0/soft-float{{/|\\\\}}crtend.o"
// MIPSEL-GCC-SOFT-SAME: "{{.*}}/Inputs/basic_mips_elf_tree/lib/gcc/mipsel-elf/16.2.0/soft-float{{/|\\\\}}crtn.o"

// The mipsel-elf GCC has big-endian multilibs in eb.

// RUN: %clang -### %s -fuse-ld=ld --target=mipsel-elf -EB --rtlib=platform --sysroot= -msoft-float \
// RUN:   --gcc-toolchain=%S/Inputs/basic_mips_elf_tree 2>&1 \
// RUN:   | FileCheck -check-prefix=MIPS-GCC-SOFT-EB %s
// RUN: %clang -### %s -fuse-ld=ld --target=mips-elf --rtlib=platform --sysroot= -msoft-float \
// RUN:   --gcc-install-dir=%S/Inputs/basic_mips_elf_tree/lib/gcc/mipsel-elf/16.2.0/ 2>&1 \
// RUN:   | FileCheck -check-prefix=MIPS-GCC-SOFT-EB %s
// MIPS-GCC-SOFT-EB-NOT: warning:
// MIPS-GCC-SOFT-EB: "-cc1" "-triple" "mips-unknown-unknown-elf"
// MIPS-GCC-SOFT-EB: "-Bstatic" "-EB"
// MIPS-GCC-SOFT-EB-SAME: "{{.*}}/Inputs/basic_mips_elf_tree/lib/gcc/mipsel-elf/16.2.0{{/?}}/soft-float/eb{{/|\\\\}}crti.o"
// MIPS-GCC-SOFT-EB-SAME: "{{.*}}/Inputs/basic_mips_elf_tree/lib/gcc/mipsel-elf/16.2.0{{/?}}/soft-float/eb{{/|\\\\}}crtbegin.o"
// MIPS-GCC-SOFT-EB-SAME: "-L{{.*}}/Inputs/basic_mips_elf_tree/lib/gcc/mipsel-elf/16.2.0{{/?}}/soft-float/eb"
// MIPS-GCC-SOFT-EB-SAME: "-L{{.*}}/Inputs/basic_mips_elf_tree/lib/gcc/mipsel-elf/16.2.0{{/?}}/../../..{{/|\\\\}}..{{/|\\\\}}mipsel-elf/lib/soft-float/eb"
// MIPS-GCC-SOFT-EB-SAME: "--start-group" "-lgcc" "--end-group"
// MIPS-GCC-SOFT-EB-SAME: "{{.*}}/Inputs/basic_mips_elf_tree/lib/gcc/mipsel-elf/16.2.0{{/?}}/soft-float/eb{{/|\\\\}}crtend.o"
// MIPS-GCC-SOFT-EB-SAME: "{{.*}}/Inputs/basic_mips_elf_tree/lib/gcc/mipsel-elf/16.2.0{{/?}}/soft-float/eb{{/|\\\\}}crtn.o"

// RUN: %clangxx -### %s -fuse-ld=ld --target=mipsel-elf --rtlib=platform --sysroot= -msoft-float \
// RUN:   --gcc-toolchain=%S/Inputs/basic_mips_elf_tree 2>&1 \
// RUN:   | FileCheck -check-prefix=MIPSEL-GCC-CXX %s
// MIPSEL-GCC-CXX: "-internal-isystem" "{{.*}}/Inputs/basic_mips_elf_tree/lib/gcc/mipsel-elf/16.2.0/../../..{{/|\\\\}}..{{/|\\\\}}mipsel-elf/include/c++/16.2.0"
// MIPSEL-GCC-CXX-SAME: "-internal-isystem" "{{.*}}/Inputs/basic_mips_elf_tree/lib/gcc/mipsel-elf/16.2.0/../../..{{/|\\\\}}..{{/|\\\\}}mipsel-elf/include/c++/16.2.0/mipsel-elf/soft-float"
// MIPSEL-GCC-CXX: "-lstdc++" "-lm" "--start-group" "-lgcc" "--end-group"
