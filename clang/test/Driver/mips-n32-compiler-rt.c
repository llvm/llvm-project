/// N32 runtimes in the old layout are named mipsn32{,el} so that they do not
/// collide with the N64 ones.

// RUN: %clang --target=mips64-linux-gnuabin32 -rtlib=compiler-rt -print-libgcc-file-name -resource-dir=%S/Inputs/resource_dir_mips_n32 | FileCheck %s --check-prefix=N32
// RUN: %clang --target=mips64-linux-gnuabi64 -mabi=n32 -rtlib=compiler-rt -print-libgcc-file-name -resource-dir=%S/Inputs/resource_dir_mips_n32 | FileCheck %s --check-prefix=N32
// RUN: %clang --target=mips64el-linux-gnuabin32 -rtlib=compiler-rt -print-libgcc-file-name -resource-dir=%S/Inputs/resource_dir_mips_n32 | FileCheck %s --check-prefix=N32EL
// RUN: %clang --target=mips64el-linux-gnuabin32 -mabi=64 -rtlib=compiler-rt -print-libgcc-file-name -resource-dir=%S/Inputs/resource_dir_mips_n32 | FileCheck %s --check-prefix=N64EL

// N32:   {{/|\\}}libclang_rt.builtins-mipsn32.a
// N32EL: {{/|\\}}libclang_rt.builtins-mipsn32el.a
// N64EL: {{/|\\}}libclang_rt.builtins-mips64el.a
