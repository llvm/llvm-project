// Test the -gbtf and -gprune-btf/-gno-prune-btf flags in the Clang driver.
// Claimed and ignored for assembler input.
// RUN: %clang --target=x86_64-pc-windows-msvc -gbtf -gprune-btf -x assembler -c -### /dev/null 2>&1 \
// RUN:   | FileCheck -check-prefix=ASM %s
// RUN: %clang --target=x86_64-linux-gnu -gbtf -gno-prune-btf -x assembler -c -### /dev/null 2>&1 \
// RUN:   | FileCheck -check-prefix=ASM %s
// ASM: "-cc1as"
// ASM-NOT: warning: argument unused
// ASM-NOT: -debug-info-kind
//
// A link-only invocation must accept the same debug flags as compilation.
// RUN: touch %t.o
// RUN: %clang --target=x86_64-linux-gnu -Werror -gbtf -### %t.o 2>&1 \
// RUN:   | FileCheck -check-prefix=LINK %s
// LINK-NOT: argument unused
//
// -gbtf alone on ELF enables BTF and IR debug metadata without forcing DWARF.
// RUN: %clang --target=x86_64-linux-gnu -gbtf -### %s 2>&1 \
// RUN:   | FileCheck -check-prefix=BTF-ONLY %s
// RUN: %clang --target=aarch64-linux-gnu -gbtf -### %s 2>&1 \
// RUN:   | FileCheck -check-prefix=BTF-ONLY %s
// RUN: %clang --target=x86_64-linux-gnu -gbtf -g0 -### %s 2>&1 \
// RUN:   | FileCheck -check-prefix=BTF-ONLY %s
// RUN: %clang --target=x86_64-linux-gnu -g0 -gbtf -### %s 2>&1 \
// RUN:   | FileCheck -check-prefix=BTF-ONLY %s
//
// -g -gbtf emits both DWARF and BTF.
// RUN: %clang --target=x86_64-linux-gnu -g -gbtf -### %s 2>&1 \
// RUN:   | FileCheck -check-prefix=BTF-DWARF %s
//
// Line-only DWARF must not strip the function prototype needed by BTF.
// RUN: %clang --target=x86_64-linux-gnu -gbtf -gline-tables-only -S -emit-llvm %s -o - \
// RUN:   | FileCheck %s --check-prefix=LINES
// LINES: !DICompileUnit({{.*}}emissionKind: LineTablesOnly
// LINES: !DISubroutineType(types: ![[TYPES:[0-9]+]])
// LINES: ![[TYPES]] = !{!{{[0-9]+}}}
// RUN: %if x86-registered-target %{ %clang --target=x86_64-linux-gnu -gline-tables-only -gbtf -S %s -o - \
// RUN:   | FileCheck %s --check-prefix=LINES-ASM --implicit-check-not=DW_TAG_variable --implicit-check-not=DW_TAG_base_type %}
// LINES-ASM: .section .BTF,
// LINES-ASM-DAG: BTF_KIND_FUNC(
// LINES-ASM-DAG: BTF_KIND_VAR(
//
// Non-ELF targets ignore -gbtf.
// RUN: %clang --target=x86_64-pc-windows-msvc -g -gbtf -### %s 2>&1 \
// RUN:   | FileCheck -check-prefix=WINDOWS %s
// RUN: %clang --target=x86_64-pc-windows-msvc -gbtf -### %s 2>&1 \
// RUN:   | FileCheck -check-prefix=WINDOWS-NODEBUG %s
// RUN: %clang --target=x86_64-apple-darwin -gbtf -### %s 2>&1 \
// RUN:   | FileCheck -check-prefix=DARWIN %s
//
// Without -gbtf, no -gbtf in cc1 args.
// RUN: %clang --target=x86_64-linux-gnu -g -### %s 2>&1 \
// RUN:   | FileCheck -check-prefix=NO-BTF %s
//
// -gprune-btf / -gno-prune-btf forwarding (last wins; works on ELF and BPF).
// RUN: %clang --target=x86_64-linux-gnu -gbtf -gprune-btf -### %s 2>&1 \
// RUN:   | FileCheck -check-prefix=PRUNE %s
// RUN: %clang --target=x86_64-linux-gnu -gbtf -gprune-btf -gno-prune-btf -### %s 2>&1 \
// RUN:   | FileCheck -check-prefix=NO-PRUNE %s
// RUN: %clang --target=bpf -g -gno-prune-btf -### %s 2>&1 \
// RUN:   | FileCheck -check-prefix=NO-PRUNE %s

// BTF-ONLY: "-gbtf"
// BTF-ONLY: "-debug-info-kind=limited"
// BTF-ONLY-NOT: "-dwarf-version=
// BTF-ONLY-NOT: "-gprune-btf"
// BTF-ONLY-NOT: "-gno-prune-btf"
// BTF-DWARF: "-gbtf"
// BTF-DWARF: "-dwarf-version=
// NO-BTF-NOT: "-gbtf"
// WINDOWS-NOT: "-gbtf"
// WINDOWS: "-gcodeview"
// WINDOWS-NOT: "-gbtf"
// WINDOWS-NODEBUG-NOT: "-gbtf"
// WINDOWS-NODEBUG-NOT: "-debug-info-kind=
// WINDOWS-NODEBUG-NOT: "-debug"
// DARWIN-NOT: dsymutil
// PRUNE: "-gprune-btf"
// PRUNE-NOT: "-gno-prune-btf"
// NO-PRUNE: "-gno-prune-btf"
// NO-PRUNE-NOT: "-gprune-btf"

int value;
int main(void) {
  int result = value;
  return result;
}
