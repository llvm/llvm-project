// RUN: echo "===BEGIN===" > %t.err
// RUN: llvm-tblgen -gen-subtarget %p/../../lib/Target/X86/X86.td \
// RUN:   -I %p/../../lib/Target/X86 -I %p/../../include \
// RUN:   -o /dev/null 2>> %t.err
// RUN: FileCheck %s --check-prefix=NO-WARN < %t.err

// Verify that no redundant-InstRW or redundant-WriteRes diagnostics are
// emitted when generating the X86 subtarget tables. If this fails, either a
// scheduling model introduced a redundant InstRW / WriteRes that should be
// removed, or ErrorOnRedundant{InstRW,WriteRes} should be enabled on the
// relevant model so the issue becomes build-breaking.

// NO-WARN-NOT: InstRW on {{.*}} matches the base SchedRW
// NO-WARN-NOT: WriteRes for {{.*}} matches its fallback