// REQUIRES: x86

/// Test -z ifunc-noplt.

// RUN: llvm-mc -filetype=obj -triple=x86_64-pc-freebsd %S/Inputs/shared2-x86-64.s -o %t1.o
// RUN: ld.lld %t1.o --shared -soname=so -o %t.so
// RUN: llvm-mc -filetype=obj -triple=x86_64-pc-freebsd %s -o %t.o

/// The default -z text is not compatible with -z ifunc-noplt.
// RUN: not ld.lld -z ifunc-noplt %t.o -o /dev/null 2>&1| FileCheck --check-prefix=INCOMPATIBLE %s
// RUN: not ld.lld -z ifunc-noplt -z text %t.o -o /dev/null 2>&1| FileCheck --check-prefix=INCOMPATIBLE %s
// INCOMPATIBLE: -z text and -z ifunc-noplt may not be used together

// RUN: ld.lld -z ifunc-noplt -z notext --hash-style=sysv %t.so %t.o -o %tout
// RUN: llvm-objdump --no-print-imm-hex -d --no-show-raw-insn %tout | FileCheck %s --check-prefix=DISASM
// RUN: llvm-readobj -r --dynamic-table -x .data %tout | FileCheck %s
// RUN: ld.lld -pie -z ifunc-noplt -z notext %t.so %t.o -o %t.pie
// RUN: llvm-readobj -r %t.pie | FileCheck %s --check-prefix=PIE

// Check that we emitted relocations for the ifunc calls
// CHECK: Relocations [
// CHECK-NEXT:   Section (4) .rela.dyn {
/// Sorted by symbol index, then offset. local is not in .dynsym and has index 0.
// CHECK-NEXT:     0x201350 R_X86_64_PLT32 - 0xFFFFFFFFFFFFFFFC
// CHECK-NEXT:     0x20133C R_X86_64_PLT32 foo 0xFFFFFFFFFFFFFFFC
// CHECK-NEXT:     0x201341 R_X86_64_PLT32 bar 0xFFFFFFFFFFFFFFFC
// CHECK-NEXT:   }
// CHECK-NEXT:   Section (5) .rela.plt {
// CHECK-NEXT:     0x2034C0 R_X86_64_JUMP_SLOT bar2 0x0
// CHECK-NEXT:     0x2034C8 R_X86_64_JUMP_SLOT zed2 0x0
// CHECK-NEXT:   }

/// FIXME: This is the address of the resolver. Emit R_X86_64_PC32 instead.
// CHECK:      Hex dump of section '.data':
// CHECK-NEXT: 0x002034a0 98deffff

// PIE:      .rela.dyn {
// PIE-NEXT:   R_X86_64_PLT32 - 0xFFFFFFFFFFFFFFFC
// PIE-NEXT:   R_X86_64_PLT32 foo 0xFFFFFFFFFFFFFFFC
// PIE-NEXT:   R_X86_64_PLT32 bar 0xFFFFFFFFFFFFFFFC
// PIE-NEXT: }

// Check that ifunc call sites still require relocation
// DISASM: Disassembly of section .text:
// DISASM-EMPTY:
// DISASM-NEXT: <foo>:
// DISASM-NEXT:   retq
// DISASM-EMPTY:
// DISASM-NEXT: <bar>:
// DISASM-NEXT:   retq
// DISASM-EMPTY:
// DISASM-NEXT: <local>:
// DISASM-NEXT:   retq
// DISASM-EMPTY:
// DISASM-NEXT: <_start>:
// DISASM-NEXT:   callq	{{.*}} <_start+0x5>
// DISASM-NEXT:   callq	{{.*}} <_start+0xa>
// DISASM-NEXT:   callq	{{.*}} <bar2@plt>
// DISASM-NEXT:   callq	{{.*}} <zed2@plt>
// DISASM-NEXT:   callq	{{.*}} <_start+0x19>
// DISASM-EMPTY:
// DISASM-NEXT: Disassembly of section .plt:
// DISASM-EMPTY:
// DISASM-NEXT: <.plt>:
// DISASM-NEXT:   pushq	8522(%rip)
// DISASM-NEXT:   jmpq	*8524(%rip)
// DISASM-NEXT:   nopl	(%rax)
// DISASM-EMPTY:
// DISASM-NEXT: <bar2@plt>:
// DISASM-NEXT:   jmpq	*8522(%rip)
// DISASM-NEXT:   pushq	$0
// DISASM-NEXT:   jmp	{{.*}} <.plt>
// DISASM-EMPTY:
// DISASM-NEXT: <zed2@plt>:
// DISASM-NEXT:   jmpq	*8514(%rip)
// DISASM-NEXT:   pushq	$1
// DISASM-NEXT:   jmp	{{.*}} <.plt>

.text
.type foo STT_GNU_IFUNC
.globl foo
foo:
 ret

.type bar STT_GNU_IFUNC
.globl bar
bar:
 ret

.type local STT_GNU_IFUNC
local:
 ret

.globl _start
_start:
 call foo
 call bar
 call bar2
 call zed2
 call local

.data
 .long foo - .
