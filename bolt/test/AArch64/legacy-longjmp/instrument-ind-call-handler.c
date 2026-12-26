// The two routines that llvm-bolt emits for the counters of indirect calls
// return through a branch to a ret. The stub-insertion pass has to leave the
// branch in place when it relaxes a call in another function: the array puts
// the new code out of the reach of stay(), which is not moved.

// REQUIRES: system-linux

// RUN: %clang %cflags -O2 -no-pie %s -o %t.exe -Wl,-q
// RUN: %clang %cflags -DRUNTIME -c %s -o %t.rt.o
// RUN: llvm-bolt %t.exe -o %t.bolt --instrument --skip-funcs=stay \
// RUN:   --runtime-instrumentation-lib=%t.rt.o \
// RUN:   --instrumentation-sleep-time=1 | FileCheck %s --check-prefix=STUB
// RUN: llvm-objdump -d --no-show-raw-insn %t.bolt \
// RUN:   --disassemble-symbols=__bolt_instr_ind_call_handler_func \
// RUN:   --disassemble-symbols=__bolt_instr_ind_tailcall_handler_func \
// RUN:   | FileCheck %s

// STUB: BOLT-INFO: Inserted 1 stubs in the hot area

// CHECK-LABEL: <__bolt_instr_ind_call_handler_func>:
// CHECK:       blr x0
// CHECK-NEXT:  ldr x30, [sp], #0x10
// CHECK-NEXT:  b {{.*}} <__bolt_instr_ind_call_handler>
// CHECK-LABEL: <__bolt_instr_ind_tailcall_handler_func>:
// CHECK:       blr x0
// CHECK-NEXT:  ldr x30, [sp], #0x10
// CHECK-NEXT:  b {{.*}} <__bolt_instr_ind_tail_call_handler>

#ifdef RUNTIME
// A stub of the instrumentation runtime: the one that the test suite is
// configured with is built for the host.
void __bolt_instr_start(void) {}
void __bolt_instr_fini(void) {}
void __bolt_instr_clear_counters(void) {}
void __bolt_instr_data_dump(void) {}
#else
char space[160 * 1024 * 1024];

__attribute__((noinline)) int stay(int n) { return n * 3 + 1; }

__attribute__((noinline)) int moved(int n) { return stay(n) + space[n & 7]; }

void _start(void) { space[0] = moved(1); }
#endif
