; Check that the pass reports an error for targets without an asan runtime.
; RUN: not opt -passes=asan -mtriple=x86_64-unknown-openbsd -disable-output %s 2>&1 | FileCheck -check-prefix=OPENBSD %s
; RUN: not opt -passes=asan -mtriple=wasm32-unknown-wasi -disable-output %s 2>&1 | FileCheck -check-prefix=WASI %s
; RUN: not opt -passes=asan -mtriple=wasm32-unknown-unknown -disable-output %s 2>&1 | FileCheck -check-prefix=WASM %s
; RUN: not opt -passes=asan -disable-output %s 2>&1 | FileCheck -check-prefix=NOTRIPLE %s

; Supported architectures with a none/unknown OS are allowed since freestanding
; targets provide their own runtime (e.g. for kernel ASan).
; RUN: opt -S -passes=asan -mtriple=x86_64-unknown-unknown %s | FileCheck -check-prefix=ASAN %s
; RUN: opt -S -passes=asan -mtriple=x86_64-unknown-none-elf %s | FileCheck -check-prefix=ASAN %s
; RUN: opt -S -passes='asan<kernel;use-after-scope>' -mtriple=x86_64-unknown-none-elf %s | FileCheck -check-prefix=KASAN --implicit-check-not=__asan_init %s
; RUN: opt -S -passes='asan<kernel;use-after-scope>' -mtriple=aarch64-unknown-none %s | FileCheck -check-prefix=KASAN --implicit-check-not=__asan_init %s
; RUN: opt -S -passes='asan<kernel;use-after-scope>' -mtriple=riscv64 %s | FileCheck -check-prefix=KASAN --implicit-check-not=__asan_init %s

; OPENBSD: error: no address sanitizer runtime for target 'x86_64-unknown-openbsd'
; WASI: error: no address sanitizer runtime for target 'wasm32-unknown-wasi'
; WASM: error: no address sanitizer runtime for target 'wasm32-unknown-unknown'
; NOTRIPLE: error: no address sanitizer runtime for target ''

; ASAN-LABEL: define i32 @load(
; ASAN: call void @__asan_report_load4(
; ASAN: declare void @__asan_init()

; KASAN-LABEL: define i32 @load(
; KASAN: call void @__asan_report_load4(
; KASAN-LABEL: define void @stack(
; KASAN: call void @__asan_alloca_poison(i64 %{{.*}}, i64 %{{.*}})
; KASAN: call void @__asan_allocas_unpoison(i64 %{{.*}}, i64 %{{.*}})

@g = global i32 0

define i32 @load(ptr %p) sanitize_address {
  %v = load i32, ptr %p
  ret i32 %v
}

declare void @use(ptr)

define void @stack(i64 %n) sanitize_address {
  %a = alloca i32
  call void @use(ptr %a)
  %d = alloca i8, i64 %n
  call void @use(ptr %d)
  ret void
}
