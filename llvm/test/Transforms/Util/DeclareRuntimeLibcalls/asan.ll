; REQUIRES: aarch64-registered-target, arm-registered-target
; REQUIRES: powerpc-registered-target, riscv-registered-target
; REQUIRES: x86-registered-target

; Check which triples get the asan runtime functions.

; RUN: opt -S -passes=declare-runtime-libcalls -mtriple=x86_64-unknown-linux-gnu < %s | FileCheck -check-prefixes=ASAN,ASAN64,ELF64,V8 --implicit-check-not=__asan_version_mismatch_check_v9 --implicit-check-not=__asan_report_exp_ %s
; RUN: opt -S -passes=declare-runtime-libcalls -mtriple=riscv64-unknown-linux-gnu < %s | FileCheck -check-prefixes=ASAN,ASAN64,ELF64,V8 --implicit-check-not=__asan_version_mismatch_check_v9 %s
; RUN: opt -S -passes=declare-runtime-libcalls -mtriple=aarch64-unknown-linux-android < %s | FileCheck -check-prefixes=ASAN,ASAN64,ELF64,V8 --implicit-check-not=__asan_version_mismatch_check_v9 %s
; RUN: opt -S -passes=declare-runtime-libcalls -mtriple=armv7-unknown-linux-androideabi < %s | FileCheck -check-prefixes=ASAN,ASAN32,ELF32,V9 --implicit-check-not=__asan_version_mismatch_check_v8 %s
; RUN: opt -S -passes=declare-runtime-libcalls -mtriple=arm64-apple-macosx < %s | FileCheck -check-prefixes=ASAN,ASAN64,V8 --implicit-check-not=elf_globals --implicit-check-not=__asan_version_mismatch_check_v9 %s
; RUN: opt -S -passes=declare-runtime-libcalls -mtriple=x86_64-pc-windows-msvc < %s | FileCheck -check-prefixes=ASAN,ASAN64,V8 --implicit-check-not=elf_globals --implicit-check-not=__asan_version_mismatch_check_v9 %s

; RUN: opt -S -passes=declare-runtime-libcalls -mtriple=wasm32-unknown-emscripten < %s | FileCheck -check-prefixes=ASAN,ASAN32,V8 --implicit-check-not=elf_globals --implicit-check-not=__asan_version_mismatch_check_v9 %s
; RUN: opt -S -passes=declare-runtime-libcalls -mtriple=x86_64-sie-ps5 < %s | FileCheck -check-prefixes=ASAN,ASAN64,ELF64,V8 --implicit-check-not=__asan_version_mismatch_check_v9 %s
; RUN: opt -S -passes=declare-runtime-libcalls -mtriple=aarch64-pc-windows-msvc < %s | FileCheck -check-prefixes=ASAN,ASAN64,V8 --implicit-check-not=elf_globals --implicit-check-not=__asan_version_mismatch_check_v9 %s
; RUN: opt -S -passes=declare-runtime-libcalls -mtriple=amdgpu-amd-amdhsa < %s | FileCheck -check-prefixes=ASAN,ASAN64,ELF64,V8 --implicit-check-not=__asan_alloca --implicit-check-not=stack_memory --implicit-check-not=__asan_version_mismatch_check_v9 %s
; RUN: opt -S -passes=declare-runtime-libcalls -mtriple=riscv64-unknown-elf < %s | FileCheck -check-prefixes=ASAN,ASAN64,ELF64,V8 --implicit-check-not=__asan_version_mismatch_check_v9 %s
; RUN: opt -S -passes=declare-runtime-libcalls -mtriple=x86_64-unknown-unknown < %s | FileCheck -check-prefixes=ASAN,ASAN64,ELF64,V8 --implicit-check-not=__asan_version_mismatch_check_v9 %s
; RUN: opt -S -passes=declare-runtime-libcalls -mtriple=x86_64-unknown-none-elf < %s | FileCheck -check-prefixes=ASAN,ASAN64,ELF64,V8 --implicit-check-not=__asan_version_mismatch_check_v9 %s
; RUN: opt -S -passes=declare-runtime-libcalls -mtriple=aarch64-unknown-none < %s | FileCheck -check-prefixes=ASAN,ASAN64,ELF64,V8 --implicit-check-not=__asan_version_mismatch_check_v9 %s

; RUN: opt -S -passes=declare-runtime-libcalls -mtriple=aarch64-pc-windows-gnu < %s | FileCheck -check-prefix=NOASAN --implicit-check-not=__asan_ --implicit-check-not=__sanitizer_ptr %s
; RUN: opt -S -passes=declare-runtime-libcalls -mtriple=x86_64-pc-cygwin < %s | FileCheck -check-prefix=NOASAN --implicit-check-not=__asan_ --implicit-check-not=__sanitizer_ptr %s
; RUN: opt -S -passes=declare-runtime-libcalls -mtriple=x86_64-unknown-openbsd < %s | FileCheck -check-prefix=NOASAN --implicit-check-not=__asan_ --implicit-check-not=__sanitizer_ptr %s
; RUN: opt -S -passes=declare-runtime-libcalls -mtriple=powerpc-unknown-linux-gnu < %s | FileCheck -check-prefix=NOASAN --implicit-check-not=__asan_ --implicit-check-not=__sanitizer_ptr %s
; RUN: opt -S -passes=declare-runtime-libcalls -mtriple=riscv32-unknown-linux-gnu < %s | FileCheck -check-prefix=NOASAN --implicit-check-not=__asan_ --implicit-check-not=__sanitizer_ptr %s
; RUN: opt -S -passes=declare-runtime-libcalls -mtriple=riscv32-unknown-elf < %s | FileCheck -check-prefix=NOASAN --implicit-check-not=__asan_ --implicit-check-not=__sanitizer_ptr %s
; RUN: opt -S -passes=declare-runtime-libcalls -mtriple=wasm32-unknown-wasi < %s | FileCheck -check-prefix=NOASAN --implicit-check-not=__asan_ --implicit-check-not=__sanitizer_ptr %s
; RUN: opt -S -passes=declare-runtime-libcalls -mtriple=wasm32-unknown-unknown < %s | FileCheck -check-prefix=NOASAN --implicit-check-not=__asan_ --implicit-check-not=__sanitizer_ptr %s

; ASAN: @__asan_init()
; ELF32: @__asan_register_elf_globals(i32, i32, i32)
; ELF64: @__asan_register_elf_globals(i64, i64, i64)
; ASAN: @__asan_report_load_n(
; ELF32: @__asan_unregister_elf_globals(i32, i32, i32)
; ELF64: @__asan_unregister_elf_globals(i64, i64, i64)
; V8: @__asan_version_mismatch_check_v8()
; V9: @__asan_version_mismatch_check_v9()
; ASAN32: @__sanitizer_ptr_cmp(i32, i32)
; ASAN64: @__sanitizer_ptr_cmp(i64, i64)

; NOASAN: target triple
