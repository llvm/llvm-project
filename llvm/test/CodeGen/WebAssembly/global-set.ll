; RUN: llc --mtriple=wasm32-unknown-unknown -asm-verbose=false < %s | FileCheck %s
; RUN: llc --mtriple=wasm32-unknown-unknown -relocation-model=pic -asm-verbose=false < %s | FileCheck %s
; RUN: llc --mtriple=wasm64-unknown-unknown -asm-verbose=false < %s | FileCheck %s
; RUN: llc --mtriple=wasm64-unknown-unknown -relocation-model=pic -asm-verbose=false < %s | FileCheck %s

@i32_global = local_unnamed_addr addrspace(1) global i32 undef
@i64_global = local_unnamed_addr addrspace(1) global i64 undef
@f32_global = local_unnamed_addr addrspace(1) global float undef
@f64_global = local_unnamed_addr addrspace(1) global double undef
@i8_global = local_unnamed_addr addrspace(1) global i8 undef
@i16_global = local_unnamed_addr addrspace(1) global i16 undef

define void @set_i32_global(i32 %v) {
; CHECK-LABEL: set_i32_global:
; CHECK-NEXT: functype       set_i32_global (i32) -> ()
; CHECK-NEXT: local.get 0
; CHECK-NEXT: global.set i32_global
; CHECK-NEXT: end_function
  store i32 %v, ptr addrspace(1) @i32_global
  ret void
}

define void @set_i64_global(i64 %v) {
; CHECK-LABEL: set_i64_global:
; CHECK-NEXT: functype       set_i64_global (i64) -> ()
; CHECK-NEXT: local.get 0
; CHECK-NEXT: global.set i64_global
; CHECK-NEXT: end_function
  store i64 %v, ptr addrspace(1) @i64_global
  ret void
}

define void @set_f32_global(float %v) {
; CHECK-LABEL: set_f32_global:
; CHECK-NEXT: functype       set_f32_global (f32) -> ()
; CHECK-NEXT: local.get 0
; CHECK-NEXT: global.set f32_global
; CHECK-NEXT: end_function
  store float %v, ptr addrspace(1) @f32_global
  ret void
}

define void @set_f64_global(double %v) {
; CHECK-LABEL: set_f64_global:
; CHECK-NEXT: functype       set_f64_global (f64) -> ()
; CHECK-NEXT: local.get 0
; CHECK-NEXT: global.set f64_global
; CHECK-NEXT: end_function
  store double %v, ptr addrspace(1) @f64_global
  ret void
}

declare i32 @get_i32()
define void @set_i8_global(i32 %v) {
; CHECK-LABEL: set_i8_global:
; CHECK-NEXT: functype set_i8_global (i32) -> ()
; CHECK-NEXT: local.get 0
; CHECK-NEXT: i32.const 255
; CHECK-NEXT: i32.and
; CHECK-NEXT: global.set i8_global
; CHECK-NEXT: end_function
  %truncated = trunc i32 %v to i8
  store i8 %truncated, ptr addrspace(1) @i8_global
  ret void
}

define void @set_i16_global(i64 %v) {
; CHECK-LABEL: set_i16_global:
; CHECK-NEXT: functype set_i16_global (i64) -> ()
; CHECK-NEXT: local.get 0
; CHECK-NEXT: i32.wrap_i64
; CHECK-NEXT: i32.const 65535
; CHECK-NEXT: i32.and
; CHECK-NEXT: global.set i16_global
; CHECK-NEXT: end_function
  %truncated = trunc i64 %v to i16
  store i16 %truncated, ptr addrspace(1) @i16_global
  ret void
}

define i32 @stackifyAcrossGlobalSet() {
; https://github.com/llvm/llvm-project/issues/156055
; CHECK-LABEL: stackifyAcrossGlobalSet:
; CHECK-NEXT: .functype
; CHECK-NEXT: .local
; CHECK-NEXT: call get_i32
; CHECK-NEXT: local.tee
; CHECK-NEXT: global.set i32_global
; CHECK-NEXT: local.get
; CHECK-NEXT: end_function
  %1 = call i32 @get_i32()
  store i32 %1, ptr addrspace(1) @i32_global
  ret i32 %1
}

; CHECK: .globaltype i32_global, i32
; CHECK: .globl i32_global
; CHECK-LABEL: i32_global:

; CHECK: .globaltype i64_global, i64
; CHECK: .globl i64_global
; CHECK-LABEL: i64_global:

; CHECK: .globaltype f32_global, f32
; CHECK: .globl f32_global
; CHECK-LABEL: f32_global:

; CHECK: .globaltype f64_global, f64
; CHECK: .globl f64_global
; CHECK-LABEL: f64_global:

; CHECK: .globaltype i8_global, i32
; CHECK: .globaltype i16_global, i32
