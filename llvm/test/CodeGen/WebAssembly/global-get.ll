; RUN: llc < %s --mtriple=wasm32-unknown-unknown -asm-verbose=false | FileCheck %s
; RUN: llc < %s --mtriple=wasm32-unknown-unknown -relocation-model=pic -asm-verbose=false | FileCheck %s
; RUN: llc < %s --mtriple=wasm64-unknown-unknown -asm-verbose=false | FileCheck %s
; RUN: llc < %s --mtriple=wasm64-unknown-unknown -relocation-model=pic -asm-verbose=false | FileCheck %s
; RUN: llc < %s --mtriple=wasm32-unknown-unknown -mattr=+sign-ext -asm-verbose=false | FileCheck %s --check-prefix=SIGNED

@i32_global = local_unnamed_addr addrspace(1) global i32 undef
@i64_global = local_unnamed_addr addrspace(1) global i64 undef
@f32_global = local_unnamed_addr addrspace(1) global float undef
@f64_global = local_unnamed_addr addrspace(1) global double undef
@i8_global = local_unnamed_addr addrspace(1) global i8 undef
@i16_global = local_unnamed_addr addrspace(1) global i16 undef

@i32_external_used = external addrspace(1) global i32
@i32_external_unused = external addrspace(1) global i32

define i32 @return_i32_global() {
; CHECK-LABEL: return_i32_global:
; CHECK-NEXT: functype       return_i32_global () -> (i32)
; CHECK-NEXT: global.get i32_global
; CHECK-NEXT: end_function
  %v = load i32, ptr addrspace(1) @i32_global
  ret i32 %v
}

define i64 @return_i64_global() {
; CHECK-LABEL: return_i64_global:
; CHECK-NEXT: functype       return_i64_global () -> (i64)
; CHECK-NEXT: global.get i64_global
; CHECK-NEXT: end_function
  %v = load i64, ptr addrspace(1) @i64_global
  ret i64 %v
}

define float @return_f32_global() {
; CHECK-LABEL: return_f32_global:
; CHECK-NEXT: functype       return_f32_global () -> (f32)
; CHECK-NEXT: global.get f32_global
; CHECK-NEXT: end_function
  %v = load float, ptr addrspace(1) @f32_global
  ret float %v
}

define i32 @return_i8_global() {
; CHECK-LABEL: return_i8_global:
; CHECK-NEXT: functype return_i8_global () -> (i32)
; CHECK-NEXT: global.get i8_global
; CHECK-NEXT: i32.const 255
; CHECK-NEXT: i32.and
; CHECK-NEXT: end_function
  %v = load i8, ptr addrspace(1) @i8_global
  %extended = zext i8 %v to i32
  ret i32 %extended
}

define i32 @return_signed_i8_global() {
; SIGNED-LABEL: return_signed_i8_global:
; SIGNED-NEXT: functype return_signed_i8_global () -> (i32)
; SIGNED-NEXT: global.get i8_global
; SIGNED-NEXT: i32.extend8_s
; SIGNED-NEXT: end_function
  %v = load i8, ptr addrspace(1) @i8_global
  %extended = sext i8 %v to i32
  ret i32 %extended
}

define i64 @return_i16_global() {
; CHECK-LABEL: return_i16_global:
; CHECK-NEXT: functype return_i16_global () -> (i64)
; CHECK-NEXT: global.get i16_global
; CHECK-NEXT: i32.const 65535
; CHECK-NEXT: i32.and
; CHECK-NEXT: i64.extend_i32_u
; CHECK-NEXT: end_function
  %v = load i16, ptr addrspace(1) @i16_global
  %extended = zext i16 %v to i64
  ret i64 %extended
}

define double @return_f64_global() {
; CHECK-LABEL: return_f64_global:
; CHECK-NEXT: functype       return_f64_global () -> (f64)
; CHECK-NEXT: global.get f64_global
; CHECK-NEXT: end_function
  %v = load double, ptr addrspace(1) @f64_global
  ret double %v
}

define i32 @return_extern_i32_global() {
; CHECK-LABEL: return_extern_i32_global:
; CHECK-NEXT: functype       return_extern_i32_global () -> (i32)
; CHECK-NEXT: global.get i32_external_used
; CHECK-NEXT: end_function
  %v = load i32, ptr addrspace(1) @i32_external_used
  ret i32 %v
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

; CHECK: .globaltype i32_external_used, i32
; CHECK-NOT: .global i32_external_used
; CHECK-NOT: i32_external_used:

; CHECK: .globaltype i32_external_unused, i32
; CHECK-NOT: .global i32_external_unused
; CHECK-NOT: i32_external_unused:
