; RUN: llc < %s -mtriple=wasm32 -mattr=+simd128 -verify-machineinstrs -asm-verbose=false \
; RUN:   | FileCheck %s --check-prefixes=CHECK,SIMD --implicit-check-not=v128 --implicit-check-not=i8x16
; RUN: llc < %s -mtriple=wasm64 -mattr=+simd128 -verify-machineinstrs -asm-verbose=false \
; RUN:   | FileCheck %s --check-prefixes=CHECK,SIMD --implicit-check-not=v128 --implicit-check-not=i8x16
; RUN: llc < %s -mtriple=wasm32 -mattr=-simd128 -verify-machineinstrs -asm-verbose=false \
; RUN:   | FileCheck %s --check-prefixes=CHECK,SCALAR --implicit-check-not=v128 --implicit-check-not=i8x16

declare i64 @llvm.bswap.i64(i64)
declare void @use_i64(i64)
declare void @use_f64(double)

@wasm_global = external addrspace(1) global i64

; Keep the scalar expansion so engines can match it to a native byte swap.
define i64 @reverse_load_i64(ptr %p) {
; CHECK-LABEL: reverse_load_i64:
; CHECK:       i64.load 0:p2align=0
; CHECK:       i64.shl
  %val = load i64, ptr %p, align 1
  %swap = call i64 @llvm.bswap.i64(i64 %val)
  ret i64 %swap
}

; Read exactly eight bytes and extract the reversed low lane directly as f64.
; Reverse both lanes so the shuffle matches a vector byte reversal.
define double @reverse_load_f64(ptr %p) {
; CHECK-LABEL: reverse_load_f64:
; SIMD:        local.get 0
; SIMD-NEXT:   v128.load64_zero 0:p2align=0
; SIMD-NEXT:   v128.const
; SIMD-NEXT:   i8x16.shuffle 7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8
; SIMD-NEXT:   f64x2.extract_lane 0
; SCALAR:      i64.load 0:p2align=0
; SCALAR:      i64.shl
; SCALAR:      f64.reinterpret_i64
; CHECK-NEXT:  end_function
  %val = load i64, ptr %p, align 1
  %swap = call i64 @llvm.bswap.i64(i64 %val)
  %result = bitcast i64 %swap to double
  ret double %result
}

; Neither the byte swap nor the load may have another use.
define double @reverse_load_with_integer_use(ptr %p) {
; CHECK-LABEL: reverse_load_with_integer_use:
; CHECK:       i64.load 0:p2align=0
; CHECK:       call use_i64
; CHECK:       f64.reinterpret_i64
  %val = load i64, ptr %p, align 1
  %swap = call i64 @llvm.bswap.i64(i64 %val)
  call void @use_i64(i64 %swap)
  %result = bitcast i64 %swap to double
  ret double %result
}

define double @reverse_load_with_raw_use(ptr %p) {
; CHECK-LABEL: reverse_load_with_raw_use:
; CHECK:       i64.load 0:p2align=0
; CHECK:       call use_i64
; CHECK:       f64.reinterpret_i64
  %val = load i64, ptr %p, align 1
  call void @use_i64(i64 %val)
  %swap = call i64 @llvm.bswap.i64(i64 %val)
  %result = bitcast i64 %swap to double
  ret double %result
}

; A register input cannot fold into v128.load64_zero.
define double @reverse_register_f64(i64 %val) {
; CHECK-LABEL: reverse_register_f64:
; CHECK:       i64.shl
; CHECK:       f64.reinterpret_i64
  %swap = call i64 @llvm.bswap.i64(i64 %val)
  %result = bitcast i64 %swap to double
  ret double %result
}

; Wasm globals and locals are outside linear memory.
define double @reverse_global_f64() {
; CHECK-LABEL: reverse_global_f64:
; CHECK:       global.get wasm_global
; CHECK:       f64.reinterpret_i64
  %val = load i64, ptr addrspace(1) @wasm_global
  %swap = call i64 @llvm.bswap.i64(i64 %val)
  %result = bitcast i64 %swap to double
  ret double %result
}

; Keep a call between the store and load to prevent store-to-load forwarding.
define double @reverse_local_f64(i64 %x) {
; CHECK-LABEL: reverse_local_f64:
; CHECK:       local.set [[LOCAL:[0-9]+]]
; CHECK:       call use_i64
; CHECK:       local.get [[LOCAL]]
; CHECK:       f64.reinterpret_i64
  %p = alloca i64, addrspace(1)
  store i64 %x, ptr addrspace(1) %p
  call void @use_i64(i64 %x)
  %val = load i64, ptr addrspace(1) %p
  %swap = call i64 @llvm.bswap.i64(i64 %val)
  %result = bitcast i64 %swap to double
  ret double %result
}

; An ordinary stack slot is in linear memory.
define void @reverse_stack_f64(i64 %x) {
; CHECK-LABEL: reverse_stack_f64:
; SIMD:        v128.load64_zero
; SIMD-NEXT:   v128.const
; SIMD-NEXT:   i8x16.shuffle
; SIMD-NEXT:   f64x2.extract_lane 0
; SCALAR:      i64.load
; SCALAR:      f64.reinterpret_i64
  %p = alloca i64
  store i64 %x, ptr %p
  call void @use_i64(i64 %x)
  %val = load i64, ptr %p
  %swap = call i64 @llvm.bswap.i64(i64 %val)
  %result = bitcast i64 %swap to double
  call void @use_f64(double %result)
  ret void
}

; Only simple loads are eligible.
define double @reverse_volatile_load_f64(ptr %p) {
; CHECK-LABEL: reverse_volatile_load_f64:
; CHECK:       i64.load 0:p2align=0
; CHECK:       f64.reinterpret_i64
  %val = load volatile i64, ptr %p, align 1
  %swap = call i64 @llvm.bswap.i64(i64 %val)
  %result = bitcast i64 %swap to double
  ret double %result
}

define double @reverse_atomic_load_f64(ptr %p) "target-features"="+atomics" {
; CHECK-LABEL: reverse_atomic_load_f64:
; CHECK:       i64.atomic.load 0
; CHECK:       f64.reinterpret_i64
  %val = load atomic i64, ptr %p monotonic, align 8
  %swap = call i64 @llvm.bswap.i64(i64 %val)
  %result = bitcast i64 %swap to double
  ret double %result
}
