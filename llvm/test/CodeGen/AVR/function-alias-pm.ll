; RUN: llc < %s -mtriple=avr -mattr=-eijmpcall | FileCheck %s --check-prefixes=CHECK,PM
; RUN: llc < %s -mtriple=avr -mattr=+eijmpcall | FileCheck %s --check-prefixes=CHECK,GS

;; An alias to a function must be materialized with a program-memory
;; relocation, just like the function itself, while an alias to data must
;; keep using a data relocation.
;; See https://github.com/llvm/llvm-project/issues/248554.

@data = global i8 0
@data_alias = alias i8, ptr @data

@fn_alias = alias i8 (), ptr addrspace(1) @target
@fn_alias_alias = alias i8 (), ptr addrspace(1) @fn_alias

@fn_ptr = global ptr addrspace(1) null
@data_ptr = global ptr null

define i8 @target() addrspace(1) {
  ret i8 42
}

; CHECK-LABEL: store_function:
; PM:  ldi r{{[0-9]+}}, pm_lo8(target)
; PM:  ldi r{{[0-9]+}}, pm_hi8(target)
; GS:  ldi r{{[0-9]+}}, lo8_gs(target)
; GS:  ldi r{{[0-9]+}}, hi8_gs(target)
define void @store_function() addrspace(1) {
  store ptr addrspace(1) @target, ptr @fn_ptr
  ret void
}

; CHECK-LABEL: store_function_alias:
; PM:  ldi r{{[0-9]+}}, pm_lo8(fn_alias)
; PM:  ldi r{{[0-9]+}}, pm_hi8(fn_alias)
; GS:  ldi r{{[0-9]+}}, lo8_gs(fn_alias)
; GS:  ldi r{{[0-9]+}}, hi8_gs(fn_alias)
define void @store_function_alias() addrspace(1) {
  store ptr addrspace(1) @fn_alias, ptr @fn_ptr
  ret void
}

; CHECK-LABEL: store_function_alias_alias:
; PM:  ldi r{{[0-9]+}}, pm_lo8(fn_alias_alias)
; PM:  ldi r{{[0-9]+}}, pm_hi8(fn_alias_alias)
; GS:  ldi r{{[0-9]+}}, lo8_gs(fn_alias_alias)
; GS:  ldi r{{[0-9]+}}, hi8_gs(fn_alias_alias)
define void @store_function_alias_alias() addrspace(1) {
  store ptr addrspace(1) @fn_alias_alias, ptr @fn_ptr
  ret void
}

;; Reproducer from the issue: the alias is materialized for an indirect call.
; CHECK-LABEL: call_alias:
; PM:  ldi r30, pm_lo8(fn_alias)
; PM:  ldi r31, pm_hi8(fn_alias)
; PM:  icall
; GS:  ldi r30, lo8_gs(fn_alias)
; GS:  ldi r31, hi8_gs(fn_alias)
; GS:  eicall
define i8 @call_alias() addrspace(1) {
  %p = tail call addrspace(0) ptr addrspace(1) asm "", "=r,0"(ptr addrspace(1) @fn_alias)
  %r = call addrspace(1) i8 %p()
  ret i8 %r
}

; CHECK-LABEL: store_data_alias:
; CHECK:  ldi r{{[0-9]+}}, lo8(data_alias)
; CHECK:  ldi r{{[0-9]+}}, hi8(data_alias)
define void @store_data_alias() addrspace(1) {
  store ptr @data_alias, ptr @data_ptr
  ret void
}
