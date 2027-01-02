; RUN: split-file %s %t
; RUN: llc -O0 -mtriple=spirv64-unknown-unknown -stop-after=spirv-postlegalizer %t/call.ll -o %t/call.mir
; RUN: llc -O0 -mtriple=spirv64-unknown-unknown %t/call.ll -o %t/call.ref.s
; RUN: llc -O0 -mtriple=spirv64-unknown-unknown -start-after=spirv-postlegalizer %t/call.mir -o %t/call.s
; RUN: diff %t/call.ref.s %t/call.s
; RUN: llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_INTEL_function_pointers -stop-after=spirv-postlegalizer %t/fptr.ll -o %t/fptr.mir
; RUN: llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_INTEL_function_pointers %t/fptr.ll -o %t/fptr.ref.s
; RUN: llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_INTEL_function_pointers -start-after=spirv-postlegalizer %t/fptr.mir -o %t/fptr.s
; RUN: diff %t/fptr.ref.s %t/fptr.s

;--- call.ll
@a = addrspace(1) constant i64 42
@struct = addrspace(1) global { ptr addrspace(1), ptr addrspace(1) } { ptr addrspace(1) @a, ptr addrspace(1) @a }

declare spir_func void @ext(ptr addrspace(1))
declare spir_func i64 @_Z12get_local_idj(i32)

define spir_func i64 @callee(ptr addrspace(1) %p) {
  %v = load i64, ptr addrspace(1) %p
  ret i64 %v
}

define spir_kernel void @k(ptr addrspace(1) %out) {
  %v = call spir_func i64 @callee(ptr addrspace(1) @a)
  store i64 %v, ptr addrspace(1) %out
  call spir_func void @ext(ptr addrspace(1) @struct)
  %id = call spir_func i64 @_Z12get_local_idj(i32 0)
  store i64 %id, ptr addrspace(1) %out
  ret void
}

;--- fptr.ll
; Function pointer types use the pointee types of declaration returns and
; arguments. A called declaration is reused as the function pointer operand.
; A declaration that is only stored is not.

declare spir_func ptr addrspace(4) @ret()
declare spir_func void @_Z3argPi(ptr addrspace(1))
declare spir_func void @_Z6storedPi(ptr addrspace(1))

define spir_kernel void @k(ptr addrspace(1) %out) {
  %r = load ptr, ptr @ret
  store ptr %r, ptr addrspace(1) %out
  call spir_func void @_Z3argPi(ptr addrspace(1) %out)
  store ptr @_Z3argPi, ptr addrspace(1) %out
  store ptr @_Z6storedPi, ptr addrspace(1) %out
  ret void
}
