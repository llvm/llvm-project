; Check that '.' is replaced in identifiers, where ptxas does not tolerate it.

; RUN: opt %s -passes=pgo-instr-gen,instrprof \
; RUN:     -static-func-full-module-prefix=false -S -o %t.ll
; RUN: FileCheck %s < %t.ll -check-prefix=LLVM
; RUN: llc -o - %t.ll | FileCheck %s -check-prefix=PTX

target datalayout = "e-p6:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

; A function's __profc_ and __profd_ variable names contain the module's source
; file name (e.g., func-name-dot.ll) to disambiguate identical local names
; across files.  Because they are externally linked, the NVPTX backend refuses
; to fix up their names, so the middle end does so.
;
; LLVM: @__profc_func_name_dot_ll_func_int =
; LLVM: @__profd_func_name_dot_ll_func_int =
; PTX: .global {{.*}} __profc_func_name_dot_ll_func_int{{.*}};
; PTX: .global {{.*}} __profd_func_name_dot_ll_func_int{{.*}} =
define internal i32 @func_int() {
entry:
  ret i32 0
}

; For recording an externally visible function's address in its __profd_
; variable, a private alias is defined with the original function's name plus
; ".local".  Like other symbols with local linkage, the NVPTX backend fixes its
; name.
;
; LLVM: @__profc_func_ext =
; LLVM: @__profd_func_ext = {{.*}} @func_ext.local
; LLVM: @func_ext.local = private alias void (), ptr @func_ext
; PTX: .global {{.*}} __profc_func_ext{{.*}};
; PTX: .global {{.*}} __profd_func_ext{{.*}} = {{.*}}func_ext_$_local
; PTX: .alias func_ext_$_local, func_ext;
define void @func_ext() {
entry:
  ret void
}
