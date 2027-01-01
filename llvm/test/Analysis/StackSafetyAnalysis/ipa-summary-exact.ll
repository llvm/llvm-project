; REQUIRES: aarch64-registered-target

; ThinLTO uses the parameter accesses recorded in function summaries to analyze
; calls across modules. They are recorded for every function, including those
; that may be replaced (noipa functions, and functions that are not
; dso_local when the module has semantic interposition).

; RUN: opt -module-summary -stack-safety-run -stack-safety-run %s -o %t.bc
; RUN: llvm-dis %t.bc -o - | FileCheck %s --check-prefixes=CHECK,DEFAULT
; With semantic interposition, a function that is not dso_local can be replaced.
; RUN: sed 's/^;SI;//' %s | opt -module-summary -stack-safety-run -stack-safety-run -o %t.si.bc
; RUN: llvm-dis %t.si.bc -o - | FileCheck %s --check-prefixes=CHECK,SI

target datalayout = "e-m:e-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128"
target triple = "aarch64-unknown-linux"

;SI;!llvm.module.flags = !{!0}
;SI;!0 = !{i32 1, !"SemanticInterposition", i32 1}

; Not dso_local.
define void @exact(ptr %p) noinline {
  store i8 0, ptr %p, align 1
  ret void
}

define dso_local void @local(ptr %p) noinline {
  store i8 0, ptr %p, align 1
  ret void
}

define internal void @internal(ptr %p) noinline {
  store i8 0, ptr %p, align 1
  ret void
}

define weak void @weak(ptr %p) noinline {
  store i8 0, ptr %p, align 1
  ret void
}

define linkonce void @linkonce(ptr %p) noinline {
  store i8 0, ptr %p, align 1
  ret void
}

define weak_odr void @weak_odr(ptr %p) noinline {
  store i8 0, ptr %p, align 1
  ret void
}

define linkonce_odr void @linkonce_odr(ptr %p) noinline {
  store i8 0, ptr %p, align 1
  ret void
}

define available_externally void @available_externally(ptr %p) noinline {
  store i8 0, ptr %p, align 1
  ret void
}

define void @noipa(ptr %p) noinline noipa {
  store i8 0, ptr %p, align 1
  ret void
}

define void @nobuiltin(ptr %p) noinline nobuiltin {
  store i8 0, ptr %p, align 1
  ret void
}

@keep = global [10 x ptr] [ptr @exact, ptr @local, ptr @internal, ptr @weak, ptr @linkonce, ptr @weak_odr, ptr @linkonce_odr, ptr @available_externally, ptr @noipa, ptr @nobuiltin]

; Recorded, whether or not the definition can be replaced by the linker.
; CHECK-DAG: name: "local", summaries: (function: {{.*}}, params: ((param: 0, offset: [0, 0]))
; DEFAULT-DAG: name: "available_externally", summaries: (function: {{.*}}, params: ((param: 0, offset: [0, 0]))
; CHECK-DAG: name: "internal", summaries: (function: {{.*}}, params: ((param: 0, offset: [0, 0]))
; DEFAULT-DAG: name: "exact", summaries: (function: {{.*}}, params: ((param: 0, offset: [0, 0]))
; DEFAULT-DAG: name: "weak", summaries: (function: {{.*}}, params: ((param: 0, offset: [0, 0]))
; DEFAULT-DAG: name: "linkonce", summaries: (function: {{.*}}, params: ((param: 0, offset: [0, 0]))
; DEFAULT-DAG: name: "weak_odr", summaries: (function: {{.*}}, params: ((param: 0, offset: [0, 0]))
; DEFAULT-DAG: name: "linkonce_odr", summaries: (function: {{.*}}, params: ((param: 0, offset: [0, 0]))

; Recorded for the functions that may be replaced as well.
; CHECK-DAG: name: "noipa", summaries: (function: (module: ^0, flags: ({{[^)]*}}), insts: 2, funcFlags: ({{[^)]*}}), params: ((param: 0, offset: [0, 0]))))) ; guid
; CHECK-DAG: name: "nobuiltin", summaries: (function: (module: ^0, flags: ({{[^)]*}}), insts: 2, funcFlags: ({{[^)]*}}), params: ((param: 0, offset: [0, 0]))))) ; guid
; SI-DAG: name: "available_externally", summaries: (function: (module: ^0, flags: ({{[^)]*}}), insts: 2, funcFlags: ({{[^)]*}}), params: ((param: 0, offset: [0, 0]))))) ; guid
; SI-DAG: name: "exact", summaries: (function: (module: ^0, flags: ({{[^)]*}}), insts: 2, funcFlags: ({{[^)]*}}), params: ((param: 0, offset: [0, 0]))))) ; guid
; SI-DAG: name: "weak", summaries: (function: (module: ^0, flags: ({{[^)]*}}), insts: 2, funcFlags: ({{[^)]*}}), params: ((param: 0, offset: [0, 0]))))) ; guid
; SI-DAG: name: "linkonce", summaries: (function: (module: ^0, flags: ({{[^)]*}}), insts: 2, funcFlags: ({{[^)]*}}), params: ((param: 0, offset: [0, 0]))))) ; guid
; SI-DAG: name: "weak_odr", summaries: (function: (module: ^0, flags: ({{[^)]*}}), insts: 2, funcFlags: ({{[^)]*}}), params: ((param: 0, offset: [0, 0]))))) ; guid
; SI-DAG: name: "linkonce_odr", summaries: (function: (module: ^0, flags: ({{[^)]*}}), insts: 2, funcFlags: ({{[^)]*}}), params: ((param: 0, offset: [0, 0]))))) ; guid
