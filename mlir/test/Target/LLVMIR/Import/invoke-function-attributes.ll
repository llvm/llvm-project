; RUN: mlir-translate -import-llvm %s | FileCheck %s

declare void @callee()
declare i32 @__gxx_personality_v0(...)

; CHECK-LABEL: llvm.func @invoke_attrs
define void @invoke_attrs() personality ptr @__gxx_personality_v0 {
  ; CHECK: llvm.invoke @callee() to ^{{.*}} unwind ^{{.*}} {memory_effects = #llvm.memory_effects<other = none, argMem = read, inaccessibleMem = none, errnoMem = none, targetMem0 = none, targetMem1 = none>, no_unwind, noreturn, will_return} : () -> ()
  invoke void @callee() #0 to label %cont unwind label %lpad

cont:
  unreachable

lpad:
  %lp = landingpad { ptr, i32 } cleanup
  resume { ptr, i32 } %lp
}

; CHECK-LABEL: llvm.func @invoke_no_inline
define void @invoke_no_inline() personality ptr @__gxx_personality_v0 {
  ; CHECK: llvm.invoke @callee() to ^{{.*}} unwind ^{{.*}} {no_inline} : () -> ()
  invoke void @callee() #1 to label %cont unwind label %lpad

cont:
  ret void

lpad:
  %lp = landingpad { ptr, i32 } cleanup
  resume { ptr, i32 } %lp
}

; CHECK-LABEL: llvm.func @invoke_always_inline
define void @invoke_always_inline() personality ptr @__gxx_personality_v0 {
  ; CHECK: llvm.invoke @callee() to ^{{.*}} unwind ^{{.*}} {always_inline} : () -> ()
  invoke void @callee() #2 to label %cont unwind label %lpad

cont:
  ret void

lpad:
  %lp = landingpad { ptr, i32 } cleanup
  resume { ptr, i32 } %lp
}

; CHECK-LABEL: llvm.func @invoke_inline_hint
define void @invoke_inline_hint() personality ptr @__gxx_personality_v0 {
  ; CHECK: llvm.invoke @callee() to ^{{.*}} unwind ^{{.*}} {inline_hint} : () -> ()
  invoke void @callee() #3 to label %cont unwind label %lpad

cont:
  ret void

lpad:
  %lp = landingpad { ptr, i32 } cleanup
  resume { ptr, i32 } %lp
}

attributes #0 = { noreturn nounwind willreturn memory(argmem: read) }
attributes #1 = { noinline }
attributes #2 = { alwaysinline }
attributes #3 = { inlinehint }
