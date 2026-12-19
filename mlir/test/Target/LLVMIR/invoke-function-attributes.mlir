// RUN: mlir-translate -mlir-to-llvmir -split-input-file %s | FileCheck %s

llvm.func @callee()
llvm.func @__gxx_personality_v0(...) -> i32

// CHECK-LABEL: @invoke_attrs
llvm.func @invoke_attrs() attributes {personality = @__gxx_personality_v0} {
  // CHECK: invoke void @callee() #[[ATTRS:[0-9]+]]
  llvm.invoke @callee() to ^bb2 unwind ^bb1 {memory_effects = #llvm.memory_effects<other = none, argMem = read, inaccessibleMem = none, errnoMem = none, targetMem0 = none, targetMem1 = none>, no_unwind, noreturn, will_return} : () -> ()
^bb1:
  %0 = llvm.landingpad cleanup : !llvm.struct<(ptr, i32)>
  llvm.resume %0 : !llvm.struct<(ptr, i32)>
^bb2:
  llvm.unreachable
}

// CHECK: attributes #[[ATTRS]] = { noreturn nounwind willreturn memory(argmem: read) }

// -----

llvm.func @callee()
llvm.func @__gxx_personality_v0(...) -> i32

// CHECK-LABEL: @invoke_no_inline
llvm.func @invoke_no_inline() attributes {personality = @__gxx_personality_v0} {
  // CHECK: invoke void @callee() #[[NO_INLINE:[0-9]+]]
  llvm.invoke @callee() to ^bb2 unwind ^bb1 {no_inline} : () -> ()
^bb1:
  %0 = llvm.landingpad cleanup : !llvm.struct<(ptr, i32)>
  llvm.resume %0 : !llvm.struct<(ptr, i32)>
^bb2:
  llvm.return
}

// CHECK: attributes #[[NO_INLINE]] = { noinline }

// -----

llvm.func @callee()
llvm.func @__gxx_personality_v0(...) -> i32

// CHECK-LABEL: @invoke_always_inline
llvm.func @invoke_always_inline() attributes {personality = @__gxx_personality_v0} {
  // CHECK: invoke void @callee() #[[ALWAYS_INLINE:[0-9]+]]
  llvm.invoke @callee() to ^bb2 unwind ^bb1 {always_inline} : () -> ()
^bb1:
  %0 = llvm.landingpad cleanup : !llvm.struct<(ptr, i32)>
  llvm.resume %0 : !llvm.struct<(ptr, i32)>
^bb2:
  llvm.return
}

// CHECK: attributes #[[ALWAYS_INLINE]] = { alwaysinline }

// -----

llvm.func @callee()
llvm.func @__gxx_personality_v0(...) -> i32

// CHECK-LABEL: @invoke_inline_hint
llvm.func @invoke_inline_hint() attributes {personality = @__gxx_personality_v0} {
  // CHECK: invoke void @callee() #[[INLINE_HINT:[0-9]+]]
  llvm.invoke @callee() to ^bb2 unwind ^bb1 {inline_hint} : () -> ()
^bb1:
  %0 = llvm.landingpad cleanup : !llvm.struct<(ptr, i32)>
  llvm.resume %0 : !llvm.struct<(ptr, i32)>
^bb2:
  llvm.return
}

// CHECK: attributes #[[INLINE_HINT]] = { inlinehint }
