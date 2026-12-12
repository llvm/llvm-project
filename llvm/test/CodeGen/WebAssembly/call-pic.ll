; RUN: llc < %s -asm-verbose=false -disable-wasm-fallthrough-return-opt -wasm-keep-registers -relocation-model=pic -mattr=+tail-call -fast-isel=1 | FileCheck %s
; RUN: llc < %s -asm-verbose=false -disable-wasm-fallthrough-return-opt -wasm-keep-registers -relocation-model=pic -mattr=+tail-call -fast-isel=0 | FileCheck %s
target triple = "wasm32-unknown-emscripten"

declare i32 @foo()
declare i32 @bar()
declare hidden i32 @hidden_function()

@indirect_func = hidden global ptr @foo
@alias_func = hidden alias i32 (), ptr @local_function

define i32 @local_function() {
  ret i32 1
}

define dso_local i32 @dso_local_function() {
  ret i32 1
}

define void @call_indirect_func() {
; CHECK-LABEL: call_indirect_func:
; CHECK:      global.get $push[[L0:[0-9]+]]=, __memory_base{{$}}
; CHECK-NEXT: i32.const $push[[L1:[0-9]+]]=, indirect_func@MBREL{{$}}
; CHECK-NEXT: i32.add $push[[L2:[0-9]+]]=, $pop[[L0]], $pop[[L1]]{{$}}
; CHECK-NEXT: i32.load $push[[L3:[0-9]+]]=, 0($pop[[L2]]){{$}}
; CHECK-NEXT: call_indirect __indirect_function_table, () -> (i32), $push[[L4:[0-9]+]]=, $pop[[L3]]{{$}}
  %1 = load ptr, ptr @indirect_func, align 4
  %call = call i32 %1()
  ret void
}

; In PIC mode, calls to functions that are not DSO-local are always via the GOT.
define void @call_non_local() {
; CHECK-LABEL: call_non_local:
; CHECK: .functype call_non_local () -> ()
; CHECK-NEXT: global.get $push[[L0:[0-9]+]]=, foo@GOT{{$}}
; CHECK-NEXT: call_indirect __indirect_function_table, () -> (i32), $push[[L1:[0-9]+]]=, $pop[[L0]]{{$}}
; CHECK-NEXT: drop $pop[[L1]]{{$}}
; CHECK-NEXT: return{{$}}
  %call = call i32 @foo()
  ret void
}

; A default-visibility function defined in this module is still interposable,
; so it too is called through the GOT.
define void @call_default_visibility_defined() {
; CHECK-LABEL: call_default_visibility_defined:
; CHECK: .functype call_default_visibility_defined () -> ()
; CHECK-NEXT: global.get $push[[L0:[0-9]+]]=, local_function@GOT{{$}}
; CHECK-NEXT: call_indirect __indirect_function_table, () -> (i32), $push[[L1:[0-9]+]]=, $pop[[L0]]{{$}}
; CHECK-NEXT: drop $pop[[L1]]{{$}}
; CHECK-NEXT: return{{$}}
  %call = call i32 @local_function()
  ret void
}

define void @call_hidden() {
; CHECK-LABEL: call_hidden:
; CHECK: .functype call_hidden () -> ()
; CHECK-NEXT: call $push0=, hidden_function{{$}}
; CHECK-NEXT: drop $pop0{{$}}
; CHECK-NEXT: return{{$}}
  %call = call i32 @hidden_function()
  ret void
}

define void @call_dso_local() {
; CHECK-LABEL: call_dso_local:
; CHECK: .functype call_dso_local () -> ()
; CHECK-NEXT: call $push0=, dso_local_function{{$}}
; CHECK-NEXT: drop $pop0{{$}}
; CHECK-NEXT: return{{$}}
  %call = call i32 @dso_local_function()
  ret void
}

define i32 @tail_call_non_local() {
; CHECK-LABEL: tail_call_non_local:
; CHECK: .functype tail_call_non_local () -> (i32)
; CHECK-NEXT: global.get $push[[L0:[0-9]+]]=, foo@GOT{{$}}
; CHECK-NEXT: return_call_indirect __indirect_function_table, () -> (i32), $pop[[L0]]{{$}}
  %call = tail call i32 @foo()
  ret i32 %call
}

define void @call_alias_func() {
; CHECK-LABEL: call_alias_func:
; CHECK: .functype call_alias_func () -> ()
; CHECK-NEXT: call $push0=, alias_func
; CHECK-NEXT: drop $pop0{{$}}
; CHECK-NEXT: return{{$}}
  %call = call i32 @alias_func()
  ret void
}

define ptr @get_function_address() {
; CHECK-LABEL: get_function_address:
; CHECK:       global.get $push[[L0:[0-9]+]]=, bar@GOT{{$}}
; CHECK-NEXT:  return $pop[[L0]]{{$}}
; CHECK-NEXT:  end_function{{$}}

  ret ptr @bar
}

define ptr @get_function_address_hidden() {
; CHECK-LABEL: get_function_address_hidden:
; CHECK:       global.get $push[[L0:[0-9]+]]=, __table_base{{$}}
; CHECK-NEXT:  i32.const $push[[L1:[0-9]+]]=, hidden_function@TBREL{{$}}
; CHECK-NEXT:  i32.add $push[[L2:[0-9]+]]=, $pop[[L0]], $pop[[L1]]{{$}}
; CHECK-NEXT:  return $pop[[L2]]{{$}}
; CHECK-NEXT:  end_function{{$}}

  ret ptr @hidden_function
}
