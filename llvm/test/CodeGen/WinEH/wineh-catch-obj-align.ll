; RUN: llc %s --mtriple=x86_64-pc-windows-msvc -o - | FileCheck %s

; Catch objects are allocated at fixed offsets on Win64. Make sure that they are
; aligned as their allocas ask, also when the size of an alloca is not a
; multiple of its alignment. The optimizer creates such allocas when it raises
; the alignment to use aligned vector accesses.

; In both functions RSP is 16 byte aligned after the prologue. A catch object is
; 16 byte aligned if its CatchObjOffset, which is relative to RSP, is a multiple
; of 16.

%struct.triple = type { i64, i64, i64 }

@g = external global <2 x i64>, align 16

; Reduced from:
;   struct triple { long long a, b, c; triple(const triple &); };
;   try { may_throw(); } catch (triple t) { throw t; }

; CHECK-LABEL: one_catch:
; CHECK:         subq $96, %rsp
; CHECK:         leaq 96(%rsp), %rbp
; CHECK-LABEL: "?catch$2@?0?one_catch@4HA":
; CHECK:         leaq 96(%rdx), %rbp
; CHECK:         movaps -32(%rbp), [[V:%xmm[0-9]+]]
; CHECK:         movaps [[V]], -64(%rbp)
; CHECK:         callq _CxxThrowException
; CHECK-LABEL: $cppxdata$one_catch:
; CHECK:         .long 56 # UnwindHelp
; CHECK-LABEL: $handlerMap$0$one_catch:
; CHECK:         .long 64 # CatchObjOffset

define void @one_catch() personality ptr @__CxxFrameHandler3 {
entry:
  %obj = alloca %struct.triple, align 16
  %tmp = alloca %struct.triple, align 16
  invoke void @may_throw()
          to label %exit unwind label %dispatch

dispatch:
  %cs = catchswitch within none [label %catch] unwind to caller

catch:
  %pad = catchpad within %cs [ptr null, i32 0, ptr %obj]
  %ab = load <2 x i64>, ptr %obj, align 16
  store <2 x i64> %ab, ptr %tmp, align 16
  %obj.c = getelementptr inbounds i8, ptr %obj, i64 16
  %tmp.c = getelementptr inbounds i8, ptr %tmp, i64 16
  %c = load i64, ptr %obj.c, align 16
  store i64 %c, ptr %tmp.c, align 16
  call void @_CxxThrowException(ptr %tmp, ptr null) [ "funclet"(token %pad) ]
  unreachable

exit:
  ret void
}

; Catch objects with different sizes and alignments. UnwindHelp, which is
; allocated after them, must be 8 byte aligned.

; CHECK-LABEL: multi_catch:
; CHECK:         subq $112, %rsp
; CHECK:         leaq 112(%rsp), %rbp
; CHECK-LABEL: "?catch$2@?0?multi_catch@4HA":
; CHECK:         leaq -4(%rbp), %rcx
; CHECK-LABEL: "?catch$3@?0?multi_catch@4HA":
; CHECK:         movaps -32(%rbp), %xmm
; CHECK-LABEL: "?catch$4@?0?multi_catch@4HA":
; CHECK:         movaps -64(%rbp), %xmm
; CHECK-LABEL: "?catch$5@?0?multi_catch@4HA":
; CHECK:         leaq -65(%rbp), %rcx
; CHECK-LABEL: $cppxdata$multi_catch:
; CHECK:         .long 32 # UnwindHelp
; CHECK-LABEL: $handlerMap$0$multi_catch:
; CHECK:         .long 108 # CatchObjOffset
; CHECK:         .long 80 # CatchObjOffset
; CHECK:         .long 48 # CatchObjOffset
; CHECK:         .long 47 # CatchObjOffset

define void @multi_catch() personality ptr @__CxxFrameHandler3 {
entry:
  %a = alloca i32, align 4
  %b = alloca %struct.triple, align 16
  %c = alloca [5 x i32], align 16
  %d = alloca i8, align 1
  invoke void @may_throw()
          to label %exit unwind label %dispatch

dispatch:
  %cs = catchswitch within none [label %catch.a, label %catch.b, label %catch.c, label %catch.d] unwind to caller

catch.a:
  %pad.a = catchpad within %cs [ptr null, i32 0, ptr %a]
  call void @use(ptr %a) [ "funclet"(token %pad.a) ]
  catchret from %pad.a to label %exit

catch.b:
  %pad.b = catchpad within %cs [ptr null, i32 0, ptr %b]
  %vb = load <2 x i64>, ptr %b, align 16
  store <2 x i64> %vb, ptr @g, align 16
  catchret from %pad.b to label %exit

catch.c:
  %pad.c = catchpad within %cs [ptr null, i32 0, ptr %c]
  %vc = load <2 x i64>, ptr %c, align 16
  store <2 x i64> %vc, ptr @g, align 16
  catchret from %pad.c to label %exit

catch.d:
  %pad.d = catchpad within %cs [ptr null, i32 0, ptr %d]
  call void @use(ptr %d) [ "funclet"(token %pad.d) ]
  catchret from %pad.d to label %exit

exit:
  ret void
}

declare void @may_throw()
declare void @use(ptr)
declare void @_CxxThrowException(ptr, ptr)
declare i32 @__CxxFrameHandler3(...)
