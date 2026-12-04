; RUN: opt -S -passes=slp-vectorizer -mtriple=arm64-apple-macosx11.0.0 -mcpu=apple-m1 < %s | FileCheck %s --check-prefixes=SCALAR,UNIFORM
; RUN: opt -S -passes=slp-vectorizer -mtriple=arm64-apple-macosx11.0.0 -mcpu=apple-m4 < %s | FileCheck %s --check-prefixes=SCALAR,UNIFORM

define void @unget(ptr %state) {
; SCALAR-LABEL: @unget(
; SCALAR-NOT: <2 x i32>
; SCALAR: and i32
; SCALAR-NOT: <2 x i32>
; SCALAR: ret void
  %lookahead = getelementptr inbounds i8, ptr %state, i64 4
  %oldLookahead = load i32, ptr %lookahead, align 4
  %newLookahead = add i32 %oldLookahead, 1
  store i32 %newLookahead, ptr %lookahead, align 4
  %oldCursor = load i32, ptr %state, align 4
  %newCursor = add i32 %oldCursor, 3
  %masked = and i32 %newCursor, 3
  store i32 %masked, ptr %state, align 4
  ret void
}

define void @uniform_adds(ptr %state) {
; UNIFORM-LABEL: @uniform_adds(
; UNIFORM: load <2 x i32>
; UNIFORM: add <2 x i32>
; UNIFORM: store <2 x i32>
; UNIFORM: ret void
  %second = getelementptr inbounds i8, ptr %state, i64 4
  %a = load i32, ptr %state, align 4
  %b = load i32, ptr %second, align 4
  %x = add i32 %a, 1
  %y = add i32 %b, 1
  store i32 %x, ptr %state, align 4
  store i32 %y, ptr %second, align 4
  ret void
}
