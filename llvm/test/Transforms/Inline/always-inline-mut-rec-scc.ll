; RUN: opt -passes='cgscc(inline,function(simplifycfg))' -pass-remarks=inline \
; RUN:     -disable-output < %s 2>&1 | FileCheck %s

; The alwaysinline functions @f0..@f2 call each other. Their self-calls keep
; them from being inlined into each other while their SCC is visited, and are
; folded away before @entry is visited. Only the call from @entry may be
; inlined unconditionally; calls that re-enter the SCC from the inlined body
; go through the cost model, otherwise the SCC is copied once per simple path.

; CHECK: 'f0' inlined into 'entry' with (cost=always)
; CHECK-NOT: inlined into 'entry' with (cost=always)

define linkonce_odr i1 @no() {
  ret i1 false
}

define void @f0() alwaysinline {
  %c = call i1 @no()
  br i1 %c, label %self, label %others
self:
  call void @f0()
  br label %others
others:
  call void @f1()
  call void @f2()
  ret void
}

define void @f1() alwaysinline {
  %c = call i1 @no()
  br i1 %c, label %self, label %others
self:
  call void @f1()
  br label %others
others:
  call void @f0()
  call void @f2()
  ret void
}

define void @f2() alwaysinline {
  %c = call i1 @no()
  br i1 %c, label %self, label %others
self:
  call void @f2()
  br label %others
others:
  call void @f0()
  call void @f1()
  ret void
}

define void @entry() {
  call void @f0()
  ret void
}
