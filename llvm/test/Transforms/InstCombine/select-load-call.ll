; RUN: opt < %s -passes=instcombine -S | FileCheck %s

declare void @test2()

; CHECK-LABEL: define{{.*}} @test(
; CHECK: ret i32 1
define i32 @test(i1 %cond, ptr %P) {
  %A = alloca i32
  store i32 1, ptr %P
  store i32 1, ptr %A

  call void @test2() readonly

  %P2 = select i1 %cond, ptr %P, ptr %A
  %V = load i32, ptr %P2
  ret i32 %V
}
