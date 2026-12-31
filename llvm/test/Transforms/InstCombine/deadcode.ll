; RUN: opt < %s -passes=instcombine -S | FileCheck --check-prefix=INSTCOMBINE %s
; RUN: opt < %s -passes=dce -S | FileCheck --check-prefix=DCE %s

; DCE-NOT: call{{.*}}llvm

; INSTCOMBINE-LABEL: define{{.*}} @test(
; INSTCOMBINE: ret i32 %A
; DCE-LABEL: define{{.*}} @test(
; DCE-NOT: call{{.*}}llvm
define i32 @test(i32 %A) {
	%X = or i1 false, false		
	br i1 %X, label %T, label %C

T:		; preds = %0
	%B = add i32 %A, 1	
	br label %C

C:		; preds = %T, %0
	%C.upgrd.1 = phi i32 [ %B, %T ], [ %A, %0 ]
	ret i32 %C.upgrd.1
}

; DCE-LABEL: define{{.*}} @test2(
; DCE-NOT: call{{.*}}llvm
define ptr @test2(i32 %width) {
	%tmp = call ptr @llvm.stacksave( )
        %tmp14 = alloca i32, i32 %width
	ret ptr %tmp14
} 

declare ptr @llvm.stacksave()

declare void @llvm.lifetime.start.p0(ptr)
declare void @llvm.lifetime.end.p0(ptr)

; DCE-LABEL: define{{.*}} @test3(
; DCE-NOT: call{{.*}}llvm
define void @test3() {
  %a = alloca i32
  call void @llvm.lifetime.start.p0(ptr %a)
  call void @llvm.lifetime.end.p0(ptr %a)
  ret void
}

