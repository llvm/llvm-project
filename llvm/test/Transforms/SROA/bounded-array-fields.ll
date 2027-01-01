; RUN: opt -passes=sroa -verify-each -S < %s | FileCheck %s

target datalayout = "e-p:64:64-p5:64:64:64:32"

%fields = type { i32, [3 x i32], i32 }

; The variable access stays within the array, so the other fields can be
; promoted. The 64-bit index is interpreted at the address space's index width.
define i32 @bounded_field(i64 %n, i32 %value) {
; CHECK-LABEL: define i32 @bounded_field(
; CHECK-NEXT:    [[ARRAY:%.*]] = alloca [3 x i32], align 4, addrspace(5)
; CHECK-NOT:     alloca %fields
; CHECK:         [[ELEMENT:%.*]] = getelementptr [4 x i8], ptr addrspace(5) [[ARRAY]], i32
; CHECK-NEXT:    store i32 %value, ptr addrspace(5) [[ELEMENT]], align 4
; CHECK:         ret i32 7
  %object = alloca %fields, align 4, addrspace(5)
  call void @llvm.lifetime.start.p5(ptr addrspace(5) %object)
  store i32 7, ptr addrspace(5) %object, align 4
  %index = urem i64 %n, 3
  %field = getelementptr inbounds %fields, ptr addrspace(5) %object, i32 0, i32 1
  %element = getelementptr inbounds [3 x i32], ptr addrspace(5) %field, i32 0, i64 %index
  store i32 %value, ptr addrspace(5) %element, align 4
  %result = load i32, ptr addrspace(5) %object, align 4
  call void @llvm.lifetime.end.p5(ptr addrspace(5) %object)
  ret i32 %result
}

define i32 @dynamic_access_can_cross_field(i32 %n, i32 %value) {
; CHECK-LABEL: define i32 @dynamic_access_can_cross_field(
; CHECK:         [[OBJECT:%.*]] = alloca %fields
; CHECK:         getelementptr inbounds %fields, ptr [[OBJECT]], i32 0, i32 1
; CHECK:         getelementptr inbounds [3 x i32]
  %object = alloca %fields, align 4
  %tail = getelementptr inbounds %fields, ptr %object, i32 0, i32 2
  store i32 7, ptr %tail, align 4
  %index = and i32 %n, 3
  %field = getelementptr inbounds %fields, ptr %object, i32 0, i32 1
  %element = getelementptr inbounds [3 x i32], ptr %field, i32 0, i32 %index
  store i32 %value, ptr %element, align 4
  %result = load i32, ptr %tail, align 4
  ret i32 %result
}

define i64 @static_access_crosses_field(i32 %n, i32 %value, i64 %wide) {
; CHECK-LABEL: define i64 @static_access_crosses_field(
; CHECK:         [[OBJECT:%.*]] = alloca %fields
; CHECK:         store i64 %wide, ptr [[OBJECT]], align 4
; CHECK:         getelementptr inbounds [3 x i32]
; CHECK:         load i64, ptr [[OBJECT]], align 4
  %object = alloca %fields, align 4
  store i64 %wide, ptr %object, align 4
  %index = urem i32 %n, 3
  %field = getelementptr inbounds %fields, ptr %object, i32 0, i32 1
  %element = getelementptr inbounds [3 x i32], ptr %field, i32 0, i32 %index
  store i32 %value, ptr %element, align 4
  %result = load i64, ptr %object, align 4
  ret i64 %result
}

; A negative bound in the intermediate GEP must not discard defined
; store/load pairs at indices 1 through 7.
define i32 @negative_gep(i64 %i, i32 %v) {
; CHECK-LABEL: define i32 @negative_gep(
; CHECK:         store i32 %v, ptr [[P:%.*]], align 4
; CHECK-NEXT:    [[R:%.*]] = load i32, ptr [[P]], align 4
; CHECK-NEXT:    ret i32 [[R]]
  %a = alloca [8 x i32], align 4
  %c = icmp ult i64 %i, 8
  call void @llvm.assume(i1 %c)
  %p1 = getelementptr inbounds [8 x i32], ptr %a, i64 0, i64 %i
  %p2 = getelementptr inbounds i8, ptr %p1, i64 -4
  store i32 %v, ptr %p2, align 4
  %r = load i32, ptr %p2, align 4
  ret i32 %r
}
