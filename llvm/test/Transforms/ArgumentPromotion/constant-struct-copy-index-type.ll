; RUN: opt -passes=argpromotion -S %s | FileCheck %s

; In this data layout the pointer is 64 bits wide, but GEPs use a 32-bit index.
target datalayout = "e-p:64:64:64:32"

define internal i32 @alloca_32bit_index_with_64bit_pointer(ptr readonly %descriptor) {
; CHECK-LABEL: define internal i32 @alloca_32bit_index_with_64bit_pointer() {
; CHECK:       ret i32
entry:
  %field0 = load i32, ptr %descriptor, align 4
  %field1.ptr = getelementptr i8, ptr %descriptor, i32 4
  %field1 = load i32, ptr %field1.ptr, align 4
  %field2.ptr = getelementptr i8, ptr %descriptor, i32 8
  %field2 = load i32, ptr %field2.ptr, align 4
  %field3.ptr = getelementptr i8, ptr %descriptor, i32 12
  %field3 = load i32, ptr %field3.ptr, align 4
  %sum01 = add i32 %field0, %field1
  %sum23 = add i32 %field2, %field3
  %sum = add i32 %sum01, %sum23
  ret i32 %sum
}

define i32 @alloca_32bit_index_with_64bit_pointer_caller() {
; CHECK-LABEL: define i32 @alloca_32bit_index_with_64bit_pointer_caller() {
; CHECK:       call i32 @alloca_32bit_index_with_64bit_pointer()
entry:
  %descriptor = alloca [4 x i32], align 16
  store <4 x i32> <i32 10, i32 20, i32 30, i32 40>, ptr %descriptor, align 16
  %result = call i32 @alloca_32bit_index_with_64bit_pointer(ptr %descriptor)
  ret i32 %result
}
