; RUN: opt -mtriple=x86_64 -aa-pipeline=basic-aa -passes=inferattrs,aa-eval -print-all-alias-modref-info -disable-output 2>&1 %s | FileCheck %s

define void @test_memset_pattern4_const_size(ptr noalias %a, i32 %pattern) {
; CHECK-LABEL: Function: test_memset_pattern4_const_size
; CHECK:      Just Mod:  Ptr: i8* %a	<->  call void @llvm.experimental.memset.pattern.p0.i32.i64(ptr %a, i32 %pattern, i64 17, i1 false)
; CHECK-NEXT: Just Mod:  Ptr: i8* %a.gep.1	<->  call void @llvm.experimental.memset.pattern.p0.i32.i64(ptr %a, i32 %pattern, i64 17, i1 false)
; CHECK-NEXT: NoModRef:  Ptr: i8* %a.gep.129	<->  call void @llvm.experimental.memset.pattern.p0.i32.i64(ptr %a, i32 %pattern, i64 17, i1 false)

entry:
  load i8, ptr %a
  call void @llvm.experimental.memset.pattern(ptr %a, i32 %pattern, i64 17, i1 0)
  %a.gep.1 = getelementptr i8, ptr %a, i32 1
  store i8 0, ptr %a.gep.1
  %a.gep.129 = getelementptr i8, ptr %a, i32 129
  store i8 1, ptr %a.gep.129

  ret void
}

; Each element is a store of i24, which writes three bytes and leaves the fourth
; byte of its four-byte allocation unchanged, so the call fits in [3 x i8].
define void @test_memset_pattern_i24_object_size() {
; CHECK-LABEL: Function: test_memset_pattern_i24_object_size
; CHECK:      Just Mod:  Ptr: i8* %a.gep.1	<->  call void @llvm.experimental.memset.pattern.p0.i24.i64(ptr %a, i24 0, i64 1, i1 false)

entry:
  %a = alloca [3 x i8]
  call void @llvm.experimental.memset.pattern(ptr %a, i24 0, i64 1, i1 0)
  %a.gep.1 = getelementptr i8, ptr %a, i32 1
  store i8 0, ptr %a.gep.1
  ret void
}

; Two i32 elements write eight bytes, which do not fit in [4 x i8].
define void @test_memset_pattern_i32_object_size() {
; CHECK-LABEL: Function: test_memset_pattern_i32_object_size
; CHECK:      NoModRef:  Ptr: i8* %a.gep.1	<->  call void @llvm.experimental.memset.pattern.p0.i32.i64(ptr %a, i32 0, i64 2, i1 false)

entry:
  %a = alloca [4 x i8]
  call void @llvm.experimental.memset.pattern(ptr %a, i32 0, i64 2, i1 0)
  %a.gep.1 = getelementptr i8, ptr %a, i32 1
  store i8 0, ptr %a.gep.1
  ret void
}
