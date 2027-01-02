; RUN: opt -passes=constmerge -S < %s | FileCheck %s

@bank1 = internal unnamed_addr constant i32 42 #0
@bank2 = internal unnamed_addr constant i32 42 #1
@ordinary = internal unnamed_addr constant i32 42

@plain_a = internal unnamed_addr constant i32 43
@plain_b = internal unnamed_addr constant i32 43

; CHECK-DAG: @bank1 = internal unnamed_addr constant i32 42 #[[BANK1:[0-9]+]]
; CHECK-DAG: @bank2 = internal unnamed_addr constant i32 42 #[[BANK2:[0-9]+]]
; CHECK-DAG: @ordinary = internal unnamed_addr constant i32 42

declare void @consume(ptr)

define void @test_sections() {
; CHECK-LABEL: define void @test_sections(
; CHECK: call void @consume(ptr @bank1)
; CHECK: call void @consume(ptr @bank2)
; CHECK: call void @consume(ptr @ordinary)
  call void @consume(ptr @bank1)
  call void @consume(ptr @bank2)
  call void @consume(ptr @ordinary)
  ret void
}

define void @test_merge() {
; CHECK-LABEL: define void @test_merge(
; CHECK: call void @consume(ptr [[MERGED:@plain_.]])
; CHECK: call void @consume(ptr [[MERGED]])
  call void @consume(ptr @plain_a)
  call void @consume(ptr @plain_b)
  ret void
}

attributes #0 = { "rodata-section"=".bank1" }
attributes #1 = { "rodata-section"=".bank2" }

; CHECK-DAG: attributes #[[BANK1]] = { "rodata-section"=".bank1" }
; CHECK-DAG: attributes #[[BANK2]] = { "rodata-section"=".bank2" }
