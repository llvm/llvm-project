; RUN: llc -mtriple=x86_64-unknown-linux-gnu -mcpu=x86-64 -stop-after=x86-avoid-sfb -verify-machineinstrs < %s | FileCheck %s --check-prefixes=CHECK,SSE
; RUN: llc -mtriple=x86_64-unknown-linux-gnu -mcpu=x86-64-v3 -stop-after=x86-avoid-sfb -verify-machineinstrs < %s | FileCheck %s --check-prefixes=CHECK,AVX

target triple = "x86_64-unknown-linux-gnu"

%struct.view = type { ptr, i32, i32, ptr, i64 }

declare i64 @consume(ptr byval(%struct.view) align 8)

declare i64 @consume_pair(ptr byval(%struct.view) align 8, ptr byval(%struct.view) align 8)

; Split the copy into loads that match the earlier narrow stores.
; CHECK-LABEL: name: caller
; CHECK: ADJCALLSTACKDOWN64 32
; CHECK-NEXT: [[A:%[0-9]+]]:gr64 = MOV64rm %stack.0.v, 1, $noreg, 0, $noreg
; CHECK-NEXT: [[B:%[0-9]+]]:gr32 = MOV32rm %stack.0.v, 1, $noreg, 8, $noreg
; CHECK-NEXT: [[C:%[0-9]+]]:gr32 = MOV32rm %stack.0.v, 1, $noreg, 12, $noreg
; CHECK-NEXT: [[D:%[0-9]+]]:gr64 = MOV64rm %stack.0.v, 1, $noreg, 16, $noreg
; CHECK-NEXT: [[E:%[0-9]+]]:gr64 = MOV64rm %stack.0.v, 1, $noreg, 24, $noreg
; CHECK-NEXT: [[SP:%[0-9]+]]:gr64 = COPY $rsp
; CHECK-DAG: MOV64mr [[SP]], 1, $noreg, 0, $noreg, [[A]] :: (store (s64) into stack)
; CHECK-DAG: MOV32mr [[SP]], 1, $noreg, 8, $noreg, [[B]] :: (store (s32) into stack + 8, align 8)
; CHECK-DAG: MOV32mr [[SP]], 1, $noreg, 12, $noreg, [[C]] :: (store (s32) into stack + 12, basealign 8)
; CHECK-DAG: MOV64mr [[SP]], 1, $noreg, 16, $noreg, [[D]] :: (store (s64) into stack + 16)
; CHECK-DAG: MOV64mr [[SP]], 1, $noreg, 24, $noreg, [[E]] :: (store (s64) into stack + 24)
; CHECK: CALL64pcrel32
define i64 @caller(ptr %p, i32 %n, i64 %sz) {
  %v = alloca %struct.view, align 8
  store ptr %p, ptr %v, align 8
  %f1 = getelementptr inbounds i8, ptr %v, i64 8
  store i32 %n, ptr %f1, align 8
  %f2 = getelementptr inbounds i8, ptr %v, i64 12
  store i32 0, ptr %f2, align 4
  %f3 = getelementptr inbounds i8, ptr %v, i64 16
  store ptr %p, ptr %f3, align 8
  %f4 = getelementptr inbounds i8, ptr %v, i64 24
  store i64 %sz, ptr %f4, align 8
  %r = call i64 @consume(ptr byval(%struct.view) align 8 %v)
  ret i64 %r
}

; Preserve the nonzero outgoing stack offset and only split the local source.
; CHECK-LABEL: name: two_byval
; CHECK: ADJCALLSTACKDOWN64 64
; CHECK-NEXT: [[A:%[0-9]+]]:gr64 = MOV64rm %stack.0.v, 1, $noreg, 0, $noreg
; CHECK-NEXT: [[B:%[0-9]+]]:gr32 = MOV32rm %stack.0.v, 1, $noreg, 8, $noreg
; CHECK-NEXT: [[C:%[0-9]+]]:gr32 = MOV32rm %stack.0.v, 1, $noreg, 12, $noreg
; CHECK-NEXT: [[D:%[0-9]+]]:gr64 = MOV64rm %stack.0.v, 1, $noreg, 16, $noreg
; CHECK-NEXT: [[E:%[0-9]+]]:gr64 = MOV64rm %stack.0.v, 1, $noreg, 24, $noreg
; CHECK-NEXT: [[SP:%[0-9]+]]:gr64 = COPY $rsp
; CHECK-DAG: MOV64mr [[SP]], 1, $noreg, 32, $noreg, [[A]] :: (store (s64) into stack + 32)
; CHECK-DAG: MOV32mr [[SP]], 1, $noreg, 40, $noreg, [[B]] :: (store (s32) into stack + 40, align 8)
; CHECK-DAG: MOV32mr [[SP]], 1, $noreg, 44, $noreg, [[C]] :: (store (s32) into stack + 44, basealign 8)
; CHECK-DAG: MOV64mr [[SP]], 1, $noreg, 48, $noreg, [[D]] :: (store (s64) into stack + 48)
; CHECK-DAG: MOV64mr [[SP]], 1, $noreg, 56, $noreg, [[E]] :: (store (s64) into stack + 56)
; SSE: MOVUPSrm %0, 1, $noreg, 0, $noreg
; AVX: VMOVUPSYrm %0, 1, $noreg, 0, $noreg
; CHECK: CALL64pcrel32
define i64 @two_byval(ptr %first, ptr %p, i32 %n, i64 %sz) {
  %v = alloca %struct.view, align 8
  store ptr %p, ptr %v, align 8
  %f1 = getelementptr inbounds i8, ptr %v, i64 8
  store i32 %n, ptr %f1, align 8
  %f2 = getelementptr inbounds i8, ptr %v, i64 12
  store i32 0, ptr %f2, align 4
  %f3 = getelementptr inbounds i8, ptr %v, i64 16
  store ptr %p, ptr %f3, align 8
  %f4 = getelementptr inbounds i8, ptr %v, i64 24
  store i64 %sz, ptr %f4, align 8
  %r = call i64 @consume_pair(ptr byval(%struct.view) align 8 %first, ptr byval(%struct.view) align 8 %v)
  ret i64 %r
}

; A fixed incoming stack object is not covered by the new no-alias case.
; CHECK-LABEL: name: incoming_byval
; CHECK: ADJCALLSTACKDOWN64 32
; SSE-NEXT: {{%[0-9]+}}:vr128 = MOVAPSrm %fixed-stack.0
; AVX-NEXT: {{%[0-9]+}}:vr256 = VMOVUPSYrm %fixed-stack.0
; CHECK: CALL64pcrel32
define i64 @incoming_byval(ptr byval(%struct.view) align 8 %v, ptr %p, i32 %n, i64 %sz) {
  store ptr %p, ptr %v, align 8
  %f1 = getelementptr inbounds i8, ptr %v, i64 8
  store i32 %n, ptr %f1, align 8
  %f2 = getelementptr inbounds i8, ptr %v, i64 12
  store i32 0, ptr %f2, align 4
  %f3 = getelementptr inbounds i8, ptr %v, i64 16
  store ptr %p, ptr %f3, align 8
  %f4 = getelementptr inbounds i8, ptr %v, i64 24
  store i64 %sz, ptr %f4, align 8
  %r = call i64 @consume(ptr byval(%struct.view) align 8 %v)
  ret i64 %r
}
