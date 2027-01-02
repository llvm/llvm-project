; RUN: llc -mtriple=x86_64-unknown-linux-gnu -mcpu=x86-64 -stop-before=x86-avoid-sfb < %s | FileCheck %s --check-prefixes=CHECK,SSE
; RUN: llc -mtriple=x86_64-unknown-linux-gnu -mcpu=x86-64-v3 -stop-before=x86-avoid-sfb < %s | FileCheck %s --check-prefixes=CHECK,AVX

%struct.view = type { ptr, i32, i32, ptr, i64 }

declare void @consume_pair(ptr byval(%struct.view) align 8, ptr byval(%struct.view) align 8)

; The second byval copy starts 32 bytes into the outgoing argument area.
; CHECK-LABEL: name: two_byval
; CHECK: ADJCALLSTACKDOWN64 64
; SSE-DAG: MOVUPSmr {{.*}} :: (store (s128) into stack + 32, align 8)
; SSE-DAG: MOVUPSmr {{.*}} :: (store (s128) into stack + 48, align 8)
; AVX: VMOVUPSYmr {{.*}} :: (store (s256) into stack + 32, align 8)
; CHECK: CALL64pcrel32
define void @two_byval(ptr %first, ptr %second) {
  call void @consume_pair(ptr byval(%struct.view) align 8 %first, ptr byval(%struct.view) align 8 %second)
  ret void
}
