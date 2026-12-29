; RUN: llc -mtriple=mipsel -mcpu=mips32r2 -mattr=+fp64 -O0 -relocation-model=pic \
; RUN:     -stop-after=finalize-isel < %s | FileCheck %s -check-prefix=FP64
; RUN: llc -mtriple=mipsel -mcpu=mips32r2 -O0 -relocation-model=pic \
; RUN:     -stop-after=finalize-isel < %s | FileCheck %s -check-prefix=FP32

; The first two floating-point arguments are passed in $f12 and $f14. With
; 64-bit FPRs FastISel used to pass a double in $f6 and $f7 instead.

declare void @dd(double, double)
declare void @fd(float, double)

define void @call_dd(double %a, double %b) {
; FP64-LABEL: name: call_dd
; FP64-DAG:     [[A:%[0-9]+]]:fgr64 = COPY $d12_64
; FP64-DAG:     [[B:%[0-9]+]]:fgr64 = COPY $d14_64
; FP64:         $d12_64 = COPY [[A]]
; FP64-NEXT:    $d14_64 = COPY [[B]]
; FP64:         JALR {{.*}}, implicit $d12_64, implicit $d14_64
;
; FP32-LABEL: name: call_dd
; FP32:         $d6 = COPY
; FP32-NEXT:    $d7 = COPY
; FP32:         JALR {{.*}}, implicit $d6, implicit $d7
  call void @dd(double %a, double %b)
  ret void
}

define void @call_dd_swap(double %a, double %b) {
; FP64-LABEL: name: call_dd_swap
; FP64-DAG:     [[A:%[0-9]+]]:fgr64 = COPY $d12_64
; FP64-DAG:     [[B:%[0-9]+]]:fgr64 = COPY $d14_64
; FP64:         $d12_64 = COPY [[B]]
; FP64-NEXT:    $d14_64 = COPY [[A]]
; FP64:         JALR {{.*}}, implicit $d12_64, implicit $d14_64
;
; FP32-LABEL: name: call_dd_swap
; FP32:         $d6 = COPY
; FP32-NEXT:    $d7 = COPY
; FP32:         JALR {{.*}}, implicit $d6, implicit $d7
  call void @dd(double %b, double %a)
  ret void
}

define void @call_fd(float %a, double %b) {
; FP64-LABEL: name: call_fd
; FP64-DAG:     [[A:%[0-9]+]]:fgr32 = COPY $f12
; FP64-DAG:     [[B:%[0-9]+]]:fgr64 = COPY $d14_64
; FP64:         $f12 = COPY [[A]]
; FP64-NEXT:    $d14_64 = COPY [[B]]
; FP64:         JALR {{.*}}, implicit $f12, implicit $d14_64
;
; FP32-LABEL: name: call_fd
; FP32:         $f12 = COPY
; FP32-NEXT:    $d7 = COPY
; FP32:         JALR {{.*}}, implicit $f12, implicit $d7
  call void @fd(float %a, double %b)
  ret void
}
