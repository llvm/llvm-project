; Verify "borsan" is registered as a module pass in PassBuilder.
; RUN: opt --print-passes | FileCheck %s

; CHECK: Module passes:
; CHECK-NOT: Module passes with params:
; CHECK: {{^}}  borsan{{$}}
