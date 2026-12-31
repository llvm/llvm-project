; RUN: llc -verify-machineinstrs < %s -mtriple=ppc32-- | FileCheck %s

; CHECK-COUNT-28: 4294967295
; CHECK-NOT: 4294967295

; These static initializers are too big to hand off to assemblers
; as monolithic blobs.

@x = global i128 -1
@y = global i256 -1
@z = global i512 -1
