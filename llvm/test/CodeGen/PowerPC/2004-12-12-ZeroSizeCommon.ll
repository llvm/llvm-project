; RUN: llc -verify-machineinstrs < %s -mtriple=ppc32-- | FileCheck %s

; CHECK-NOT: .comm{{.*}}X,0

@X = linkonce global {  } zeroinitializer               ; <ptr> [#uses=0]

