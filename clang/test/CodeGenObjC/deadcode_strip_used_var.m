// RUN: %clang_cc1 %s -emit-llvm -o - -triple i386-apple-darwin10 -fobjc-runtime=macosx-fragile-10.5 | FileCheck %s
// RUN: %clang_cc1 %s -emit-llvm -o - -triple x86_64-apple-darwin10 -fobjc-runtime=macosx-fragile-10.5 | FileCheck %s

// CHECK: @llvm.used = appending global [2 x ptr] [ptr @XXXXXX, ptr @YYYY], section "llvm.metadata"
// CHECK-NOT: llvm.used


__attribute__((used)) static int  XXXXXX  __attribute__ ((section ("__DATA,__Xinterpose"))) ;
__attribute__((used)) static int  YYYY  __attribute__ ((section ("__DATA,__Xinterpose"))) ;

