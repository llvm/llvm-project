; RUN: llc -mtriple=armv7-unknown-linux-gnueabihf -O2 < %s -o /dev/null

target datalayout = "e-m:e-p:32:32-Fi8-i64:64-v128:64:128-a:0:32-n32-S64"
target triple = "armv7-unknown-linux-gnueabihf"

@v = external global i64
@a = external global [2 x i8]

define void @f(ptr %v) {
entry:
  store i64 -1, ptr @v, align 8
  store i8 0, ptr @a, align 1
  %0 = load i64, ptr @v, align 8
  %1 = trunc i64 %0 to i32
  %idxprom.peel = sub i32 0, %1
  %arrayidx.peel = getelementptr i8, ptr @a, i32 %idxprom.peel
  store i8 0, ptr %arrayidx.peel, align 1
  store i64 -1, ptr %v, align 8
  ret void
}