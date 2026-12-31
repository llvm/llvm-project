; ModuleID = 'debuginfo-cu-import2.c'
source_filename = "debuginfo-cu-import2.c"
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

@version = external global i32
@version_addr = global ptr @version
@callee.x = external global i32
@x_addr = global ptr @callee.x

; Function Attrs: nounwind uwtable
define i32 @main() {
entry:
  call void (...) @foo()
  ret i32 0
}

declare void @foo(...) #1
