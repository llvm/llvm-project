target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

declare ptr @ext_alloc(i64)

define ptr @helper_from_ext() sanitize_alloc_token {
  %p = call ptr @ext_alloc(i64 4) #0, !alloc_token !0
  ret ptr %p
}

attributes #0 = { "alloc-token-extended" }

!0 = !{!"int", i1 false}
