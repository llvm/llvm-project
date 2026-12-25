; RUN: not opt -irparser-canonicalize-geps < %s 2>&1 | FileCheck %s

; CHECK: error: could not convert getelementptr to ptradd
@g1 = external global i8
@g2 = global ptr getelementptr (i32, ptr @g1, i64 ptrtoint (ptr @g1 to i64))
