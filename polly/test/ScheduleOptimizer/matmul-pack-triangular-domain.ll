; RUN: opt %loadNPMPolly '-passes=polly-custom<opt-isl>' \
; RUN:     -plugin-arg=Polly,-polly-target-vector-register-bitwidth=256 \
; RUN:     -plugin-arg=Polly,-polly-pattern-matching-nc-quotient=2 \
; RUN:     -plugin-arg=Polly,-polly-target-1st-cache-level-size=2048 \
; RUN:     -plugin-arg=Polly,-polly-target-1st-cache-level-associativity=8 \
; RUN:     -plugin-arg=Polly,-polly-print-opt-isl -disable-output < %s | FileCheck %s
;
; C[i][j] += A[i][k] * B[k][j] for 0 <= j <= 2*i + 1.
; Row i is the first to use columns 2*i and 2*i + 1. Copy each B[k][j]
; once, in tile (j / 16, k / 16). All rows are in the same row tile,
; but the columns span two tiles.
;
; CHECK:      domain:
; CHECK-SAME: CopyStmt_0[i0, i1, i2] : i1 >= 2i0 and 0 <= i1 <= 31
; CHECK-SAME: and i1 <= 1 + 2i0 and 0 <= i2 <= 31{{ *[;}]}}
; CHECK:      schedule:
; CHECK-SAME: CopyStmt_0[i0, i1, i2] -> [(floor((i1)/16))]
; CHECK-SAME: CopyStmt_0[i0, i1, i2] -> [(floor((i2)/16))]

define void @lower_triangle(ptr noalias %A, ptr noalias %B, ptr noalias %C) {
entry:
  br label %row

row:
  %i = phi i64 [ 0, %entry ], [ %inext, %row.end ]
  br label %column

column:
  %j = phi i64 [ 0, %row ], [ %jnext, %column.end ]
  %c = getelementptr inbounds [32 x double], ptr %C, i64 %i, i64 %j
  br label %product

product:
  %k = phi i64 [ 0, %column ], [ %knext, %product ]
  %a = getelementptr inbounds [32 x double], ptr %A, i64 %i, i64 %k
  %b = getelementptr inbounds [32 x double], ptr %B, i64 %k, i64 %j
  %x = load double, ptr %a
  %y = load double, ptr %b
  %z = load double, ptr %c
  %xy = fmul double %x, %y
  %sum = fadd double %z, %xy
  store double %sum, ptr %c
  %knext = add nuw nsw i64 %k, 1
  %kdone = icmp eq i64 %knext, 32
  br i1 %kdone, label %column.end, label %product

column.end:
  %jnext = add nuw nsw i64 %j, 1
  %twice = mul nuw nsw i64 %i, 2
  %last = add nuw nsw i64 %twice, 1
  %jdone = icmp ugt i64 %jnext, %last
  br i1 %jdone, label %row.end, label %column

row.end:
  %inext = add nuw nsw i64 %i, 1
  %idone = icmp eq i64 %inext, 16
  br i1 %idone, label %exit, label %row

exit:
  ret void
}
