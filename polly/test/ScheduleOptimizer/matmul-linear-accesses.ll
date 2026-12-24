; DEFINE: %{ast} = opt %loadNPMPolly '-passes=polly-custom<opt-isl;ast>' -disable-output \
; DEFINE:   -plugin-arg=Polly,-polly-print-ast -plugin-arg=Polly,-polly-target-vector-register-bitwidth=256 \
; DEFINE:   -plugin-arg=Polly,-polly-target-1st-cache-level-associativity=8 \
; DEFINE:   -plugin-arg=Polly,-polly-target-2nd-cache-level-associativity=8
; DEFINE: %{L1} = -plugin-arg=Polly,-polly-target-1st-cache-level-size
; DEFINE: %{L2} = -plugin-arg=Polly,-polly-target-2nd-cache-level-size
; DEFINE: %{direct} = FileCheck %s --implicit-check-not=CopyStmt
; DEFINE: %{generic} = FileCheck %s --check-prefix=GENERIC --implicit-check-not="Register tiling"
; RUN: sed 's/icmp slt i64 %i, %rows/icmp slt i64 %i, 1024/' %s > %t
; RUN: %{ast} %{L1}=32768 %{L2}=262144 < %t | %{direct}
; RUN: sed 's/%jnext, 1024/%jnext, 129/' %t | %{ast} %{L1}=32768 %{L2}=262144 | %{direct}
; RUN: sed 's/%jnext, 1024/%jnext, 128/' %t | %{ast} %{L1}=32768 %{L2}=262144 | %{generic}
; RUN: %{ast} %{L1}=262144 %{L2}=262144 < %t | %{generic}
; RUN: %{ast} %{L1}=64 %{L2}=262144 < %t | %{generic}
; RUN: %{ast} %{L1}=32768 %{L2}=64 < %t | %{generic}
; RUN: sed 's/%k, 1024$/%k, 512/' %t | %{ast} %{L1}=32768 %{L2}=262144 | %{generic}
; RUN: %{ast} %{L1}=32768 %{L2}=262144 < %s | %{generic}
;
; For 1024 <= i < 1536, the read of C[2048*i+k] must precede the
; write to C[1024*(2*i)+k] in row 2*i. A stride of 3072 puts the
; reads beyond the output range even with the same base pointer.
; Keep the exact dependences so the scheduler can form a single band.
; RUN: sed -e 's/icmp slt i64 %i, %rows/icmp sge i64 %i, 1024/' \
; RUN:     -e 's/%inext, 1024/%inext, 3072/' \
; RUN:     -e '/%a.row =/s/1024/2048/' -e 's/ptr %A, i64 %a.index/ptr %C, i64 %a.index/' \
; RUN:     %s > %t.shared
; DEFINE: %{shared} = %{ast} %{L1}=32768 %{L2}=262144 -plugin-arg=Polly,-polly-opt-simplify-deps=no
; RUN: %{shared} < %t.shared | %{generic}
; RUN: sed '/%a.row =/s/2048/3072/' %t.shared | %{shared} | %{direct}
;
; C[1024*i+j] += A[1024*i+k] * B[1024*k+j].
; The direct kernel uses cache and register tiles and has no packing copies.
; A 256-row panel of doubles fits exactly in the 256 KiB L2 at 128 columns.
; One more column makes the panel too large for L2.
; A larger reduction tile leaves too few cache blocks for the direct kernel.
; A 64-byte L1 or L2 gives a zero cache tile. The row limit can leave
; a single active row even though the bounding box has 1024 rows.
; With a row stride of 512, successive rows of B overlap. Recovering the
; column as j mod 512 gives the wrong index for j >= 512.
;
; CHECK: // 1st level tiling - Tiles
; CHECK: // Register tiling - Tiles
; CHECK: // Register tiling - Points
; CHECK: Stmt_product(
;
; GENERIC: // 1st level tiling - Tiles
; GENERIC: Stmt_product(

define void @matmul(ptr noalias %A, ptr noalias %B, ptr noalias %C, i64 %rows) {
entry:
  br label %row

row:
  %i = phi i64 [ 0, %entry ], [ %inext, %row.end ]
  %active = icmp slt i64 %i, %rows
  br i1 %active, label %column, label %row.end

column:
  %j = phi i64 [ 0, %row ], [ %jnext, %column.end ]
  %c.row = mul nuw nsw i64 %i, 1024
  %c.index = add nuw nsw i64 %c.row, %j
  %c = getelementptr inbounds double, ptr %C, i64 %c.index
  br label %product

product:
  %k = phi i64 [ 0, %column ], [ %knext, %product ]
  %a.row = mul nuw nsw i64 %i, 1024
  %a.index = add nuw nsw i64 %a.row, %k
  %a = getelementptr inbounds double, ptr %A, i64 %a.index
  %b.row = mul nuw nsw i64 %k, 1024
  %b.index = add nuw nsw i64 %b.row, %j
  %b = getelementptr inbounds double, ptr %B, i64 %b.index
  %x = load double, ptr %a
  %y = load double, ptr %b
  %z = load double, ptr %c
  %xy = fmul double %x, %y
  %sum = fadd double %z, %xy
  store double %sum, ptr %c
  %knext = add nuw nsw i64 %k, 1
  %kdone = icmp eq i64 %knext, 1024
  br i1 %kdone, label %column.end, label %product

column.end:
  %jnext = add nuw nsw i64 %j, 1
  %jdone = icmp eq i64 %jnext, 1024
  br i1 %jdone, label %row.end, label %column

row.end:
  %inext = add nuw nsw i64 %i, 1
  %idone = icmp eq i64 %inext, 1024
  br i1 %idone, label %exit, label %row

exit:
  ret void
}
