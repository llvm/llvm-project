; RUN: opt %loadNPMPolly '-passes=polly-custom<detect>' \
; RUN:     -plugin-arg=Polly,-polly-print-detect -disable-output < %s | \
; RUN:     FileCheck %s --check-prefix=ALL
; RUN: opt %loadNPMPolly '-passes=polly-custom<detect>' \
; RUN:     -plugin-arg=Polly,-polly-process-unprofitable=false \
; RUN:     -plugin-arg=Polly,-polly-print-detect -disable-output < %s | \
; RUN:     FileCheck %s --check-prefix=PROFITABLE
;
; Expanding the first loop over the preheader and then the second loop
; replaces one candidate region with another. The profitability check needs
; the final region's detection context to reject this write-only SCoP.
;
;    for (int i = 0; i < n; i++)
;      A[i] = 1.0;
;    for (int j = 0; j < n; j++)
;      B[j] = 2.0;
;
; ALL:             Detected Scops in Function write_only
; ALL-NEXT:        Valid Region for Scop: first => exit
; PROFITABLE:      Detected Scops in Function write_only
; PROFITABLE-EMPTY:

define void @write_only(i32 %n, ptr %A, ptr %B) {
entry:
  %cmp = icmp sgt i32 %n, 0
  br i1 %cmp, label %first, label %exit

first:
  %i = phi i32 [ 0, %entry ], [ %inc, %first ]
  %ap = getelementptr inbounds double, ptr %A, i32 %i
  store double 1.0, ptr %ap
  %inc = add nuw nsw i32 %i, 1
  %first.exit = icmp eq i32 %inc, %n
  br i1 %first.exit, label %preheader, label %first

preheader:
  br label %second

second:
  %j = phi i32 [ 0, %preheader ], [ %next, %second ]
  %bp = getelementptr inbounds double, ptr %B, i32 %j
  store double 2.0, ptr %bp
  %next = add nuw nsw i32 %j, 1
  %second.exit = icmp eq i32 %next, %n
  br i1 %second.exit, label %exit, label %second

exit:
  ret void
}
