; RUN: llc -mtriple=hexagon -O3 -stop-after=hexagon-isel < %s -o - | FileCheck %s
; Ensure LSR generates loads with offsets aligned to instruction's alignment.
; This is crucial to generate "memd" instructions if std::complex is used in
; ffts.
; CHECK-LABEL: lsr_align_offset
; CHECK: L2_loadri_io %{{[0-9]+}}, 0 {{.*}}align 8
; CHECK-NEXT: L2_loadri_io %{{[0-9]+}}, 4
; CHECK-NEXT: L2_loadri_io %{{[0-9]+}}, 8 {{.*}}align 8
; CHECK-NEXT: L2_loadri_io %{{[0-9]+}}, 12
; CHECK-NEXT: L2_loadri_io %{{[0-9]+}}, 16 {{.*}}align 8
; CHECK-NEXT: L2_loadri_io %{{[0-9]+}}, 20

define noundef i32 @lsr_align_offset(ptr noundef readonly captures(none) %x, i32 noundef %N, ptr noundef readonly captures(none) %weights, ptr noundef writeonly captures(none) %y) local_unnamed_addr #0 {
entry:
  %0 = and i32 %N, 3
  %cmp = icmp eq i32 %0, 0
  tail call void @llvm.assume(i1 %cmp)
  %cmp1 = icmp sgt i32 %N, 3
  br i1 %cmp1, label %for.cond.preheader, label %if.end

for.cond.preheader:                               ; preds = %entry
  %1 = tail call i32 @llvm.hexagon.S2.ct0(i32 %N)
  %sub = sub nsw i32 32, %1
  br label %for.body

for.body:                                         ; preds = %for.body, %for.cond.preheader
  %arrayidx27.phi = phi ptr [ %y, %for.cond.preheader ], [ %arrayidx27.inc, %for.body ]
  %i.085 = phi i32 [ 0, %for.cond.preheader ], [ %add55, %for.body ]
  %m.084 = phi i32 [ 0, %for.cond.preheader ], [ %inc24, %for.body ]
  %shl = shl i32 %i.085, %sub
  %2 = tail call noundef i32 @llvm.hexagon.S2.brev(i32 %shl)
  %arrayidx = getelementptr inbounds { float, float }, ptr %x, i32 %2
  %arrayidx.real = load float, ptr %arrayidx, align 8
  %arrayidx.imagp = getelementptr inbounds nuw i8, ptr %arrayidx, i32 4
  %arrayidx.imag = load float, ptr %arrayidx.imagp, align 4
  %add = or disjoint i32 %i.085, 1
  %shl5 = shl i32 %add, %sub
  %3 = tail call noundef i32 @llvm.hexagon.S2.brev(i32 %shl5)
  %arrayidx7 = getelementptr inbounds { float, float }, ptr %x, i32 %3
  %arrayidx7.real = load float, ptr %arrayidx7, align 8
  %arrayidx7.imagp = getelementptr inbounds nuw i8, ptr %arrayidx7, i32 4
  %arrayidx7.imag = load float, ptr %arrayidx7.imagp, align 4
  %add9 = or disjoint i32 %i.085, 2
  %shl11 = shl i32 %add9, %sub
  %4 = tail call noundef i32 @llvm.hexagon.S2.brev(i32 %shl11)
  %arrayidx13 = getelementptr inbounds { float, float }, ptr %x, i32 %4
  %arrayidx13.real = load float, ptr %arrayidx13, align 8
  %arrayidx13.imagp = getelementptr inbounds nuw i8, ptr %arrayidx13, i32 4
  %arrayidx13.imag = load float, ptr %arrayidx13.imagp, align 4
  %add15 = or disjoint i32 %i.085, 3
  %shl17 = shl i32 %add15, %sub
  %5 = tail call noundef i32 @llvm.hexagon.S2.brev(i32 %shl17)
  %arrayidx19 = getelementptr inbounds { float, float }, ptr %x, i32 %5
  %arrayidx19.real = load float, ptr %arrayidx19, align 8
  %arrayidx19.imagp = getelementptr inbounds nuw i8, ptr %arrayidx19, i32 4
  %arrayidx19.imag = load float, ptr %arrayidx19.imagp, align 4
  %add.r.i = fadd fast float %arrayidx7.real, %arrayidx.real
  %add.i.i = fadd fast float %arrayidx7.imag, %arrayidx.imag
  %sub.r.i = fsub fast float %arrayidx.real, %arrayidx7.real
  %sub.i.i = fsub fast float %arrayidx.imag, %arrayidx7.imag
  %add.r6.i = fadd fast float %arrayidx19.real, %arrayidx13.real
  %add.i7.i = fadd fast float %arrayidx19.imag, %arrayidx13.imag
  %sub.i11.i = fsub fast float %arrayidx13.imag, %arrayidx19.imag
  %fneg.i = fsub fast float %arrayidx19.real, %arrayidx13.real
  %add.r28.i = fadd fast float %add.r6.i, %add.r.i
  %add.i29.i = fadd fast float %add.i7.i, %add.i.i
  %add.r37.i = fadd fast float %sub.i11.i, %sub.r.i
  %add.i38.i = fadd fast float %fneg.i, %sub.i.i
  %sub.r48.i = fsub fast float %add.r.i, %add.r6.i
  %sub.i49.i = fsub fast float %add.i.i, %add.i7.i
  %sub.r59.i = fsub fast float %sub.r.i, %sub.i11.i
  %sub.i60.i = fsub fast float %sub.i.i, %fneg.i
  %arrayidx21 = getelementptr inbounds nuw { float, float }, ptr %weights, i32 %m.084
  %arrayidx21.real = load float, ptr %arrayidx21, align 8
  %arrayidx21.imagp = getelementptr inbounds nuw i8, ptr %arrayidx21, i32 4
  %arrayidx21.imag = load float, ptr %arrayidx21.imagp, align 4
  %arrayidx23 = getelementptr i8, ptr %arrayidx21, i32 8
  %arrayidx23.real = load float, ptr %arrayidx23, align 8
  %arrayidx23.imagp = getelementptr i8, ptr %arrayidx21, i32 12
  %arrayidx23.imag = load float, ptr %arrayidx23.imagp, align 4
  %inc24 = add nuw nsw i32 %m.084, 3
  %arrayidx25 = getelementptr inbounds nuw i8, ptr %arrayidx21, i32 16
  %arrayidx25.real = load float, ptr %arrayidx25, align 8
  %arrayidx25.imagp = getelementptr inbounds nuw i8, ptr %arrayidx21, i32 20
  %arrayidx25.imag = load float, ptr %arrayidx25.imagp, align 4
  %arrayidx27.imagp = getelementptr inbounds nuw i8, ptr %arrayidx27.phi, i32 4
  store float %add.r28.i, ptr %arrayidx27.phi, align 8
  store float %add.i29.i, ptr %arrayidx27.imagp, align 4
  %mul_ac = fmul fast float %arrayidx23.real, %add.r37.i
  %mul_bd = fmul fast float %arrayidx23.imag, %add.i38.i
  %mul_ad = fmul fast float %arrayidx23.imag, %add.r37.i
  %mul_bc = fmul fast float %arrayidx23.real, %add.i38.i
  %mul_r = fsub fast float %mul_ac, %mul_bd
  %mul_i = fadd fast float %mul_ad, %mul_bc
  %arrayidx32 = getelementptr inbounds nuw { float, float }, ptr %y, i32 %add
  %arrayidx32.imagp = getelementptr inbounds nuw i8, ptr %arrayidx32, i32 4
  store float %mul_r, ptr %arrayidx32, align 8
  store float %mul_i, ptr %arrayidx32.imagp, align 4
  %mul_ac36 = fmul fast float %sub.r48.i, %arrayidx21.real
  %mul_bd37 = fmul fast float %sub.i49.i, %arrayidx21.imag
  %mul_ad38 = fmul fast float %arrayidx21.imag, %sub.r48.i
  %mul_bc39 = fmul fast float %sub.i49.i, %arrayidx21.real
  %mul_r40 = fsub fast float %mul_ac36, %mul_bd37
  %mul_i41 = fadd fast float %mul_ad38, %mul_bc39
  %arrayidx43 = getelementptr inbounds nuw { float, float }, ptr %y, i32 %add9
  %arrayidx43.imagp = getelementptr inbounds nuw i8, ptr %arrayidx43, i32 4
  store float %mul_r40, ptr %arrayidx43, align 8
  store float %mul_i41, ptr %arrayidx43.imagp, align 4
  %mul_ac47 = fmul fast float %arrayidx25.real, %sub.r59.i
  %mul_bd48 = fmul fast float %arrayidx25.imag, %sub.i60.i
  %mul_ad49 = fmul fast float %arrayidx25.imag, %sub.r59.i
  %mul_bc50 = fmul fast float %arrayidx25.real, %sub.i60.i
  %mul_r51 = fsub fast float %mul_ac47, %mul_bd48
  %mul_i52 = fadd fast float %mul_ad49, %mul_bc50
  %arrayidx54 = getelementptr inbounds nuw { float, float }, ptr %y, i32 %add15
  %arrayidx54.imagp = getelementptr inbounds nuw i8, ptr %arrayidx54, i32 4
  store float %mul_r51, ptr %arrayidx54, align 8
  store float %mul_i52, ptr %arrayidx54.imagp, align 4
  %add55 = add nuw nsw i32 %i.085, 4
  %cmp2 = icmp slt i32 %add55, %N
  %arrayidx27.inc = getelementptr i8, ptr %arrayidx27.phi, i32 32
  br i1 %cmp2, label %for.body, label %if.end.loopexit

if.end.loopexit:                                  ; preds = %for.body
  br label %if.end

if.end:                                           ; preds = %if.end.loopexit, %entry
  ret i32 0
}
; Function Attrs: nocallback nofree nosync nounwind willreturn memory(none)
declare i32 @llvm.hexagon.S2.ct0(i32) #1

; Function Attrs: nocallback nofree nosync nounwind willreturn memory(inaccessiblemem: write)
declare void @llvm.assume(i1 noundef) #2

; Function Attrs: nocallback nofree nosync nounwind willreturn memory(none)
declare i32 @llvm.hexagon.S2.brev(i32) #1

attributes #0 = { nofree norecurse nosync nounwind memory(argmem: readwrite, inaccessiblemem: write) "frame-pointer"="all" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="hexagonv85" "target-features"="+hvx-length128b,+hvxv85,+v85,-long-calls,-small-data" }
attributes #1 = { nocallback nofree nosync nounwind willreturn memory(none) }
attributes #2 = { nocallback nofree nosync nounwind willreturn memory(inaccessiblemem: write) }
