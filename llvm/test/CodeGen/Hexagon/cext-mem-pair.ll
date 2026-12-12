; RUN: llc -mtriple=hexagon -mcpu=hexagonv68 -O2 -verify-machineinstrs \
; RUN:   -hexagon-small-data-threshold=0 < %s | FileCheck %s
; RUN: llc -mtriple=hexagon -mcpu=hexagonv68 -O2 -verify-machineinstrs \
; RUN:   -hexagon-small-data-threshold=0 -hexagon-cext-mem-pair=false < %s \
; RUN:   | FileCheck %s --check-prefix=OFF

; Two extended memory operations sharing an initializer fill a whole packet.
; When other extended instructions compete with them for packet space, the
; constant extender optimization replaces a pair of loads or stores with a
; base register by one extended initializer and two non-extended memory
; operations.

@sin_table_512_imported = external dso_local constant [513 x i16], align 8
@tbl = external dso_local constant [0 x i16], align 2
@t = external dso_local global [0 x i16], align 2
@g = external dso_local global [2 x i32], align 4
@tabs = external dso_local constant [129 x { i32, i32 }], align 8

; The table base is materialized once, and the extended sub shares the
; packet with both loads.
; CHECK-LABEL: qhmath_sin_h_c_ref:
; CHECK: [[BASE:r[0-9]+]] = add(r{{[0-9]+}},##sin_table_512_imported)
; CHECK: {
; CHECK-DAG: = sub(##32768,r{{[0-9]+}})
; CHECK-DAG: = memh([[BASE]]+#0)
; CHECK-DAG: = memh([[BASE]]+#2)
; CHECK: }
; OFF-LABEL: qhmath_sin_h_c_ref:
; OFF-DAG: = memh(r{{[0-9]+}}+##sin_table_512_imported)
; OFF-DAG: = memh(r{{[0-9]+}}+##sin_table_512_imported+2)
define signext i16 @qhmath_sin_h_c_ref(i16 signext %x) {
entry:
  %0 = and i16 %x, 32767
  %and = zext nneg i16 %0 to i32
  %shr = lshr i32 %and, 6
  %and1 = shl nuw nsw i32 %and, 9
  %shl = and i32 %and1, 32256
  %arrayidx = getelementptr inbounds nuw [2 x i8], ptr @sin_table_512_imported, i32 %shr
  %1 = load i16, ptr %arrayidx, align 2
  %conv2 = sext i16 %1 to i32
  %arrayidx3 = getelementptr inbounds nuw i8, ptr %arrayidx, i32 2
  %2 = load i16, ptr %arrayidx3, align 2
  %conv4 = sext i16 %2 to i32
  %sub = sub nuw nsw i32 32768, %shl
  %mul = mul nsw i32 %sub, %conv2
  %mul5 = mul nsw i32 %shl, %conv4
  %add6 = add nsw i32 %mul, 16384
  %add7 = add nsw i32 %add6, %mul5
  %shr8 = lshr i32 %add7, 15
  %conv9 = trunc i32 %shr8 to i16
  ret i16 %conv9
}

; A pair of stores to adjacent elements is replaced as well.
; CHECK-LABEL: store_pair:
; CHECK: [[SBASE:r[0-9]+]] = add(##t,asl(r{{[0-9]+}},#1))
; CHECK-DAG: memh([[SBASE]]+#0) = r{{[0-9]+}}
; CHECK-DAG: memh([[SBASE]]+#2) = r{{[0-9]+}}
; OFF-LABEL: store_pair:
; OFF-DAG: memh(r{{[0-9]+}}<<#1+##t) = r{{[0-9]+}}
; OFF-DAG: memh(r{{[0-9]+}}<<#1+##t+2) = r{{[0-9]+}}
define void @store_pair(i32 %i, i32 %a, i32 %b, ptr %p) {
entry:
  %x = add i32 %a, 100000
  %y = add i32 %b, 200000
  %z = sub i32 300000, %a
  %w = and i32 %b, 70000
  store i32 %z, ptr %p, align 4
  %q = getelementptr i32, ptr %p, i32 1
  store i32 %w, ptr %q, align 4
  %x16 = trunc i32 %x to i16
  %y16 = trunc i32 %y to i16
  %a0 = getelementptr inbounds [2 x i8], ptr @t, i32 %i
  store i16 %x16, ptr %a0, align 2
  %a1 = getelementptr inbounds i8, ptr %a0, i32 2
  store i16 %y16, ptr %a1, align 2
  ret void
}

; The extended operand is the stored value, not part of the address, so the
; pair is not replaced.
; CHECK-LABEL: storeimm_pair:
; CHECK-DAG: memw(r{{[0-9]+}}+#8) = ##100003
; CHECK-DAG: memw(r{{[0-9]+}}+#8) = ##100003
define void @storeimm_pair(ptr %p, ptr %q, i32 %a, i32 %b, ptr %r) {
entry:
  %z = sub i32 300000, %a
  %w = and i32 %b, 70000
  store i32 %z, ptr %r, align 4
  %r1 = getelementptr i32, ptr %r, i32 1
  store i32 %w, ptr %r1, align 4
  %p8 = getelementptr i8, ptr %p, i32 8
  store i32 100003, ptr %p8, align 4
  %q8 = getelementptr i8, ptr %q, i32 8
  store i32 100003, ptr %q8, align 4
  ret void
}

; A load and a store are not paired.
; CHECK-LABEL: ldst_pair:
; CHECK-NOT: add(##t,asl(r{{[0-9]+}},#1))
; CHECK-DAG: = memuh(r{{[0-9]+}}<<#1+##t)
; CHECK-DAG: memh(r{{[0-9]+}}<<#1+##t+2) =
define void @ldst_pair(i32 %i, i32 %a, i32 %b, i16 %v, ptr %r) {
entry:
  %z = sub i32 300000, %a
  %w = and i32 %b, 70000
  store i32 %z, ptr %r, align 4
  %r1 = getelementptr i32, ptr %r, i32 1
  store i32 %w, ptr %r1, align 4
  %p0 = getelementptr inbounds [2 x i8], ptr @t, i32 %i
  %l0 = load i16, ptr %p0, align 2
  %p1 = getelementptr inbounds i8, ptr %p0, i32 2
  store i16 %v, ptr %p1, align 2
  %r2 = getelementptr i16, ptr %r, i32 4
  store i16 %l0, ptr %r2, align 2
  ret void
}

; No other extended instructions in the block: replacing the pair would only
; add an initializer in front of the loads.
; CHECK-LABEL: neg_pair:
; CHECK-DAG: = memh(r{{[0-9]+}}<<#1+##tbl)
; CHECK-DAG: = memh(r{{[0-9]+}}<<#1+##tbl+2)
define i32 @neg_pair(i32 %i) {
entry:
  %arrayidx = getelementptr inbounds [2 x i8], ptr @tbl, i32 %i
  %0 = load i16, ptr %arrayidx, align 2
  %conv = sext i16 %0 to i32
  %arrayidx1 = getelementptr i8, ptr %arrayidx, i32 2
  %1 = load i16, ptr %arrayidx1, align 2
  %conv2 = sext i16 %1 to i32
  %mul = mul nsw i32 %conv2, %conv
  ret i32 %mul
}

; The other extended instructions either compute the index or use the
; loaded values, so they cannot share a packet with the loads, and the pair
; is not replaced.
; CHECK-LABEL: struct_pair:
; CHECK-NOT: add(r{{[0-9]+}},##tabs)
; CHECK: memw(r{{[0-9]+}}+##tabs)
define i32 @struct_pair(i32 %k) {
entry:
  %and = and i32 %k, 127
  %arrayidx = getelementptr inbounds nuw [8 x i8], ptr @tabs, i32 %and
  %0 = load i32, ptr %arrayidx, align 8
  %y3 = getelementptr inbounds nuw i8, ptr %arrayidx, i32 4
  %1 = load i32, ptr %y3, align 4
  %mul = mul i32 %0, 100003
  %add = add i32 %1, 124076833
  %mul4 = mul i32 %k, 65537
  %xor = xor i32 %mul, %mul4
  %xor5 = xor i32 %xor, %add
  ret i32 %xor5
}

; A call separates the loads, so they cannot share a packet, and the
; initializer would be live across the call.
; CHECK-LABEL: call_pair:
; CHECK-NOT: add(##tbl,asl(r{{[0-9]+}},#1))
; CHECK-DAG: = memh(r{{[0-9]+}}<<#1+##tbl)
; CHECK-DAG: = memh(r{{[0-9]+}}<<#1+##tbl+2)
define i32 @call_pair(i32 %i, i32 %a, i32 %b) {
entry:
  %x = add i32 %a, 100000
  %y = sub i32 200000, %b
  %p0 = getelementptr inbounds [2 x i8], ptr @tbl, i32 %i
  %l0 = load i16, ptr %p0, align 2
  call void @foo()
  %p1 = getelementptr inbounds i8, ptr %p0, i32 2
  %l1 = load i16, ptr %p1, align 2
  %s0 = sext i16 %l0 to i32
  %s1 = sext i16 %l1 to i32
  %m0 = mul i32 %s0, %x
  %m1 = mul i32 %s1, %y
  %r = add i32 %m0, %m1
  ret i32 %r
}

declare void @foo()

; Absolute-address loads are not replaced.
; CHECK-LABEL: abs_pair:
; CHECK-DAG: = memw(##g)
; CHECK-DAG: = memw(##g+4)
define i32 @abs_pair(i32 %a, i32 %b) {
entry:
  %x = add i32 %a, 100000
  %y = sub i32 200000, %b
  %l0 = load i32, ptr @g, align 4
  %p1 = getelementptr inbounds i8, ptr @g, i32 4
  %l1 = load i32, ptr %p1, align 4
  %m0 = mul i32 %l0, %x
  %m1 = mul i32 %l1, %y
  %r = add i32 %m0, %m1
  ret i32 %r
}

; Volatile loads are not replaced.
; CHECK-LABEL: volatile_pair:
; CHECK-DAG: = memh(r{{[0-9]+}}<<#1+##tbl)
; CHECK-DAG: = memh(r{{[0-9]+}}<<#1+##tbl+2)
define i32 @volatile_pair(i32 %i, i32 %a, i32 %b) {
entry:
  %x = add i32 %a, 100000
  %y = sub i32 200000, %b
  %p0 = getelementptr inbounds [2 x i8], ptr @tbl, i32 %i
  %l0 = load volatile i16, ptr %p0, align 2
  %p1 = getelementptr inbounds i8, ptr %p0, i32 2
  %l1 = load volatile i16, ptr %p1, align 2
  %s0 = sext i16 %l0 to i32
  %s1 = sext i16 %l1 to i32
  %m0 = mul i32 %s0, %x
  %m1 = mul i32 %s1, %y
  %r = add i32 %m0, %m1
  ret i32 %r
}

; The store uses the loaded value, so the pair cannot share a packet.
; CHECK-LABEL: dep_pair:
; CHECK: = memuh(r{{[0-9]+}}<<#1+##t)
; CHECK: memh(r{{[0-9]+}}<<#1+##t+2) =
define void @dep_pair(i32 %i, i32 %a, i32 %b, ptr %p) {
entry:
  %z = sub i32 300000, %a
  %w = and i32 %b, 70000
  store i32 %z, ptr %p, align 4
  %q = getelementptr i32, ptr %p, i32 1
  store i32 %w, ptr %q, align 4
  %a0 = getelementptr inbounds [2 x i8], ptr @t, i32 %i
  %v = load i16, ptr %a0, align 2
  %a1 = getelementptr inbounds i8, ptr %a0, i32 2
  store i16 %v, ptr %a1, align 2
  ret void
}
