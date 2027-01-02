; RUN: llubi --verify-analysis=knownbits < %s 2>&1 | FileCheck %s --allow-empty --implicit-check-not="warning:" --implicit-check-not="Analysis verification failed"
; RUN: llubi --verify-analysis=all --verbose < %s 2>&1 | FileCheck %s --check-prefix=VERBOSE --implicit-check-not="warning:" --implicit-check-not="Analysis verification failed"

define i32 @helper(i32 range(i32 0, 16) %a, ptr align 16 %p) {
entry:
  %m = and i32 %a, 7
  %cond = icmp ult i32 %m, 4
  br i1 %cond, label %then, label %else

then:
  %z = add i32 %m, 0
  %ptri = ptrtoint ptr %p to i64
  %trunc = trunc i64 %ptri to i32
  %v = insertelement <2 x i32> <i32 2, i32 4>, i32 %z, i32 0
  %e = extractelement <2 x i32> %v, i32 0
  %sv = shufflevector <vscale x 2 x i32> splat (i32 2), <vscale x 2 x i32> poison, <vscale x 2 x i32> zeroinitializer
  %se = extractelement <vscale x 2 x i32> %sv, i32 0
  %o1 = or i32 %e, %trunc
  %o2 = or i32 %o1, %se
  ret i32 %o2

else:
  ret i32 0
}

define i32 @main(i32 noundef %argc, ptr nonnull align 8 %argv) {
  %buf = alloca i32, align 16
  %gep = getelementptr i8, ptr %buf, i64 16
  %call = call i32 @helper(i32 3, ptr %gep)
  %ok = icmp ule i32 %call, 65535
  call void @llvm.assume(i1 %ok)
  %masked_call = and i32 %call, 65535
  %buf_ptr = ptrtoint ptr %buf to i64
  %buf_low = trunc i64 %buf_ptr to i32
  %uninit = alloca i8
  %uv = load i8, ptr %uninit
  %p = add nsw i8 127, 1
  %fp = freeze i8 %p
  %u = add i8 %uv, 0
  %z1 = zext i8 %fp to i32
  %z2 = zext i8 %u to i32
  %s1 = add i32 %z1, %z2
  %s2 = or i32 %masked_call, %buf_low
  %sum = add i32 %s1, %s2
  %mask = and i32 %sum, 0
  ret i32 %mask
}

; VERBOSE: Entering function: main
; VERBOSE: Entering function: helper
; VERBOSE: Exiting function: helper
; VERBOSE: Exiting function: main
