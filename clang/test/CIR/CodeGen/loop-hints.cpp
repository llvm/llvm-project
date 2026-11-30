// RUN: %clang_cc1 -std=c++17 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s --check-prefix=CIR,BEFORE,BEFORE-NOOPT
// RUN: %clang_cc1 -std=c++17 -triple x86_64-unknown-linux-gnu -fclangir -O2 -fno-unroll-loops -falign-loops=32 -emit-cir %s -o %t-opts.cir
// RUN: FileCheck --input-file=%t-opts.cir %s --check-prefix=CIR,BEFORE,BEFORE-OPT
// RUN: cir-opt --cir-flatten-cfg %t.cir -o %t-flat.cir
// RUN: FileCheck --input-file=%t-flat.cir %s --check-prefix=CIR,AFTER
// RUN: %clang_cc1 -std=c++17 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s --check-prefixes=LLVM,BOTH
// RUN: %clang_cc1 -std=c++17 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s --check-prefixes=OGCG,BOTH

void use(int);
int arr[3];

// CIR-LABEL: cir.func {{.*}} @_Z17must_progress_fori
void must_progress_for(int n) {
  for (int i = 0; i < n; ++i)
    use(i);
  // BEFORE: cir.for : cond {
  // BEFORE: } body {
  // BEFORE: } step {
  // BEFORE-NOOPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress>
  // BEFORE-OPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress unroll = disable code_align = 32>
  // BEFORE: cir.return

  // AFTER: cir.br ^[[INIT:.*]]{{$}}
  // AFTER: ^[[INIT]]:
  // AFTER-NEXT: %[[I:.*]] = cir.alloca "i"
  // AFTER-NEXT: %[[ZERO:.*]] = cir.const #cir.int<0> : !s32i
  // AFTER-NEXT: cir.store align(4) %[[ZERO]], %[[I]] : !s32i, !cir.ptr<!s32i>
  // AFTER-NEXT: cir.br ^[[COND:.*]]

  // AFTER: ^[[COND]]:
  // AFTER-NEXT: %[[LOAD_I:.*]] = cir.load align(4) %
  // AFTER-NEXT: %[[LOAD_N:.*]] = cir.load align(4) %
  // AFTER-NEXT: %[[CMP:.*]] = cir.cmp lt %[[LOAD_I]], %[[LOAD_N]] : !s32i
  // AFTER-NEXT: cir.brcond %[[CMP]] ^[[BODY:.*]], ^[[END:.*]]{{$}}

  // AFTER: ^[[BODY]]:
  // AFTER-NEXT: cir.load align(4)
  // AFTER-NEXT: cir.call @_Z3usei
  // AFTER-NEXT: cir.br ^[[STEP:.*]]{{$}}

  // AFTER: ^[[STEP]]:
  // AFTER-NEXT: cir.load
  // AFTER-NEXT: cir.inc
  // AFTER-NEXT: cir.store
  // AFTER-NEXT: cir.br ^[[COND]] loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress>

  // AFTER: ^[[END]]:
  // Note: There is a dead-branch here happening too, omitted for brevity.
  // AFTER: cir.return
}

// BOTH-LABEL: define {{.*}} @_Z17must_progress_fori(
// BOTH: br {{.*}}!llvm.loop ![[L1_1:[0-9]+]]

// CIR-LABEL: cir.func {{.*}} @_Z19must_progress_whilei
void must_progress_while(int n) {
  while (n--)
    use(n);

  // BEFORE: cir.while {
  // BEFORE: } do {
  // BEFORE-NOOPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress>
  // BEFORE-OPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress unroll = disable code_align = 32>
  // BEFORE: cir.return

  // AFTER: cir.br ^[[START:.*]]{{$}}

  // AFTER: ^[[START]]:
  // AFTER-NEXT: cir.br ^[[COND:.*]]{{$}}

  // AFTER: ^[[COND]]:
  // AFTER-NEXT: cir.load
  // AFTER-NEXT: cir.dec
  // AFTER-NEXT: cir.store
  // AFTER-NEXT: %[[CMP:.*]] = cir.cast int_to_bool
  // AFTER-NEXT: cir.brcond %[[CMP]] ^[[BODY:.*]], ^[[END:.*]]{{$}}

  // AFTER: ^[[BODY]]:
  // AFTER-NEXT: cir.load
  // AFTER-NEXT: cir.call @_Z3usei
  // AFTER-NEXT: cir.br ^[[COND]] loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress>

  // AFTER: ^[[END]]:
  // Note: There is a dead-branch here happening too, omitted for brevity.
  // AFTER: cir.return

}

// BOTH-LABEL: define {{.*}} @_Z19must_progress_whilei(
// BOTH: br {{.*}}!llvm.loop ![[L2_1:[0-9]+]]

// CIR-LABEL: cir.func {{.*}} @_Z22must_progress_do_whilei
void must_progress_do_while(int n) {
  do {
    use(n);
  } while (n > 0);
  // BEFORE: cir.do {
  // BEFORE: } while {
  // BEFORE-NOOPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress>
  // BEFORE-OPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress unroll = disable code_align = 32>
  // BEFORE: cir.return

  // AFTER: cir.br ^[[START:.*]]{{$}}

  // AFTER: ^[[START]]:
  // AFTER-NEXT:  cir.br ^[[BODY_LANDING_PAD:.*]]{{$}}

  // AFTER: ^[[COND:.*]]:  // pred:
  // AFTER-NEXT: cir.load
  // AFTER-NEXT: cir.const #cir.int<0> : !s32i
  // AFTER-NEXT: %[[CMP:.*]] = cir.cmp
  // AFTER-NEXT: cir.brcond %[[CMP]] ^[[NEXT_ITR:.*]], ^[[END:.*]] loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress>

  // AFTER: ^[[NEXT_ITR]]:
  // AFTER-NEXT: cir.br ^[[BODY:.*]]{{$}}

  // AFTER: ^[[BODY]]:
  // AFTER-NEXT: cir.load
  // AFTER-NEXT: cir.call @_Z3usei(
  // AFTER-NEXT: cir.br ^[[RETURN_TO_COND:.*]]{{$}}

  // AFTER: ^[[RETURN_TO_COND]]:
  // AFTER-NEXT: cir.br ^[[COND]]{{$}}

  // AFTER: ^[[END]]:
  // Note: There is a dead-branch here happening too, omitted for brevity.
  // AFTER: cir.return
}

// BOTH-LABEL: define {{.*}} @_Z22must_progress_do_whilei(
// BOTH: br {{.*}}!llvm.loop ![[L3_1:[0-9]+]]

// CIR-LABEL: cir.func {{.*}} @_Z23must_progress_range_fori
void must_progress_range_for(int n) {
  for (int x : arr)
    use(x);
  // Note: NO loop hints on range for, inherited behavior from OGCG.
  // BEFORE: cir.scope {
  // BEFORE:   cir.for : cond {
  // BEFORE:   } body {
  // BEFORE:   } step {
  // BEFORE:   } loc
  // BEFORE: } loc
  // BEFORE: cir.return

  // AFTER: cir.br ^[[START:.*]]{{$}}

  // AFTER: ^[[START]]:
  // Lots of stuff for iterator handling omitted.
  // AFTER: cir.br ^[[COND:.*]]{{$}}

  // AFTER: ^[[COND]]:
  // AFTER-NEXT: cir.load
  // AFTER-NEXT: cir.load
  // AFTER-NEXT: %[[CMP:.*]] = cir.cmp ne
  // AFTER-NEXT: cir.brcond %[[CMP]] ^[[BODY:.*]], ^[[END:.*]]{{$}}

  // AFTER: ^[[BODY]]:
  // AFTER-NEXT: cir.load
  // AFTER-NEXT: cir.load
  // AFTER-NEXT: cir.store
  // AFTER-NEXT: cir.load
  // AFTER-NEXT: cir.call @_Z3usei(
  // AFTER-NEXT: cir.br ^[[INC:.*]]{{$}}

  // AFTER: ^[[INC]]:
  // AFTER:   cir.load
  // AFTER:   cir.const #cir.int<1> : !s32i
  // AFTER:   cir.ptr_stride
  // AFTER:   cir.store
  // AFTER:   cir.br ^[[COND]]

  // AFTER: ^[[END]]:
  // Note: There is a dead-branch here happening too, omitted for brevity.
  // AFTER: cir.return
}

// CIR-LABEL: cir.func {{.*}} @_Z21must_progress_inf_forv
void must_progress_inf_for() {
  for (;;) {
  }
  // NOT must-progress because it is an inf loop.
  // BEFORE: cir.scope {
  // BEFORE:   cir.for : cond {
  // BEFORE:   } body {
  // BEFORE:   } step {
  // BEFORE-NOOPT:   } loc
  // BEFORE-OPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < unroll = disable code_align = 32>
  // BEFORE: } loc
  // BEFORE: cir.return

  // AFTER: cir.br ^[[START:.*]]{{$}}
  // AFTER: ^[[START]]:  // pred: ^bb0
  // AFTER-NEXT: cir.br ^[[COND:.*]]{{$}}

  // AFTER: ^[[COND]]:
  // AFTER-NEXT: %[[TRUE:.*]] = cir.const #true
  // AFTER-NEXT: cir.brcond %[[TRUE]] ^[[BODY:.*]], ^[[END:.*]]

  // AFTER: ^[[BODY]]:
  // AFTER-NEXT:   cir.br ^[[INC:.*]]{{$}}
  // AFTER: ^[[INC]]:
  // AFTER-NEXT:   cir.br ^[[COND]]{{$}}

  // AFTER: ^[[END]]:
  // Note: There is a dead-branch here happening too, omitted for brevity.
  // AFTER: cir.return
}

// CIR-LABEL: cir.func {{.*}} @_Z21continue_break_in_fori
void continue_break_in_for(int n) {
  for (int i = 0; i < n; ++i) {
    if (i & 1)
      continue;
    if (i > 8)
      break;
    use(i);
  }
  // BEFORE: cir.for : cond {
  // BEFORE: } body {
  // BEFORE: } step {
  // BEFORE-NOOPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress>
  // BEFORE-OPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress unroll = disable code_align = 32>
  // BEFORE: cir.return

  // AFTER: cir.br ^[[INIT:.*]]{{$}}
  // AFTER: ^[[INIT]]:
  // AFTER-NEXT: cir.alloca "i"
  // AFTER-NEXT: cir.const #cir.int<0> : !s32i
  // AFTER-NEXT: cir.store
  // AFTER-NEXT: cir.br ^[[COND]]{{$}}

  // AFTER: ^[[COND]]:
  // AFTER-NEXT: cir.load
  // AFTER-NEXT: cir.load
  // AFTER-NEXT: %[[CMP:.*]] = cir.cmp lt
  // AFTER-NEXT: cir.brcond %[[CMP]] ^[[NEXT:.*]], ^[[END:.*]]{{$}}

  // AFTER: ^[[NEXT]]:
  // AFTER-NEXT: cir.br ^[[EXTRA_BLOCK_1:.*]]{{$}}

  // AFTER: ^[[EXTRA_BLOCK_1]]:
  // AFTER-NEXT: cir.br ^[[IF_1_COND:.*]]{{$}}

  // AFTER: ^[[IF_1_COND]]:
  // AFTER-NEXT: cir.load
  // AFTER-NEXT: cir.const #cir.int<1> : !s32i
  // AFTER-NEXT: cir.and
  // AFTER-NEXT: %[[AND_ONE:.*]] = cir.cast int_to_bool
  // AFTER-NEXT: cir.brcond %[[AND_ONE]] ^[[CONTINUE:.*]], ^[[BODY_AFTER_CONTINUE:.*]]{{$}}

  // AFTER: ^[[CONTINUE]]:
  // AFTER-NEXT: cir.br ^[[INC:.*]]{{$}}

  // AFTER: ^[[BODY_AFTER_CONTINUE]]:
  // AFTER-NEXT: cir.br ^[[EXTRA_BLOCK_2:.*]]{{$}}

  // AFTER: ^[[EXTRA_BLOCK_2]]:
  // AFTER-NEXT: cir.br ^[[IF_2_COND:.*]]{{$}}

  // AFTER: ^[[IF_2_COND]]:
  // AFTER-NEXT: cir.load
  // AFTER-NEXT: cir.const #cir.int<8> : !s32i
  // AFTER-NEXT: %[[CMP:.*]] = cir.cmp gt
  // AFTER-NEXT: cir.brcond %[[CMP]] ^[[BREAK:.*]], ^[[SKIP_BREAK:.*]]{{$}}

  // AFTER: ^[[BREAK]]:
  // AFTER-NEXT: cir.br ^[[END]]

  // AFTER: ^[[SKIP_BREAK]]:
  // AFTER-NEXT:   cir.br ^[[BODY_REST:.*]]{{$}}

  // AFTER: ^[[BODY_REST]]:
  // AFTER-NEXT: cir.load
  // AFTER-NEXT: cir.call @_Z3usei
  // AFTER-NEXT: cir.br ^[[BODY_END:.*]]{{$}}

  // AFTER: ^[[BODY_END]]:
  // AFTER-NEXT: cir.br ^[[INC]]{{$}}

  // AFTER: ^[[INC]]:
  // AFTER-NEXT: cir.load
  // AFTER-NEXT: cir.inc
  // AFTER-NEXT: cir.store
  // AFTER-NEXT: cir.br ^[[COND]] loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress>

  // AFTER: ^[[END]]:
  // Note: There is a dead-branch here happening too, omitted for brevity.
  // AFTER: cir.return
}

// BOTH-LABEL: define {{.*}} @_Z21continue_break_in_fori(
// BOTH: br {{.*}}!llvm.loop ![[L6_1:[0-9]+]]

// CIR-LABEL: cir.func {{.*}} @_Z17continue_in_whilei
void continue_in_while(int n) {
  while (n--) {
    if (n & 1)
      continue;
    use(n);
  }
  // BEFORE: cir.while {
  // BEFORE: } do {
  // BEFORE:   cir.scope {
  // BEFORE:     cir.scope {
  // BEFORE:       cir.if {{.*}} {
  // BEFORE:       } loc
  // BEFORE:     } loc
  // BEFORE:   } loc
  // BEFORE-NOOPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress>
  // BEFORE-OPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress unroll = disable code_align = 32>
  // BEFORE: cir.return

  // AFTER: cir.br ^[[START:.*]]{{$}}
  // AFTER: ^[[START]]:
  // AFTER-NEXT:cir.br ^[[COND]]{{$}}

  // AFTER: ^[[COND]]:
  // AFTER-NEXT: cir.load
  // AFTER-NEXT: cir.dec nsw
  // AFTER-NEXT: cir.store
  // AFTER-NEXT: %[[CMP:.*]] = cir.cast int_to_bool
  // AFTER-NEXT: cir.brcond %[[CMP]] ^[[START_BODY:.*]], ^[[END:.*]]{{$}}

  // AFTER: ^[[START_BODY]]:
  // AFTER-NEXT: cir.br ^[[START_IF:.*]]{{$}}

  // AFTER: ^[[START_IF]]:
  // AFTER-NEXT: cir.br ^[[IF_COND:.*]]{{$}}

  // AFTER: ^[[IF_COND]]:
  // AFTER-NEXT: cir.load
  // AFTER-NEXT: cir.const #cir.int<1> : !s32i
  // AFTER-NEXT: cir.and
  // AFTER-NEXT: %[[AND:.*]] = cir.cast int_to_bool
  // AFTER-NEXT: cir.brcond %[[AND]] ^[[CONTINUE:.*]], ^[[NO_CONTINUE:.*]]{{$}}

  // AFTER: ^[[CONTINUE]]:
  // AFTER-NEXT: cir.br ^[[COND]] loop_id distinct{{\[}}[[LOOP_ID:[0-9]+]]{{\]}}<> loop_hints < must_progress>

  // AFTER: ^[[NO_CONTINUE]]:
  // AFTER-NEXT: cir.br ^[[BODY_REST:.*]]{{$}}

  // AFTER: ^[[BODY_REST]]:
  // AFTER-NEXT: cir.load
  // AFTER-NEXT: cir.call @_Z3usei
  // AFTER-NEXT: cir.br ^[[NEXT_ITR:.*]]{{$}}

  // AFTER: ^[[NEXT_ITR]]:
  // AFTER-NEXT: cir.br ^[[COND]] loop_id distinct{{\[}}[[LOOP_ID]]{{\]}}<> loop_hints < must_progress>

  // AFTER: ^[[END]]:
  // Note: There is a dead-branch here happening too, omitted for brevity.
  // AFTER: cir.return
}

// BOTH-LABEL: define {{.*}} @_Z17continue_in_whilei(
// BOTH: br {{.*}}!llvm.loop ![[L7_1:[0-9]+]]
// BOTH: br {{.*}}!llvm.loop ![[L7_2:[0-9]+]]

// CIR-LABEL: cir.func {{.*}} @_Z20continue_in_do_whilei
void continue_in_do_while(int n) {
  do {
    if (n & 1)
      continue;
    use(n);
  } while (--n);

  // BEFORE: cir.do {
  // BEFORE: } while {
  // BEFORE-NOOPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress>
  // BEFORE-OPT:} loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress unroll = disable code_align = 32>
  // BEFORE: cir.return

  // AFTER: cir.br ^[[START]]

  // AFTER: ^[[START]]:
  // AFTER-NEXT: cir.br ^[[BODY_START:.*]]{{$}}

  // AFTER: ^[[COND]]:
  // AFTER-NEXT: cir.load
  // AFTER-NEXT: cir.dec nsw
  // AFTER-NEXT: cir.store
  // AFTER-NEXT: %[[AFTER_DEC:.*]] = cir.cast int_to_bool
  // AFTER-NEXT: cir.brcond %[[AFTER_DEC]] ^[[BODY_START:.*]], ^[[END:.*]] loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress>

  // AFTER: ^[[BODY_START]]:
  // AFTER-NEXT: cir.br ^[[BODY_START_2:.*]]{{$}}
 
  // AFTER: ^[[BODY_START_2]]:
  // AFTER-NEXT: cir.br ^[[IF_COND:.*]]{{$}}

  // AFTER: ^[[IF_COND]]:
  // AFTER-NEXT: cir.load
  // AFTER-NEXT: cir.const #cir.int<1> : !s32i
  // AFTER-NEXT: cir.and
  // AFTER-NEXT: %[[AND:.*]] = cir.cast int_to_bool
  // AFTER-NEXT: cir.brcond %[[AND]] ^[[CONTINUE:.*]], ^[[NO_CONTINUE:.*]]{{$}}

  // AFTER: ^[[CONTINUE]]:
  // AFTER-NEXT: cir.br ^[[COND]]{{$}}

  // AFTER:  ^[[NO_CONTINUE]]:
  // AFTER-NEXT:  cir.br ^[[BODY_REST:.*]]{{$}}

  // AFTER: ^[[BODY_REST]]:
  // AFTER-NEXT: cir.load
  // AFTER-NEXT: cir.call @_Z3usei
  // AFTER-NEXT: cir.br ^[[GOTO_COND:.*]]{{$}}

  // AFTER: ^[[GOTO_COND]]:
  // AFTER-NEXT: cir.br ^[[COND]]{{$}}

  // AFTER: ^[[END]]:
  // Note: There is a dead-branch here happening too, omitted for brevity.
  // AFTER: cir.return
}

// BOTH-LABEL: define {{.*}} @_Z20continue_in_do_whilei(
// BOTH: br {{.*}}!llvm.loop ![[L8_1:[0-9]+]]


// CIR-LABEL: cir.func {{.*}} @_Z7pragmasi
void pragmas(int n) {
#pragma clang loop unroll_count(4) vectorize(enable) interleave_count(2)
  for (int i = 0; i < n; ++i)
    use(i);
// BEFORE-NOOPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress vectorize_enable = true interleave_count = 2 unroll_count = 4>
// BEFORE-OPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress vectorize_enable = true interleave_count = 2 unroll_count = 4 code_align = 32>
// AFTER: cir.br ^{{.*}} loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress vectorize_enable = true interleave_count = 2 unroll_count = 4>
#pragma nounroll
  while (n)
    --n;
// BEFORE-NOOPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress unroll = disable>
// BEFORE-OPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress unroll = disable code_align = 32>
// AFTER: cir.br ^{{.*}} loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress unroll = disable>
#pragma unroll
  do {
    --n;
  } while (n > 0);
// BEFORE-NOOPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress unroll = enable>
// BEFORE-OPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress unroll = enable code_align = 32>
// AFTER: cir.brcond %{{.*}} ^{{.*}}, ^{{.*}} loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress unroll = enable>
#pragma unroll 8
  for (int i = 0; i < n; ++i)
    use(i);
// BEFORE-NOOPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress unroll_count = 8>
// BEFORE-OPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress unroll_count = 8 code_align = 32>
// AFTER: cir.br ^{{.*}} loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress unroll_count = 8>
#pragma clang loop unroll(full)
  for (int i = 0; i < 4; ++i)
    use(i);
// BEFORE-NOOPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress unroll = full>
// BEFORE-OPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress unroll = full code_align = 32>
// AFTER: cir.br ^{{.*}} loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress unroll = full>
#pragma clang loop vectorize(disable) interleave(disable)
  for (int i = 0; i < n; ++i)
    use(i);
// BEFORE-NOOPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress vectorize_width = 1 vectorize_scalable = false interleave_count = 1>
// BEFORE-OPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress vectorize_width = 1 vectorize_scalable = false interleave_count = 1 unroll = disable code_align = 32>
// AFTER: cir.br ^{{.*}} loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress vectorize_width = 1 vectorize_scalable = false interleave_count = 1>
#pragma clang loop vectorize_width(8)
  for (int x : arr)
    use(x);
// BEFORE-NOOPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < vectorize_width = 8 vectorize_scalable = false>
// BEFORE-OPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < vectorize_width = 8 vectorize_scalable = false unroll = disable code_align = 32>
// AFTER: cir.br ^{{.*}} loop_id distinct{{\[[0-9]+\]}}<> loop_hints < vectorize_width = 8 vectorize_scalable = false>
#pragma clang loop vectorize_width(4, scalable)
  for (int i = 0; i < n; ++i)
    use(i);
// BEFORE-NOOPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress vectorize_width = 4 vectorize_scalable = true>
// BEFORE-OPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress vectorize_width = 4 vectorize_scalable = true unroll = disable code_align = 32>
// AFTER: cir.br ^{{.*}} loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress vectorize_width = 4 vectorize_scalable = true>
#pragma clang loop vectorize_width(4, fixed)
  for (int i = 0; i < n; ++i)
    use(i);
// BEFORE-NOOPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress vectorize_width = 4 vectorize_scalable = false>
// BEFORE-OPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress vectorize_width = 4 vectorize_scalable = false unroll = disable code_align = 32>
// AFTER: cir.br ^{{.*}} loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress vectorize_width = 4 vectorize_scalable = false>
#pragma clang loop vectorize(assume_safety)
  for (int i = 0; i < n; ++i)
    use(i);
// BEFORE-NOOPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress vectorize_enable = true parallel>
// BEFORE-OPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress vectorize_enable = true unroll = disable parallel code_align = 32>
// AFTER: cir.br ^{{.*}} loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress vectorize_enable = true parallel>
#pragma clang loop vectorize_predicate(enable)
  for (int i = 0; i < n; ++i)
    use(i);
// BEFORE-NOOPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress vectorize_predicate = true>
// BEFORE-OPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress vectorize_predicate = true unroll = disable code_align = 32>
// AFTER: cir.br ^{{.*}} loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress vectorize_predicate = true>
#pragma clang loop vectorize_predicate(disable)
  for (int i = 0; i < n; ++i)
    use(i);
// BEFORE-NOOPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress vectorize_predicate = false>
// BEFORE-OPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress vectorize_predicate = false unroll = disable code_align = 32>
// AFTER: cir.br ^{{.*}} loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress vectorize_predicate = false>
#pragma clang loop distribute(enable)
  for (int i = 0; i < n; ++i)
    use(i);
// BEFORE-NOOPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress distribute = true>
// BEFORE-OPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress unroll = disable distribute = true code_align = 32>
// AFTER: cir.br ^{{.*}} loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress distribute = true>
#pragma clang loop distribute(disable)
  for (int i = 0; i < n; ++i)
    use(i);
// BEFORE-NOOPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress distribute = false>
// BEFORE-OPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress unroll = disable distribute = false code_align = 32>
// AFTER: cir.br ^{{.*}} loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress distribute = false>
#pragma unroll_and_jam
  for (int i = 0; i < n; ++i)
    use(i);
// BEFORE-NOOPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress unroll_and_jam = enable>
// BEFORE-OPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress unroll = disable unroll_and_jam = enable code_align = 32>
// AFTER: cir.br ^{{.*}} loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress unroll_and_jam = enable>
#pragma nounroll_and_jam
  for (int i = 0; i < n; ++i)
    use(i);
// BEFORE-NOOPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress unroll_and_jam = disable>
// BEFORE-OPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress unroll = disable unroll_and_jam = disable code_align = 32>
// AFTER: cir.br ^{{.*}} loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress unroll_and_jam = disable>
#pragma unroll_and_jam(4)
  for (int i = 0; i < n; ++i)
    use(i);
// BEFORE-NOOPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress unroll_and_jam_count = 4>
// BEFORE-OPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress unroll = disable unroll_and_jam_count = 4 code_align = 32>
// AFTER: cir.br ^{{.*}} loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress unroll_and_jam_count = 4>
#pragma clang loop pipeline(disable)
  for (int i = 0; i < n; ++i)
    use(i);
// BEFORE-NOOPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress pipeline_disabled>
// BEFORE-OPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress unroll = disable pipeline_disabled code_align = 32>
// AFTER: cir.br ^{{.*}} loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress pipeline_disabled>
#pragma clang loop pipeline_initiation_interval(3)
  for (int i = 0; i < n; ++i)
    use(i);
// BEFORE-NOOPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress pipeline_initiation_interval = 3>
// BEFORE-OPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress unroll = disable pipeline_initiation_interval = 3 code_align = 32>
// AFTER: cir.br ^{{.*}} loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress pipeline_initiation_interval = 3>
#pragma clang loop licm(disable)
  for (int i = 0; i < n; ++i)
    use(i);
// BEFORE-NOOPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress licm_disabled>
// BEFORE-OPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress unroll = disable licm_disabled code_align = 32>
// AFTER: cir.br ^{{.*}} loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress licm_disabled>
  [[clang::code_align(16)]]
  for (int i = 0; i < n; ++i)
    use(i);
// BEFORE-NOOPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress code_align = 16>
// BEFORE-OPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress unroll = disable code_align = 16>
// AFTER: cir.br ^{{.*}} loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress code_align = 16>
}

// BOTH-LABEL: define {{.*}} @_Z7pragmasi(
// BOTH: br {{.*}}!llvm.loop ![[L9_1:[0-9]+]]
// BOTH: br {{.*}}!llvm.loop ![[L9_2:[0-9]+]]
// BOTH: br {{.*}}!llvm.loop ![[L9_3:[0-9]+]]
// BOTH: br {{.*}}!llvm.loop ![[L9_4:[0-9]+]]
// BOTH: br {{.*}}!llvm.loop ![[L9_5:[0-9]+]]
// BOTH: br {{.*}}!llvm.loop ![[L9_6:[0-9]+]]
// BOTH: br {{.*}}!llvm.loop ![[L9_7:[0-9]+]]
// BOTH: br {{.*}}!llvm.loop ![[L9_8:[0-9]+]]
// BOTH: br {{.*}}!llvm.loop ![[L9_9:[0-9]+]]
// BOTH: br {{.*}}!llvm.loop ![[L9_10:[0-9]+]]
// BOTH: br {{.*}}!llvm.loop ![[L9_11:[0-9]+]]
// BOTH: br {{.*}}!llvm.loop ![[L9_12:[0-9]+]]
// BOTH: br {{.*}}!llvm.loop ![[L9_13:[0-9]+]]
// BOTH: br {{.*}}!llvm.loop ![[L9_14:[0-9]+]]
// BOTH: br {{.*}}!llvm.loop ![[L9_15:[0-9]+]]
// BOTH: br {{.*}}!llvm.loop ![[L9_16:[0-9]+]]
// BOTH: br {{.*}}!llvm.loop ![[L9_17:[0-9]+]]
// BOTH: br {{.*}}!llvm.loop ![[L9_18:[0-9]+]]
// BOTH: br {{.*}}!llvm.loop ![[L9_19:[0-9]+]]
// BOTH: br {{.*}}!llvm.loop ![[L9_20:[0-9]+]]
// BOTH: br {{.*}}!llvm.loop ![[L9_21:[0-9]+]]

// CIR-LABEL: cir.func {{.*}} @_Z18inner_jam_no_hintsi
void inner_jam_no_hints(int n) {
#pragma unroll_and_jam(2)
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      use(j);
  // BEFORE-NOOPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints <>
  // BEFORE-NOOPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress unroll_and_jam_count = 2>
  // BEFORE-OPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < unroll = disable>
  // BEFORE-OPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress unroll = disable unroll_and_jam_count = 2 code_align = 32>
  // AFTER: cir.br ^{{.*}} loop_id distinct{{\[[0-9]+\]}}<> loop_hints <>
  // AFTER: cir.br ^{{.*}} loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress unroll_and_jam_count = 2>
}

// BOTH-LABEL: define {{.*}} @_Z18inner_jam_no_hintsi(
// BOTH: br {{.*}}!llvm.loop ![[L10_1:[0-9]+]]
// BOTH: br {{.*}}!llvm.loop ![[L10_2:[0-9]+]]

// CIR-LABEL: cir.func {{.*}} @_Z16inner_jam_unrolli
void inner_jam_unroll(int n) {
#pragma unroll_and_jam(2)
  for (int i = 0; i < n; ++i)
#pragma unroll 4
    for (int j = 0; j < n; ++j)
      use(j);
  // BEFORE-NOOPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints <>
  // BEFORE-NOOPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress unroll_and_jam_count = 2 unroll_and_jam_inner = #cir.loop_hint< unroll_count = 4>>
  // BEFORE-OPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints <>
  // BEFORE-OPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress unroll = disable unroll_and_jam_count = 2 code_align = 32 unroll_and_jam_inner = #cir.loop_hint< unroll_count = 4>>
  // AFTER: cir.br ^{{.*}} loop_id distinct{{\[[0-9]+\]}}<> loop_hints <>
  // AFTER: cir.br ^{{.*}} loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress unroll_and_jam_count = 2 unroll_and_jam_inner = #cir.loop_hint< unroll_count = 4>>
}

// BOTH-LABEL: define {{.*}} @_Z16inner_jam_unrolli(
// BOTH: br {{.*}}!llvm.loop ![[L11_1:[0-9]+]]
// BOTH: br {{.*}}!llvm.loop ![[L11_2:[0-9]+]]

// CIR-LABEL: cir.func {{.*}} @_Z20inner_jam_vectorizedi
void inner_jam_vectorized(int n) {
#pragma unroll_and_jam(2)
  for (int i = 0; i < n; ++i)
#pragma clang loop vectorize(enable) unroll_count(4) pipeline_initiation_interval(3)
    for (int j = 0; j < n; ++j)
      use(j);
  // BEFORE-NOOPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < vectorize_enable = true>
  // BEFORE-NOOPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress unroll_and_jam_count = 2 unroll_and_jam_inner = #cir.loop_hint< unroll_count = 4 pipeline_initiation_interval = 3 vectorized>>
  // BEFORE-OPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < vectorize_enable = true>
  // BEFORE-OPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress unroll = disable unroll_and_jam_count = 2 code_align = 32 unroll_and_jam_inner = #cir.loop_hint< unroll_count = 4 pipeline_initiation_interval = 3 vectorized>>
  // AFTER: cir.br ^{{.*}} loop_id distinct{{\[[0-9]+\]}}<> loop_hints < vectorize_enable = true>
  // AFTER: cir.br ^{{.*}} loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress unroll_and_jam_count = 2 unroll_and_jam_inner = #cir.loop_hint< unroll_count = 4 pipeline_initiation_interval = 3 vectorized>>
}

// BOTH-LABEL: define {{.*}} @_Z20inner_jam_vectorizedi(
// BOTH: br {{.*}}!llvm.loop ![[L12_1:[0-9]+]]
// BOTH: br {{.*}}!llvm.loop ![[L12_2:[0-9]+]]

// CIR-LABEL: cir.func {{.*}} @_Z26inner_jam_first_inner_onlyi
void inner_jam_first_inner_only(int n) {
#pragma unroll_and_jam(2)
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j)
      use(j);
#pragma unroll 8
    for (int j = 0; j < n; ++j)
      use(j);
#pragma unroll 2
    for (int j = 0; j < n; ++j)
      use(j);
  }
  // BEFORE-NOOPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints <>
  // BEFORE-NOOPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints <>
  // BEFORE-NOOPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints <>
  // BEFORE-NOOPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress unroll_and_jam_count = 2 unroll_and_jam_inner = #cir.loop_hint< unroll_count = 8>>
  // BEFORE-OPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < unroll = disable>
  // BEFORE-OPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints <>
  // BEFORE-OPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints <>
  // BEFORE-OPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress unroll = disable unroll_and_jam_count = 2 code_align = 32 unroll_and_jam_inner = #cir.loop_hint< unroll_count = 8>>
  // AFTER: cir.br ^{{.*}} loop_id distinct{{\[[0-9]+\]}}<> loop_hints <>
  // AFTER: cir.br ^{{.*}} loop_id distinct{{\[[0-9]+\]}}<> loop_hints <>
  // AFTER: cir.br ^{{.*}} loop_id distinct{{\[[0-9]+\]}}<> loop_hints <>
  // AFTER: cir.br ^{{.*}} loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress unroll_and_jam_count = 2 unroll_and_jam_inner = #cir.loop_hint< unroll_count = 8>>
}

// BOTH-LABEL: define {{.*}} @_Z26inner_jam_first_inner_onlyi(
// BOTH: br {{.*}}!llvm.loop ![[L13_1:[0-9]+]]
// BOTH: br {{.*}}!llvm.loop ![[L13_2:[0-9]+]]
// BOTH: br {{.*}}!llvm.loop ![[L13_3:[0-9]+]]
// BOTH: br {{.*}}!llvm.loop ![[L13_4:[0-9]+]]

// CIR-LABEL: cir.func {{.*}} @_Z18inner_jam_disabledi
void inner_jam_disabled(int n) {
#pragma nounroll_and_jam
  for (int i = 0; i < n; ++i)
#pragma unroll 4
    for (int j = 0; j < n; ++j)
      use(j);
  // BEFORE-NOOPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints <>
  // BEFORE-NOOPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress unroll_and_jam = disable unroll_and_jam_inner = #cir.loop_hint< unroll_count = 4>>
  // BEFORE-OPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints <>
  // BEFORE-OPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress unroll = disable unroll_and_jam = disable code_align = 32 unroll_and_jam_inner = #cir.loop_hint< unroll_count = 4>>
  // AFTER: cir.br ^{{.*}} loop_id distinct{{\[[0-9]+\]}}<> loop_hints <>
  // AFTER: cir.br ^{{.*}} loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress unroll_and_jam = disable unroll_and_jam_inner = #cir.loop_hint< unroll_count = 4>>
}

// BOTH-LABEL: define {{.*}} @_Z18inner_jam_disabledi(
// BOTH: br {{.*}}!llvm.loop ![[L14_1:[0-9]+]]
// BOTH: br {{.*}}!llvm.loop ![[L14_2:[0-9]+]]

// CIR-LABEL: cir.func {{.*}} @_Z20inner_jam_grandchildi
void inner_jam_grandchild(int n) {
#pragma unroll_and_jam(2)
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
#pragma unroll 4
      for (int k = 0; k < n; ++k)
        use(k);
  // BEFORE-NOOPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress unroll_count = 4>
  // BEFORE-NOOPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints <>
  // BEFORE-NOOPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress unroll_and_jam_count = 2>
  // BEFORE-OPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress unroll_count = 4 code_align = 32>
  // BEFORE-OPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < unroll = disable>
  // BEFORE-OPT: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress unroll = disable unroll_and_jam_count = 2 code_align = 32>
  // AFTER: cir.br ^{{.*}} loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress unroll_count = 4>
  // AFTER: cir.br ^{{.*}} loop_id distinct{{\[[0-9]+\]}}<> loop_hints <>
  // AFTER: cir.br ^{{.*}} loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress unroll_and_jam_count = 2>
}

// BOTH-LABEL: define {{.*}} @_Z20inner_jam_grandchildi(
// BOTH: br {{.*}}!llvm.loop ![[L15_1:[0-9]+]]
// BOTH: br {{.*}}!llvm.loop ![[L15_2:[0-9]+]]
// BOTH: br {{.*}}!llvm.loop ![[L15_3:[0-9]+]]

// The metadata of the loops above. Each loop has its own node, and the order of
// the properties in a node differs between CIR and classic codegen.
//
// TODO(cir): The lowering to the LLVM dialect does not do all of what classic
// codegen does yet:
//  - `parallel` needs access groups on the memory operations of the loop, so
//    there is no `llvm.loop.parallel_accesses`.
//  - MLIR emits `isvectorized` with an i32 value, like the vectorizer does,
//    where classic codegen emits a unit node. LLVM accepts both.

// LLVM: ![[L1_1]] = distinct !{![[L1_1]], ![[MUSTPROGRESS:[0-9]+]]}
// LLVM: ![[MUSTPROGRESS]] = !{!"llvm.loop.mustprogress"}
// LLVM: ![[L2_1]] = distinct !{![[L2_1]], ![[MUSTPROGRESS]]}
// LLVM: ![[L3_1]] = distinct !{![[L3_1]], ![[MUSTPROGRESS]]}
// LLVM: ![[L6_1]] = distinct !{![[L6_1]], ![[MUSTPROGRESS]]}
// LLVM: ![[L7_2]] = distinct !{![[L7_2]], ![[MUSTPROGRESS]]}
// LLVM: ![[L8_1]] = distinct !{![[L8_1]], ![[MUSTPROGRESS]]}
// LLVM: ![[L9_1]] = distinct !{![[L9_1]], ![[MUSTPROGRESS]], ![[VECTORIZE_ENABLE:[0-9]+]], ![[VECTORIZE_FOLLOWUP_ALL:[0-9]+]], ![[INTERLEAVE_COUNT_2:[0-9]+]]}
// LLVM: ![[VECTORIZE_ENABLE]] = !{!"llvm.loop.vectorize.enable"}
// LLVM: ![[VECTORIZE_FOLLOWUP_ALL]] = !{!"llvm.loop.vectorize.followup_all", ![[MUSTPROGRESS]], ![[ISVECTORIZED_1:[0-9]+]], ![[UNROLL_COUNT_4:[0-9]+]]}
// LLVM: ![[ISVECTORIZED_1]] = !{!"llvm.loop.isvectorized", i32 1}
// LLVM: ![[UNROLL_COUNT_4]] = !{!"llvm.loop.unroll.count", i32 4}
// LLVM: ![[INTERLEAVE_COUNT_2]] = !{!"llvm.loop.interleave.count", i32 2}
// LLVM: ![[L9_2]] = distinct !{![[L9_2]], ![[MUSTPROGRESS]], ![[UNROLL_DISABLE:[0-9]+]]}
// LLVM: ![[UNROLL_DISABLE]] = !{!"llvm.loop.unroll.disable"}
// LLVM: ![[L9_3]] = distinct !{![[L9_3]], ![[MUSTPROGRESS]], ![[UNROLL_ENABLE:[0-9]+]]}
// LLVM: ![[UNROLL_ENABLE]] = !{!"llvm.loop.unroll.enable"}
// LLVM: ![[L9_4]] = distinct !{![[L9_4]], ![[MUSTPROGRESS]], ![[UNROLL_COUNT_8:[0-9]+]]}
// LLVM: ![[UNROLL_COUNT_8]] = !{!"llvm.loop.unroll.count", i32 8}
// LLVM: ![[L9_5]] = distinct !{![[L9_5]], ![[MUSTPROGRESS]], ![[UNROLL_FULL:[0-9]+]]}
// LLVM: ![[UNROLL_FULL]] = !{!"llvm.loop.unroll.full"}
// LLVM: ![[L9_6]] = distinct !{![[L9_6]], ![[MUSTPROGRESS]], ![[VECTORIZE_SCALABLE_DISABLE:[0-9]+]], ![[VECTORIZE_WIDTH_1:[0-9]+]], ![[INTERLEAVE_COUNT_1:[0-9]+]]}
// LLVM: ![[VECTORIZE_SCALABLE_DISABLE]] = !{!"llvm.loop.vectorize.scalable.disable"}
// LLVM: ![[VECTORIZE_WIDTH_1]] = !{!"llvm.loop.vectorize.width", i32 1}
// LLVM: ![[INTERLEAVE_COUNT_1]] = !{!"llvm.loop.interleave.count", i32 1}
// LLVM: ![[L9_7]] = distinct !{![[L9_7]], ![[VECTORIZE_ENABLE]], ![[VECTORIZE_SCALABLE_DISABLE]], ![[VECTORIZE_WIDTH_8:[0-9]+]]}
// LLVM: ![[VECTORIZE_WIDTH_8]] = !{!"llvm.loop.vectorize.width", i32 8}
// LLVM: ![[L9_8]] = distinct !{![[L9_8]], ![[MUSTPROGRESS]], ![[VECTORIZE_ENABLE]], ![[VECTORIZE_SCALABLE_ENABLE:[0-9]+]], ![[VECTORIZE_WIDTH_4:[0-9]+]]}
// LLVM: ![[VECTORIZE_SCALABLE_ENABLE]] = !{!"llvm.loop.vectorize.scalable.enable"}
// LLVM: ![[VECTORIZE_WIDTH_4]] = !{!"llvm.loop.vectorize.width", i32 4}
// LLVM: ![[L9_9]] = distinct !{![[L9_9]], ![[MUSTPROGRESS]], ![[VECTORIZE_ENABLE]], ![[VECTORIZE_SCALABLE_DISABLE]], ![[VECTORIZE_WIDTH_4]]}
// LLVM: ![[L9_10]] = distinct !{![[L9_10]], ![[MUSTPROGRESS]], ![[VECTORIZE_ENABLE]]}
// LLVM: ![[L9_11]] = distinct !{![[L9_11]], ![[MUSTPROGRESS]], ![[VECTORIZE_ENABLE]], ![[VECTORIZE_PREDICATE_ENABLE:[0-9]+]]}
// LLVM: ![[VECTORIZE_PREDICATE_ENABLE]] = !{!"llvm.loop.vectorize.predicate.enable"}
// LLVM: ![[L9_12]] = distinct !{![[L9_12]], ![[MUSTPROGRESS]], ![[VECTORIZE_PREDICATE_DISABLE:[0-9]+]]}
// LLVM: ![[VECTORIZE_PREDICATE_DISABLE]] = !{!"llvm.loop.vectorize.predicate.disable"}
// LLVM: ![[L9_13]] = distinct !{![[L9_13]], ![[MUSTPROGRESS]], ![[DISTRIBUTE_ENABLE:[0-9]+]]}
// LLVM: ![[DISTRIBUTE_ENABLE]] = !{!"llvm.loop.distribute.enable"}
// LLVM: ![[L9_14]] = distinct !{![[L9_14]], ![[MUSTPROGRESS]], ![[DISTRIBUTE_DISABLE:[0-9]+]]}
// LLVM: ![[DISTRIBUTE_DISABLE]] = !{!"llvm.loop.distribute.disable"}
// LLVM: ![[L9_15]] = distinct !{![[L9_15]], ![[MUSTPROGRESS]], ![[UNROLL_AND_JAM_ENABLE:[0-9]+]]}
// LLVM: ![[UNROLL_AND_JAM_ENABLE]] = !{!"llvm.loop.unroll_and_jam.enable"}
// LLVM: ![[L9_16]] = distinct !{![[L9_16]], ![[MUSTPROGRESS]], ![[UNROLL_AND_JAM_DISABLE:[0-9]+]]}
// LLVM: ![[UNROLL_AND_JAM_DISABLE]] = !{!"llvm.loop.unroll_and_jam.disable"}
// LLVM: ![[L9_17]] = distinct !{![[L9_17]], ![[MUSTPROGRESS]], ![[UNROLL_AND_JAM_COUNT_4:[0-9]+]]}
// LLVM: ![[UNROLL_AND_JAM_COUNT_4]] = !{!"llvm.loop.unroll_and_jam.count", i32 4}
// LLVM: ![[L9_18]] = distinct !{![[L9_18]], ![[MUSTPROGRESS]], ![[PIPELINE_DISABLE_TRUE:[0-9]+]]}
// LLVM: ![[PIPELINE_DISABLE_TRUE]] = !{!"llvm.loop.pipeline.disable", i1 true}
// LLVM: ![[L9_19]] = distinct !{![[L9_19]], ![[MUSTPROGRESS]], ![[PIPELINE_INITIATIONINTERVAL_3:[0-9]+]]}
// LLVM: ![[PIPELINE_INITIATIONINTERVAL_3]] = !{!"llvm.loop.pipeline.initiationinterval", i32 3}
// LLVM: ![[L9_20]] = distinct !{![[L9_20]], ![[MUSTPROGRESS]], ![[LICM_DISABLE:[0-9]+]]}
// LLVM: ![[LICM_DISABLE]] = !{!"llvm.licm.disable"}
// LLVM: ![[L9_21]] = distinct !{![[L9_21]], ![[MUSTPROGRESS]], ![[ALIGN_16:[0-9]+]]}
// LLVM: ![[ALIGN_16]] = !{!"llvm.loop.align", i32 16}
// LLVM: ![[L10_1]] = distinct !{![[L10_1]]}
// LLVM: ![[L10_2]] = distinct !{![[L10_2]], ![[MUSTPROGRESS]], ![[UNROLL_AND_JAM_COUNT_2:[0-9]+]]}
// LLVM: ![[UNROLL_AND_JAM_COUNT_2]] = !{!"llvm.loop.unroll_and_jam.count", i32 2}
// LLVM: ![[L11_1]] = distinct !{![[L11_1]]}
// LLVM: ![[L11_2]] = distinct !{![[L11_2]], ![[MUSTPROGRESS]], ![[UNROLL_AND_JAM_COUNT_2]], ![[UNROLL_AND_JAM_FOLLOWUP_INNER:[0-9]+]]}
// LLVM: ![[UNROLL_AND_JAM_FOLLOWUP_INNER]] = !{!"llvm.loop.unroll_and_jam.followup_inner", ![[UNROLL_COUNT_4]]}
// LLVM: ![[L12_1]] = distinct !{![[L12_1]], ![[VECTORIZE_ENABLE]]}
// LLVM: ![[L12_2]] = distinct !{![[L12_2]], ![[MUSTPROGRESS]], ![[UNROLL_AND_JAM_COUNT_2]], ![[UNROLL_AND_JAM_FOLLOWUP_INNER_2:[0-9]+]]}
// LLVM: ![[UNROLL_AND_JAM_FOLLOWUP_INNER_2]] = !{!"llvm.loop.unroll_and_jam.followup_inner", ![[ISVECTORIZED_1]], ![[UNROLL_COUNT_4]], ![[UNROLL_FOLLOWUP_ALL:[0-9]+]]}
// LLVM: ![[UNROLL_FOLLOWUP_ALL]] = !{!"llvm.loop.unroll.followup_all", ![[ISVECTORIZED_1]], ![[UNROLL_DISABLE]], ![[PIPELINE_INITIATIONINTERVAL_3]]}
// LLVM: ![[L13_1]] = distinct !{![[L13_1]]}
// LLVM: ![[L13_2]] = distinct !{![[L13_2]]}
// LLVM: ![[L13_3]] = distinct !{![[L13_3]]}
// LLVM: ![[L13_4]] = distinct !{![[L13_4]], ![[MUSTPROGRESS]], ![[UNROLL_AND_JAM_COUNT_2]], ![[UNROLL_AND_JAM_FOLLOWUP_INNER_3:[0-9]+]]}
// LLVM: ![[UNROLL_AND_JAM_FOLLOWUP_INNER_3]] = !{!"llvm.loop.unroll_and_jam.followup_inner", ![[UNROLL_COUNT_8]]}
// LLVM: ![[L14_1]] = distinct !{![[L14_1]]}
// LLVM: ![[L14_2]] = distinct !{![[L14_2]], ![[MUSTPROGRESS]], ![[UNROLL_AND_JAM_DISABLE]]}
// LLVM: ![[L15_1]] = distinct !{![[L15_1]], ![[MUSTPROGRESS]], ![[UNROLL_COUNT_4]]}
// LLVM: ![[L15_2]] = distinct !{![[L15_2]]}
// LLVM: ![[L15_3]] = distinct !{![[L15_3]], ![[MUSTPROGRESS]], ![[UNROLL_AND_JAM_COUNT_2]]}

// OGCG: ![[L1_1]] = distinct !{![[L1_1]], ![[MUSTPROGRESS:[0-9]+]]}
// OGCG: ![[MUSTPROGRESS]] = !{!"llvm.loop.mustprogress"}
// OGCG: ![[L2_1]] = distinct !{![[L2_1]], ![[MUSTPROGRESS]]}
// OGCG: ![[L3_1]] = distinct !{![[L3_1]], ![[MUSTPROGRESS]]}
// OGCG: ![[L6_1]] = distinct !{![[L6_1]], ![[MUSTPROGRESS]]}
// OGCG: ![[L7_2]] = distinct !{![[L7_2]], ![[MUSTPROGRESS]]}
// OGCG: ![[L8_1]] = distinct !{![[L8_1]], ![[MUSTPROGRESS]]}
// OGCG: ![[L9_1]] = distinct !{![[L9_1]], ![[MUSTPROGRESS]], ![[INTERLEAVE_COUNT_2:[0-9]+]], ![[VECTORIZE_ENABLE:[0-9]+]], ![[VECTORIZE_FOLLOWUP_ALL:[0-9]+]]}
// OGCG: ![[INTERLEAVE_COUNT_2]] = !{!"llvm.loop.interleave.count", i32 2}
// OGCG: ![[VECTORIZE_ENABLE]] = !{!"llvm.loop.vectorize.enable"}
// OGCG: ![[VECTORIZE_FOLLOWUP_ALL]] = !{!"llvm.loop.vectorize.followup_all", ![[MUSTPROGRESS]], ![[ISVECTORIZED:[0-9]+]], ![[UNROLL_COUNT_4:[0-9]+]]}
// OGCG: ![[ISVECTORIZED]] = !{!"llvm.loop.isvectorized"}
// OGCG: ![[UNROLL_COUNT_4]] = !{!"llvm.loop.unroll.count", i32 4}
// OGCG: ![[L9_2]] = distinct !{![[L9_2]], ![[MUSTPROGRESS]], ![[UNROLL_DISABLE:[0-9]+]]}
// OGCG: ![[UNROLL_DISABLE]] = !{!"llvm.loop.unroll.disable"}
// OGCG: ![[L9_3]] = distinct !{![[L9_3]], ![[MUSTPROGRESS]], ![[UNROLL_ENABLE:[0-9]+]]}
// OGCG: ![[UNROLL_ENABLE]] = !{!"llvm.loop.unroll.enable"}
// OGCG: ![[L9_4]] = distinct !{![[L9_4]], ![[MUSTPROGRESS]], ![[UNROLL_COUNT_8:[0-9]+]]}
// OGCG: ![[UNROLL_COUNT_8]] = !{!"llvm.loop.unroll.count", i32 8}
// OGCG: ![[L9_5]] = distinct !{![[L9_5]], ![[MUSTPROGRESS]], ![[UNROLL_FULL:[0-9]+]]}
// OGCG: ![[UNROLL_FULL]] = !{!"llvm.loop.unroll.full"}
// OGCG: ![[L9_6]] = distinct !{![[L9_6]], ![[MUSTPROGRESS]], ![[VECTORIZE_WIDTH_1:[0-9]+]], ![[VECTORIZE_SCALABLE_DISABLE:[0-9]+]], ![[INTERLEAVE_COUNT_1:[0-9]+]]}
// OGCG: ![[VECTORIZE_WIDTH_1]] = !{!"llvm.loop.vectorize.width", i32 1}
// OGCG: ![[VECTORIZE_SCALABLE_DISABLE]] = !{!"llvm.loop.vectorize.scalable.disable"}
// OGCG: ![[INTERLEAVE_COUNT_1]] = !{!"llvm.loop.interleave.count", i32 1}
// OGCG: ![[L9_7]] = distinct !{![[L9_7]], ![[VECTORIZE_WIDTH_8:[0-9]+]], ![[VECTORIZE_SCALABLE_DISABLE]], ![[VECTORIZE_ENABLE]]}
// OGCG: ![[VECTORIZE_WIDTH_8]] = !{!"llvm.loop.vectorize.width", i32 8}
// OGCG: ![[L9_8]] = distinct !{![[L9_8]], ![[MUSTPROGRESS]], ![[VECTORIZE_WIDTH_4:[0-9]+]], ![[VECTORIZE_SCALABLE_ENABLE:[0-9]+]], ![[VECTORIZE_ENABLE]]}
// OGCG: ![[VECTORIZE_WIDTH_4]] = !{!"llvm.loop.vectorize.width", i32 4}
// OGCG: ![[VECTORIZE_SCALABLE_ENABLE]] = !{!"llvm.loop.vectorize.scalable.enable"}
// OGCG: ![[L9_9]] = distinct !{![[L9_9]], ![[MUSTPROGRESS]], ![[VECTORIZE_WIDTH_4]], ![[VECTORIZE_SCALABLE_DISABLE]], ![[VECTORIZE_ENABLE]]}
// OGCG: ![[NODE:[0-9]+]] = distinct !{}
// OGCG: ![[L9_10]] = distinct !{![[L9_10]], ![[MUSTPROGRESS]], ![[PARALLEL_ACCESSES:[0-9]+]], ![[VECTORIZE_ENABLE]]}
// OGCG: ![[PARALLEL_ACCESSES]] = !{!"llvm.loop.parallel_accesses", ![[NODE]]}
// OGCG: ![[L9_11]] = distinct !{![[L9_11]], ![[MUSTPROGRESS]], ![[VECTORIZE_PREDICATE_ENABLE:[0-9]+]], ![[VECTORIZE_ENABLE]]}
// OGCG: ![[VECTORIZE_PREDICATE_ENABLE]] = !{!"llvm.loop.vectorize.predicate.enable"}
// OGCG: ![[L9_12]] = distinct !{![[L9_12]], ![[MUSTPROGRESS]], ![[VECTORIZE_PREDICATE_DISABLE:[0-9]+]]}
// OGCG: ![[VECTORIZE_PREDICATE_DISABLE]] = !{!"llvm.loop.vectorize.predicate.disable"}
// OGCG: ![[L9_13]] = distinct !{![[L9_13]], ![[MUSTPROGRESS]], ![[DISTRIBUTE_ENABLE:[0-9]+]]}
// OGCG: ![[DISTRIBUTE_ENABLE]] = !{!"llvm.loop.distribute.enable"}
// OGCG: ![[L9_14]] = distinct !{![[L9_14]], ![[MUSTPROGRESS]], ![[DISTRIBUTE_DISABLE:[0-9]+]]}
// OGCG: ![[DISTRIBUTE_DISABLE]] = !{!"llvm.loop.distribute.disable"}
// OGCG: ![[L9_15]] = distinct !{![[L9_15]], ![[MUSTPROGRESS]], ![[UNROLL_AND_JAM_ENABLE:[0-9]+]]}
// OGCG: ![[UNROLL_AND_JAM_ENABLE]] = !{!"llvm.loop.unroll_and_jam.enable"}
// OGCG: ![[L9_16]] = distinct !{![[L9_16]], ![[MUSTPROGRESS]], ![[UNROLL_AND_JAM_DISABLE:[0-9]+]]}
// OGCG: ![[UNROLL_AND_JAM_DISABLE]] = !{!"llvm.loop.unroll_and_jam.disable"}
// OGCG: ![[L9_17]] = distinct !{![[L9_17]], ![[MUSTPROGRESS]], ![[UNROLL_AND_JAM_COUNT_4:[0-9]+]]}
// OGCG: ![[UNROLL_AND_JAM_COUNT_4]] = !{!"llvm.loop.unroll_and_jam.count", i32 4}
// OGCG: ![[L9_18]] = distinct !{![[L9_18]], ![[MUSTPROGRESS]], ![[PIPELINE_DISABLE_TRUE:[0-9]+]]}
// OGCG: ![[PIPELINE_DISABLE_TRUE]] = !{!"llvm.loop.pipeline.disable", i1 true}
// OGCG: ![[L9_19]] = distinct !{![[L9_19]], ![[MUSTPROGRESS]], ![[PIPELINE_INITIATIONINTERVAL_3:[0-9]+]]}
// OGCG: ![[PIPELINE_INITIATIONINTERVAL_3]] = !{!"llvm.loop.pipeline.initiationinterval", i32 3}
// OGCG: ![[L9_20]] = distinct !{![[L9_20]], ![[MUSTPROGRESS]], ![[LICM_DISABLE:[0-9]+]]}
// OGCG: ![[LICM_DISABLE]] = !{!"llvm.licm.disable"}
// OGCG: ![[L9_21]] = distinct !{![[L9_21]], ![[MUSTPROGRESS]], ![[ALIGN_16:[0-9]+]]}
// OGCG: ![[ALIGN_16]] = !{!"llvm.loop.align", i32 16}
// OGCG: ![[L10_1]] = distinct !{![[L10_1]]}
// OGCG: ![[L10_2]] = distinct !{![[L10_2]], ![[MUSTPROGRESS]], ![[UNROLL_AND_JAM_COUNT_2:[0-9]+]]}
// OGCG: ![[UNROLL_AND_JAM_COUNT_2]] = !{!"llvm.loop.unroll_and_jam.count", i32 2}
// OGCG: ![[L11_1]] = distinct !{![[L11_1]]}
// OGCG: ![[L11_2]] = distinct !{![[L11_2]], ![[MUSTPROGRESS]], ![[UNROLL_AND_JAM_COUNT_2]], ![[UNROLL_AND_JAM_FOLLOWUP_INNER:[0-9]+]]}
// OGCG: ![[UNROLL_AND_JAM_FOLLOWUP_INNER]] = !{!"llvm.loop.unroll_and_jam.followup_inner", ![[UNROLL_COUNT_4]]}
// OGCG: ![[L12_1]] = distinct !{![[L12_1]], ![[VECTORIZE_ENABLE]]}
// OGCG: ![[L12_2]] = distinct !{![[L12_2]], ![[MUSTPROGRESS]], ![[UNROLL_AND_JAM_COUNT_2]], ![[UNROLL_AND_JAM_FOLLOWUP_INNER_2:[0-9]+]]}
// OGCG: ![[UNROLL_AND_JAM_FOLLOWUP_INNER_2]] = !{!"llvm.loop.unroll_and_jam.followup_inner", ![[ISVECTORIZED]], ![[UNROLL_COUNT_4]], ![[UNROLL_FOLLOWUP_ALL:[0-9]+]]}
// OGCG: ![[UNROLL_FOLLOWUP_ALL]] = !{!"llvm.loop.unroll.followup_all", ![[ISVECTORIZED]], ![[UNROLL_DISABLE]], ![[PIPELINE_INITIATIONINTERVAL_3]]}
// OGCG: ![[L13_1]] = distinct !{![[L13_1]]}
// OGCG: ![[L13_2]] = distinct !{![[L13_2]]}
// OGCG: ![[L13_3]] = distinct !{![[L13_3]]}
// OGCG: ![[L13_4]] = distinct !{![[L13_4]], ![[MUSTPROGRESS]], ![[UNROLL_AND_JAM_COUNT_2]], ![[UNROLL_AND_JAM_FOLLOWUP_INNER_3:[0-9]+]]}
// OGCG: ![[UNROLL_AND_JAM_FOLLOWUP_INNER_3]] = !{!"llvm.loop.unroll_and_jam.followup_inner", ![[UNROLL_COUNT_8]]}
// OGCG: ![[L14_1]] = distinct !{![[L14_1]]}
// OGCG: ![[L14_2]] = distinct !{![[L14_2]], ![[MUSTPROGRESS]], ![[UNROLL_AND_JAM_DISABLE]]}
// OGCG: ![[L15_1]] = distinct !{![[L15_1]], ![[MUSTPROGRESS]], ![[UNROLL_COUNT_4]]}
// OGCG: ![[L15_2]] = distinct !{![[L15_2]]}
// OGCG: ![[L15_3]] = distinct !{![[L15_3]], ![[MUSTPROGRESS]], ![[UNROLL_AND_JAM_COUNT_2]]}
