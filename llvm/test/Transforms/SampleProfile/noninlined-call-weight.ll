; A call that was inlined in the profiled binary (the profile has an inlined
; instance for it) but is not inlined by the sample loader used to get weight 0.
; When the call is the only weighted instruction of its block, the block and the
; edge into it become 0. -sample-profile-noninlined-call-weight selects:
;   zero   0;
;   none   no weight, so propagation infers the block;
;   head   the head samples estimate of the inlined instance;
;   hybrid (default) the minimum non-zero count of the callee's entry block in the
;          inlined instance, falling back to head samples when the callee is
;          only declared or no entry-block line has a non-zero count.
; The modes only differ when no other instruction of the caller block has a
; non-zero sample; otherwise that sample gives the block weight in every mode.
; @hot in the profile makes the hot count threshold (290) larger than every
; callsite total (at most 200), so the sample loader inlines none of them.
;
; @foo:      the call is the only weighted instruction of the then-block; its
;            own !prof is the then-block weight: none in zero (a 0 block gets
;            no call !prof), 4 in head and hybrid, 5 in none.
; @lookup:   the call is in the only taken exit of a loop ("found, return"),
;            like an MRO lookup. A 0 exit weight makes BFI scale the loop by
;            ~48x (951 vs 19.6).
; @pick:     the callee @baz starts with a loop: its first-line count (50) is
;            the trip count; the entry-block minimum (10) is the call count.
; @mixed:    the block also has an instruction with its own count (30); every
;            mode uses it, and the instance head (100) does not override it.
; @callext:  the callee @ext is only declared -> hybrid uses head (7).
; @callzero: the entry block of @quz has no non-zero count (one line is not in
;            the instance, the other is 0) -> head (7).
; @callmixz: the entry block of @qmz has counts {0, 10}; the 0 line is also its
;            first line, so head is 1 (a zero first line with samples gives 1).
;            hybrid skips the 0 and uses 10.
; @expzero:  the block also has an instruction whose count is an explicit 0; it
;            does not hide the call, so head and hybrid use the instance (12).
; @callnest: the entry block of the callee @nst starts with an instruction
;            inlined from @leaf; hybrid finds its count (6) in the nested
;            inlined instance and takes min(6, 8). head is the first line (9).
; In none mode a then-block that only has the call is inferred from the entry
; equivalence class weight (head samples + 1) minus else: 605 - 600 = 5 (@foo),
; 605 - 594 = 11 (@pick), 301 - 290/270/260 = 11/31/41 for @callext,
; @callzero and @callmixz, and 301 - 240 = 61 (@callnest). Their else counts
; differ so that their branch weights are distinct metadata nodes.
;
; Expected branch weights (then/found edge, else/next edge; every edge is +1):
;
; | mode   | foo     | lookup     | pick     | mixed    | callext  | callzero | callmixz | expzero  | callnest  |
; |--------|---------|------------|----------|----------|----------|----------|----------|----------|-----------|
; | zero   | {1,601} | {1,1901}   | {1,595}  | {31,391} | {1,291}  | {1,271}  | {1,261}  | {1,251}  | {1,241}   |
; | none   | {6,601} | {101,1901} | {12,595} | {31,391} | {12,291} | {32,271} | {42,261} | {1,251}  | {62,241}  |
; | head   | {5,601} | {101,1901} | {51,595} | {31,391} | {8,291}  | {8,271}  | {2,261}  | {13,251} | {10,241}  |
; | hybrid | {5,601} | {101,1901} | {11,595} | {31,391} | {8,291}  | {8,271}  | {11,261} | {13,251} | {7,241}   |
;
; Expected BFI (relative to entry): the @lookup loop block, and the then-block
; of the other functions. Only the @lookup loop is checked: the then-block
; frequency of an acyclic function follows from its branch weights.
;
; | mode   | lookup | pick      | mixed     | callext   | callzero  | callmixz  |
; |--------|--------|-----------|-----------|-----------|-----------|-----------|
; | zero   | 951.0  | 0.0016779 | 0.07346   | 0.0034247 | 0.0036765 | 0.0038168 |
; | none   | 19.6   | 0.019769  | 0.07346   | 0.039604  | 0.10561   | 0.13861   |
; | head   | 19.6   | 0.078947  | 0.07346   | 0.026756  | 0.028674  | 0.0076046 |
; | hybrid | 19.6   | 0.018152  | 0.07346   | 0.026756  | 0.028674  | 0.040441  |

; RUN: opt -S -passes=sample-profile \
; RUN:   -sample-profile-file=%S/Inputs/noninlined-call-weight.prof \
; RUN:   -sample-profile-noninlined-call-weight=zero \
; RUN:   < %s | FileCheck %s --check-prefix=ZERO
; RUN: opt -S -passes=sample-profile \
; RUN:   -sample-profile-file=%S/Inputs/noninlined-call-weight.prof \
; RUN:   -sample-profile-noninlined-call-weight=none \
; RUN:   < %s | FileCheck %s --check-prefix=NONE
; RUN: opt -S -passes=sample-profile \
; RUN:   -sample-profile-file=%S/Inputs/noninlined-call-weight.prof \
; RUN:   -sample-profile-noninlined-call-weight=head \
; RUN:   < %s | FileCheck %s --check-prefix=HEAD
; RUN: opt -S -passes=sample-profile \
; RUN:   -sample-profile-file=%S/Inputs/noninlined-call-weight.prof \
; RUN:   -sample-profile-noninlined-call-weight=hybrid \
; RUN:   < %s | FileCheck %s --check-prefix=HYBRID
; RUN: opt -S -passes=sample-profile \
; RUN:   -sample-profile-file=%S/Inputs/noninlined-call-weight.prof \
; RUN:   < %s | FileCheck %s --check-prefix=HYBRID
; CS and probe-based profiles are not changed by the option: head gives the
; same output as the default. The checks show that the profile is applied.
; RUN: opt < %s -passes=sample-profile -disable-sample-loader-inlining \
; RUN:   -sample-profile-file=%S/Inputs/noninlined-call-weight-cs.prof \
; RUN:   -sample-profile-noninlined-call-weight=zero -S -o %t.cs.zero
; RUN: opt < %s -passes=sample-profile -disable-sample-loader-inlining \
; RUN:   -sample-profile-file=%S/Inputs/noninlined-call-weight-cs.prof \
; RUN:   -sample-profile-noninlined-call-weight=head -S -o %t.cs.head
; RUN: diff %t.cs.zero %t.cs.head
; RUN: FileCheck %s --check-prefix=CS < %t.cs.head
; RUN: opt < %s -passes=pseudo-probe,sample-profile -disable-sample-loader-inlining \
; RUN:   -sample-profile-file=%S/Inputs/noninlined-call-weight-probe.prof \
; RUN:   -sample-profile-noninlined-call-weight=zero -S -o %t.probe.zero
; RUN: opt < %s -passes=pseudo-probe,sample-profile -disable-sample-loader-inlining \
; RUN:   -sample-profile-file=%S/Inputs/noninlined-call-weight-probe.prof \
; RUN:   -sample-profile-noninlined-call-weight=head -S -o %t.probe.head
; RUN: diff %t.probe.zero %t.probe.head
; RUN: FileCheck %s --check-prefix=PROBE < %t.probe.head
; RUN: opt -passes='sample-profile,function(print<block-freq>)' -disable-output \
; RUN:   -sample-profile-file=%S/Inputs/noninlined-call-weight.prof \
; RUN:   -sample-profile-noninlined-call-weight=zero \
; RUN:   < %s 2>&1 | FileCheck %s --check-prefix=ZERO-BFI
; RUN: opt -passes='sample-profile,function(print<block-freq>)' -disable-output \
; RUN:   -sample-profile-file=%S/Inputs/noninlined-call-weight.prof \
; RUN:   -sample-profile-noninlined-call-weight=none \
; RUN:   < %s 2>&1 | FileCheck %s --check-prefix=NONE-BFI
; RUN: opt -passes='sample-profile,function(print<block-freq>)' -disable-output \
; RUN:   -sample-profile-file=%S/Inputs/noninlined-call-weight.prof \
; RUN:   -sample-profile-noninlined-call-weight=head \
; RUN:   < %s 2>&1 | FileCheck %s --check-prefix=HEAD-BFI
; RUN: opt -passes='sample-profile,function(print<block-freq>)' -disable-output \
; RUN:   -sample-profile-file=%S/Inputs/noninlined-call-weight.prof \
; RUN:   -sample-profile-noninlined-call-weight=hybrid \
; RUN:   < %s 2>&1 | FileCheck %s --check-prefix=HYBRID-BFI

; ZERO-LABEL: define i32 @foo(
; ZERO: br i1 %c, label %then, label %else, !dbg !{{[0-9]+}}, !prof ![[P0:[0-9]+]]
; ZERO: call void @bar(), !dbg !{{[0-9]+}}{{$}}
; ZERO-LABEL: define i32 @lookup(
; ZERO: br i1 %c, label %found, label %next, !dbg !{{[0-9]+}}, !prof ![[P1:[0-9]+]]
; ZERO: call void @bar(), !dbg !{{[0-9]+}}{{$}}
; ZERO-LABEL: define i32 @pick(
; ZERO: br i1 %c, label %then, label %else, !dbg !{{[0-9]+}}, !prof ![[P2:[0-9]+]]
; ZERO-LABEL: define i32 @mixed(
; ZERO: br i1 %c, label %then, label %else, !dbg !{{[0-9]+}}, !prof ![[P3:[0-9]+]]
; ZERO-LABEL: define i32 @callext(
; ZERO: br i1 %c, label %then, label %else, !dbg !{{[0-9]+}}, !prof ![[P4:[0-9]+]]
; ZERO-LABEL: define i32 @callzero(
; ZERO: br i1 %c, label %then, label %else, !dbg !{{[0-9]+}}, !prof ![[P5:[0-9]+]]
; ZERO-LABEL: define i32 @callmixz(
; ZERO: br i1 %c, label %then, label %else, !dbg !{{[0-9]+}}, !prof ![[P6:[0-9]+]]
; ZERO-LABEL: define i32 @expzero(
; ZERO: br i1 %c, label %then, label %else, !dbg !{{[0-9]+}}, !prof ![[P7:[0-9]+]]
; ZERO-LABEL: define i32 @callnest(
; ZERO: br i1 %c, label %then, label %else, !dbg !{{[0-9]+}}, !prof ![[P8:[0-9]+]]
; ZERO-DAG: ![[P0]] = !{!"branch_weights", i32 1, i32 601}
; ZERO-DAG: ![[P1]] = !{!"branch_weights", i32 1, i32 1901}
; ZERO-DAG: ![[P2]] = !{!"branch_weights", i32 1, i32 595}
; ZERO-DAG: ![[P3]] = !{!"branch_weights", i32 31, i32 391}
; ZERO-DAG: ![[P4]] = !{!"branch_weights", i32 1, i32 291}
; ZERO-DAG: ![[P5]] = !{!"branch_weights", i32 1, i32 271}
; ZERO-DAG: ![[P6]] = !{!"branch_weights", i32 1, i32 261}
; ZERO-DAG: ![[P7]] = !{!"branch_weights", i32 1, i32 251}
; ZERO-DAG: ![[P8]] = !{!"branch_weights", i32 1, i32 241}

; NONE-LABEL: define i32 @foo(
; NONE: br i1 %c, label %then, label %else, !dbg !{{[0-9]+}}, !prof ![[P0:[0-9]+]]
; NONE: call void @bar(), !dbg !{{[0-9]+}}, !prof ![[C0:[0-9]+]]{{$}}
; NONE-LABEL: define i32 @lookup(
; NONE: br i1 %c, label %found, label %next, !dbg !{{[0-9]+}}, !prof ![[P1:[0-9]+]]
; NONE-LABEL: define i32 @pick(
; NONE: br i1 %c, label %then, label %else, !dbg !{{[0-9]+}}, !prof ![[P2:[0-9]+]]
; NONE-LABEL: define i32 @mixed(
; NONE: br i1 %c, label %then, label %else, !dbg !{{[0-9]+}}, !prof ![[P3:[0-9]+]]
; NONE-LABEL: define i32 @callext(
; NONE: br i1 %c, label %then, label %else, !dbg !{{[0-9]+}}, !prof ![[P4:[0-9]+]]
; NONE-LABEL: define i32 @callzero(
; NONE: br i1 %c, label %then, label %else, !dbg !{{[0-9]+}}, !prof ![[P5:[0-9]+]]
; NONE-LABEL: define i32 @callmixz(
; NONE: br i1 %c, label %then, label %else, !dbg !{{[0-9]+}}, !prof ![[P6:[0-9]+]]
; NONE-LABEL: define i32 @expzero(
; NONE: br i1 %c, label %then, label %else, !dbg !{{[0-9]+}}, !prof ![[P7:[0-9]+]]
; NONE-LABEL: define i32 @callnest(
; NONE: br i1 %c, label %then, label %else, !dbg !{{[0-9]+}}, !prof ![[P8:[0-9]+]]
; NONE-DAG: ![[C0]] = !{!"branch_weights", i32 5}
; NONE-DAG: ![[P0]] = !{!"branch_weights", i32 6, i32 601}
; NONE-DAG: ![[P1]] = !{!"branch_weights", i32 101, i32 1901}
; NONE-DAG: ![[P2]] = !{!"branch_weights", i32 12, i32 595}
; NONE-DAG: ![[P3]] = !{!"branch_weights", i32 31, i32 391}
; NONE-DAG: ![[P4]] = !{!"branch_weights", i32 12, i32 291}
; NONE-DAG: ![[P5]] = !{!"branch_weights", i32 32, i32 271}
; NONE-DAG: ![[P6]] = !{!"branch_weights", i32 42, i32 261}
; NONE-DAG: ![[P7]] = !{!"branch_weights", i32 1, i32 251}
; NONE-DAG: ![[P8]] = !{!"branch_weights", i32 62, i32 241}

; HEAD-LABEL: define i32 @foo(
; HEAD: br i1 %c, label %then, label %else, !dbg !{{[0-9]+}}, !prof ![[P0:[0-9]+]]
; HEAD: call void @bar(), !dbg !{{[0-9]+}}, !prof ![[C0:[0-9]+]]{{$}}
; HEAD-LABEL: define i32 @lookup(
; HEAD: br i1 %c, label %found, label %next, !dbg !{{[0-9]+}}, !prof ![[P1:[0-9]+]]
; HEAD-LABEL: define i32 @pick(
; HEAD: br i1 %c, label %then, label %else, !dbg !{{[0-9]+}}, !prof ![[P2:[0-9]+]]
; HEAD-LABEL: define i32 @mixed(
; HEAD: br i1 %c, label %then, label %else, !dbg !{{[0-9]+}}, !prof ![[P3:[0-9]+]]
; HEAD-LABEL: define i32 @callext(
; HEAD: br i1 %c, label %then, label %else, !dbg !{{[0-9]+}}, !prof ![[P4:[0-9]+]]
; HEAD-LABEL: define i32 @callzero(
; HEAD: br i1 %c, label %then, label %else, !dbg !{{[0-9]+}}, !prof ![[P5:[0-9]+]]
; HEAD-LABEL: define i32 @callmixz(
; HEAD: br i1 %c, label %then, label %else, !dbg !{{[0-9]+}}, !prof ![[P6:[0-9]+]]
; HEAD-LABEL: define i32 @expzero(
; HEAD: br i1 %c, label %then, label %else, !dbg !{{[0-9]+}}, !prof ![[P7:[0-9]+]]
; HEAD-LABEL: define i32 @callnest(
; HEAD: br i1 %c, label %then, label %else, !dbg !{{[0-9]+}}, !prof ![[P8:[0-9]+]]
; HEAD-DAG: ![[C0]] = !{!"branch_weights", i32 4}
; HEAD-DAG: ![[P0]] = !{!"branch_weights", i32 5, i32 601}
; HEAD-DAG: ![[P1]] = !{!"branch_weights", i32 101, i32 1901}
; HEAD-DAG: ![[P2]] = !{!"branch_weights", i32 51, i32 595}
; HEAD-DAG: ![[P3]] = !{!"branch_weights", i32 31, i32 391}
; HEAD-DAG: ![[P4]] = !{!"branch_weights", i32 8, i32 291}
; HEAD-DAG: ![[P5]] = !{!"branch_weights", i32 8, i32 271}
; HEAD-DAG: ![[P6]] = !{!"branch_weights", i32 2, i32 261}
; HEAD-DAG: ![[P7]] = !{!"branch_weights", i32 13, i32 251}
; HEAD-DAG: ![[P8]] = !{!"branch_weights", i32 10, i32 241}

; HYBRID-LABEL: define i32 @foo(
; HYBRID: br i1 %c, label %then, label %else, !dbg !{{[0-9]+}}, !prof ![[P0:[0-9]+]]
; HYBRID: call void @bar(), !dbg !{{[0-9]+}}, !prof ![[C0:[0-9]+]]{{$}}
; HYBRID-LABEL: define i32 @lookup(
; HYBRID: br i1 %c, label %found, label %next, !dbg !{{[0-9]+}}, !prof ![[P1:[0-9]+]]
; HYBRID-LABEL: define i32 @pick(
; HYBRID: br i1 %c, label %then, label %else, !dbg !{{[0-9]+}}, !prof ![[P2:[0-9]+]]
; HYBRID-LABEL: define i32 @mixed(
; HYBRID: br i1 %c, label %then, label %else, !dbg !{{[0-9]+}}, !prof ![[P3:[0-9]+]]
; HYBRID-LABEL: define i32 @callext(
; HYBRID: br i1 %c, label %then, label %else, !dbg !{{[0-9]+}}, !prof ![[P4:[0-9]+]]
; HYBRID-LABEL: define i32 @callzero(
; HYBRID: br i1 %c, label %then, label %else, !dbg !{{[0-9]+}}, !prof ![[P5:[0-9]+]]
; HYBRID-LABEL: define i32 @callmixz(
; HYBRID: br i1 %c, label %then, label %else, !dbg !{{[0-9]+}}, !prof ![[P6:[0-9]+]]
; HYBRID-LABEL: define i32 @expzero(
; HYBRID: br i1 %c, label %then, label %else, !dbg !{{[0-9]+}}, !prof ![[P7:[0-9]+]]
; HYBRID-LABEL: define i32 @callnest(
; HYBRID: br i1 %c, label %then, label %else, !dbg !{{[0-9]+}}, !prof ![[P8:[0-9]+]]
; HYBRID-DAG: ![[C0]] = !{!"branch_weights", i32 4}
; HYBRID-DAG: ![[P0]] = !{!"branch_weights", i32 5, i32 601}
; HYBRID-DAG: ![[P1]] = !{!"branch_weights", i32 101, i32 1901}
; HYBRID-DAG: ![[P2]] = !{!"branch_weights", i32 11, i32 595}
; HYBRID-DAG: ![[P3]] = !{!"branch_weights", i32 31, i32 391}
; HYBRID-DAG: ![[P4]] = !{!"branch_weights", i32 8, i32 291}
; HYBRID-DAG: ![[P5]] = !{!"branch_weights", i32 8, i32 271}
; HYBRID-DAG: ![[P6]] = !{!"branch_weights", i32 11, i32 261}
; HYBRID-DAG: ![[P7]] = !{!"branch_weights", i32 13, i32 251}
; HYBRID-DAG: ![[P8]] = !{!"branch_weights", i32 7, i32 241}

; CS-LABEL: define i32 @foo(
; CS: br i1 %c, label %then, label %else, !dbg !{{[0-9]+}}, !prof
; CS: call void @bar(), !dbg !{{[0-9]+}}, !prof

; PROBE-LABEL: define i32 @foo(
; PROBE: br i1 %c, label %then, label %else, !dbg !{{[0-9]+}}, !prof
; PROBE: call void @bar(), !dbg !{{[0-9]+}}, !prof

; ZERO-BFI-LABEL: block-frequency-info: lookup
; ZERO-BFI-NEXT: - entry: float = 1.0,
; ZERO-BFI-NEXT: - loop: float = 951.0,

; NONE-BFI-LABEL: block-frequency-info: lookup
; NONE-BFI-NEXT: - entry: float = 1.0,
; NONE-BFI-NEXT: - loop: float = 19.6{{[0-9]*}},

; HEAD-BFI-LABEL: block-frequency-info: lookup
; HEAD-BFI-NEXT: - entry: float = 1.0,
; HEAD-BFI-NEXT: - loop: float = 19.6{{[0-9]*}},

; HYBRID-BFI-LABEL: block-frequency-info: lookup
; HYBRID-BFI-NEXT: - entry: float = 1.0,
; HYBRID-BFI-NEXT: - loop: float = 19.6{{[0-9]*}},

define i32 @foo(i1 %c, i32 %x) #0 !dbg !6 {
entry:
  %a = add i32 %x, 1, !dbg !9
  br i1 %c, label %then, label %else, !dbg !9

then:
  call void @bar(), !dbg !10
  br label %exit, !dbg !10

else:
  %b = mul i32 %a, 3, !dbg !11
  br label %exit, !dbg !11

exit:
  %r = phi i32 [ %a, %then ], [ %b, %else ]
  ret i32 %r, !dbg !11
}

define i32 @lookup(ptr %a, i64 %n) #0 !dbg !20 {
entry:
  %e0 = add i64 %n, 0, !dbg !21
  br label %loop, !dbg !21

loop:
  %i = phi i64 [ 0, %entry ], [ %i1, %next ]
  %p = getelementptr i32, ptr %a, i64 %i, !dbg !22
  %v = load i32, ptr %p, !dbg !22
  %c = icmp ne i32 %v, 0, !dbg !22
  br i1 %c, label %found, label %next, !dbg !22

found:
  call void @bar(), !dbg !23
  ret i32 %v, !dbg !23

next:
  %i1 = add i64 %i, 1, !dbg !24
  %e = icmp slt i64 %i1, %n, !dbg !24
  br i1 %e, label %loop, label %notfound, !dbg !24

notfound:
  %z = add i32 %v, 1, !dbg !25
  ret i32 %z, !dbg !25
}
define i32 @pick(i1 %c, i64 %n) #0 !dbg !40 {
entry:
  %a = add i64 %n, 1, !dbg !41
  br i1 %c, label %then, label %else, !dbg !41

then:
  call void @baz(i64 %n), !dbg !42
  br label %exit, !dbg !42

else:
  %b = mul i64 %a, 3, !dbg !43
  br label %exit, !dbg !43

exit:
  %r = phi i64 [ %a, %then ], [ %b, %else ]
  %t = trunc i64 %r to i32, !dbg !43
  ret i32 %t, !dbg !43
}

; @baz is like "for (i = 0; i < n; i++)" on one line: the entry block has an
; instruction on the loop line 61 (offset 1, count 50, shared with the loop) and
; one on line 63 (offset 3, count 10). The smallest line offset is the one shared
; with the loop, so head is 50; the entry-block minimum is the call count 10.
define void @baz(i64 %n) #0 !dbg !50 {
entry:
  %i0 = add i64 %n, -1, !dbg !51
  %z = icmp sgt i64 %n, 0, !dbg !53
  br i1 %z, label %loop, label %done, !dbg !53

loop:
  %i = phi i64 [ 0, %entry ], [ %i1, %loop ]
  %i1 = add i64 %i, 1, !dbg !51
  %e = icmp slt i64 %i1, %n, !dbg !51
  br i1 %e, label %loop, label %done, !dbg !51

done:
  ret void, !dbg !53
}

define i32 @mixed(i1 %c, i32 %x) #0 !dbg !100 {
entry:
  %a = add i32 %x, 1, !dbg !101
  br i1 %c, label %then, label %else, !dbg !101

then:
  %m = mul i32 %x, 7, !dbg !102
  call void @bar(), !dbg !102
  br label %exit, !dbg !102

else:
  %b = mul i32 %a, 3, !dbg !103
  br label %exit, !dbg !103

exit:
  %r = phi i32 [ %a, %then ], [ %b, %else ]
  %r2 = add i32 %r, 1, !dbg !104
  ret i32 %r2, !dbg !104
}

define i32 @callext(i1 %c, i32 %x) #0 !dbg !110 {
entry:
  %a = add i32 %x, 1, !dbg !111
  br i1 %c, label %then, label %else, !dbg !111

then:
  call void @ext(i64 1), !dbg !112
  br label %exit, !dbg !112

else:
  %b = mul i32 %a, 3, !dbg !113
  br label %exit, !dbg !113

exit:
  %r = phi i32 [ %a, %then ], [ %b, %else ]
  %r2 = add i32 %r, 1, !dbg !114
  ret i32 %r2, !dbg !114
}

define i32 @callzero(i1 %c, i32 %x) #0 !dbg !130 {
entry:
  %a = add i32 %x, 1, !dbg !131
  br i1 %c, label %then, label %else, !dbg !131

then:
  call void @quz(i64 1), !dbg !132
  br label %exit, !dbg !132

else:
  %b = mul i32 %a, 3, !dbg !133
  br label %exit, !dbg !133

exit:
  %r = phi i32 [ %a, %then ], [ %b, %else ]
  %r2 = add i32 %r, 1, !dbg !134
  ret i32 %r2, !dbg !134
}

; Defined elsewhere: no entry block to look at.
declare void @ext(i64) #0

; The entry block of @quz has line 155 (offset 5), which is not in the inlined
; instance, and line 152 (offset 2), whose count is 0 although the instance has
; samples (line 151, offset 1: 7).
define void @quz(i64 %n) #0 !dbg !150 {
entry:
  %m = add i64 %n, 3, !dbg !155
  %e = icmp sgt i64 %m, 0, !dbg !152
  br i1 %e, label %body, label %done, !dbg !152

body:
  %y = add i64 %n, 1, !dbg !151
  br label %done, !dbg !151

done:
  ret void, !dbg !151
}

define i32 @callmixz(i1 %c, i32 %x) #0 !dbg !170 {
entry:
  %a = add i32 %x, 1, !dbg !171
  br i1 %c, label %then, label %else, !dbg !171

then:
  call void @qmz(i64 1), !dbg !172
  br label %exit, !dbg !172

else:
  %b = mul i32 %a, 3, !dbg !173
  br label %exit, !dbg !173

exit:
  %r = phi i32 [ %a, %then ], [ %b, %else ]
  %r2 = add i32 %r, 1, !dbg !174
  ret i32 %r2, !dbg !174
}

; Like Py_INCREF in a profiled context: the entry block of @qmz has a line
; whose count is 0 (161, offset 1; its instruction was not on the entry path in
; the profiled code) and a line with the call count (162, offset 2: 10).
define void @qmz(i64 %n) #0 !dbg !160 {
entry:
  %l = add i64 %n, 1, !dbg !161
  %e = icmp sgt i64 %l, 0, !dbg !162
  br i1 %e, label %body, label %done, !dbg !162

body:
  %y = add i64 %n, 2, !dbg !163
  br label %done, !dbg !163

done:
  ret void, !dbg !163
}

define i32 @expzero(i1 %c, i32 %x) #0 !dbg !210 {
entry:
  %a = add i32 %x, 1, !dbg !211
  br i1 %c, label %then, label %else, !dbg !211

then:
  %m = mul i32 %x, 7, !dbg !212
  call void @bar(), !dbg !213
  br label %exit, !dbg !213

else:
  %b = mul i32 %a, 3, !dbg !214
  br label %exit, !dbg !214

exit:
  %r = phi i32 [ %m, %then ], [ %b, %else ]
  %r2 = add i32 %r, 1, !dbg !215
  ret i32 %r2, !dbg !215
}

define i32 @callnest(i1 %c, i32 %x) #0 !dbg !220 {
entry:
  %a = add i32 %x, 1, !dbg !221
  br i1 %c, label %then, label %else, !dbg !221

then:
  call void @nst(i64 1), !dbg !222
  br label %exit, !dbg !222

else:
  %b = mul i32 %a, 3, !dbg !223
  br label %exit, !dbg !223

exit:
  %r = phi i32 [ %a, %then ], [ %b, %else ]
  %r2 = add i32 %r, 1, !dbg !224
  ret i32 %r2, !dbg !224
}

; The first instruction of the entry block of @nst was inlined from @leaf
; (offset 1 of !240, at offset 2 of @nst); its count is in the nested instance.
define void @nst(i64 %n) #0 !dbg !230 {
entry:
  %l = add i64 %n, 1, !dbg !241
  %e = icmp sgt i64 %l, 0, !dbg !233
  br i1 %e, label %body, label %done, !dbg !233

body:
  %y = add i64 %n, 2, !dbg !234
  br label %done, !dbg !234

done:
  ret void, !dbg !234
}

define void @bar() #0 !dbg !12 {
entry:
  ret void, !dbg !13
}

attributes #0 = { "use-sample-profile" }

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!3, !4}

!0 = distinct !DICompileUnit(language: DW_LANG_C99, file: !1, emissionKind: LineTablesOnly)
!1 = !DIFile(filename: "test.c", directory: "/")
!3 = !{i32 2, !"Dwarf Version", i32 4}
!4 = !{i32 2, !"Debug Info Version", i32 3}
!5 = !DISubroutineType(types: !{})
!6 = distinct !DISubprogram(name: "foo", scope: !1, file: !1, line: 10, type: !5, scopeLine: 10, spFlags: DISPFlagDefinition, unit: !0)
!9 = !DILocation(line: 11, scope: !6)
!10 = !DILocation(line: 12, scope: !6)
!11 = !DILocation(line: 13, scope: !6)
!12 = distinct !DISubprogram(name: "bar", scope: !1, file: !1, line: 20, type: !5, scopeLine: 20, spFlags: DISPFlagDefinition, unit: !0)
!13 = !DILocation(line: 21, scope: !12)
!20 = distinct !DISubprogram(name: "lookup", scope: !1, file: !1, line: 30, type: !5, scopeLine: 30, spFlags: DISPFlagDefinition, unit: !0)
!21 = !DILocation(line: 31, scope: !20)
!22 = !DILocation(line: 32, scope: !20)
!23 = !DILocation(line: 33, scope: !20)
!24 = !DILocation(line: 34, scope: !20)
!25 = !DILocation(line: 35, scope: !20)
!40 = distinct !DISubprogram(name: "pick", scope: !1, file: !1, line: 40, type: !5, scopeLine: 40, spFlags: DISPFlagDefinition, unit: !0)
!41 = !DILocation(line: 41, scope: !40)
!42 = !DILocation(line: 42, scope: !40)
!43 = !DILocation(line: 43, scope: !40)
!50 = distinct !DISubprogram(name: "baz", scope: !1, file: !1, line: 60, type: !5, scopeLine: 60, spFlags: DISPFlagDefinition, unit: !0)
!51 = !DILocation(line: 61, scope: !50)
!53 = !DILocation(line: 63, scope: !50)
!100 = distinct !DISubprogram(name: "mixed", scope: !1, file: !1, line: 100, type: !5, scopeLine: 100, spFlags: DISPFlagDefinition, unit: !0)
!101 = !DILocation(line: 101, scope: !100)
!102 = !DILocation(line: 102, scope: !100)
!103 = !DILocation(line: 103, scope: !100)
!104 = !DILocation(line: 104, scope: !100)
!110 = distinct !DISubprogram(name: "callext", scope: !1, file: !1, line: 110, type: !5, scopeLine: 110, spFlags: DISPFlagDefinition, unit: !0)
!111 = !DILocation(line: 111, scope: !110)
!112 = !DILocation(line: 112, scope: !110)
!113 = !DILocation(line: 113, scope: !110)
!114 = !DILocation(line: 114, scope: !110)
!130 = distinct !DISubprogram(name: "callzero", scope: !1, file: !1, line: 130, type: !5, scopeLine: 130, spFlags: DISPFlagDefinition, unit: !0)
!131 = !DILocation(line: 131, scope: !130)
!132 = !DILocation(line: 132, scope: !130)
!133 = !DILocation(line: 133, scope: !130)
!134 = !DILocation(line: 134, scope: !130)
!150 = distinct !DISubprogram(name: "quz", scope: !1, file: !1, line: 150, type: !5, scopeLine: 150, spFlags: DISPFlagDefinition, unit: !0)
!151 = !DILocation(line: 151, scope: !150)
!152 = !DILocation(line: 152, scope: !150)
!155 = !DILocation(line: 155, scope: !150)
!160 = distinct !DISubprogram(name: "qmz", scope: !1, file: !1, line: 160, type: !5, scopeLine: 160, spFlags: DISPFlagDefinition, unit: !0)
!161 = !DILocation(line: 161, scope: !160)
!162 = !DILocation(line: 162, scope: !160)
!163 = !DILocation(line: 163, scope: !160)
!170 = distinct !DISubprogram(name: "callmixz", scope: !1, file: !1, line: 170, type: !5, scopeLine: 170, spFlags: DISPFlagDefinition, unit: !0)
!171 = !DILocation(line: 171, scope: !170)
!172 = !DILocation(line: 172, scope: !170)
!173 = !DILocation(line: 173, scope: !170)
!174 = !DILocation(line: 174, scope: !170)
!210 = distinct !DISubprogram(name: "expzero", scope: !1, file: !1, line: 210, type: !5, scopeLine: 210, spFlags: DISPFlagDefinition, unit: !0)
!211 = !DILocation(line: 211, scope: !210)
!212 = !DILocation(line: 212, scope: !210)
!213 = !DILocation(line: 213, scope: !210)
!214 = !DILocation(line: 214, scope: !210)
!215 = !DILocation(line: 215, scope: !210)
!220 = distinct !DISubprogram(name: "callnest", scope: !1, file: !1, line: 220, type: !5, scopeLine: 220, spFlags: DISPFlagDefinition, unit: !0)
!221 = !DILocation(line: 221, scope: !220)
!222 = !DILocation(line: 222, scope: !220)
!223 = !DILocation(line: 223, scope: !220)
!224 = !DILocation(line: 224, scope: !220)
!230 = distinct !DISubprogram(name: "nst", scope: !1, file: !1, line: 230, type: !5, scopeLine: 230, spFlags: DISPFlagDefinition, unit: !0)
!232 = !DILocation(line: 232, scope: !230)
!233 = !DILocation(line: 233, scope: !230)
!234 = !DILocation(line: 234, scope: !230)
!240 = distinct !DISubprogram(name: "leaf", linkageName: "_ZN3foo4leafEv", scope: !1, file: !1, line: 240, type: !5, scopeLine: 240, spFlags: DISPFlagDefinition, unit: !0)
!241 = !DILocation(line: 241, scope: !240, inlinedAt: !232)
