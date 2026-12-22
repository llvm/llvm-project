; REQUIRES: asserts
; XFAIL: *
; FIXME: Don't crash.
; RUN: opt -passes='loop-simplify,verify<loops>,verify<domtree>' -disable-output < %s
; RUN: opt -passes='require<memoryssa>,loop-simplify,verify<loops>,verify<memoryssa>' -disable-output < %s

; Test loop-simplify when a loop exits to a landing pad that is the header of
; another loop, and that loop is also entered from elsewhere.

declare void @f()
declare void @g({ ptr, i32 })
declare void @h(i32)

; The %lpad loop is entered from a deeper loop, and also from a sibling loop.
;
; Loops: outer.header { inner.header { inner.body }, lpad }
;
;           [entry]
;              |
;              v
;       [outer.header] <------+
;              |              |
;              v              |
;   +-> [inner.header] ---> [lpad] <-+
;   |          |             ^  |    |
;   |          v             |  +----+
;   |   [inner.body] --------+
;   |     ^    |
;   |     |    v
;   +-- [inner.latch]
define void @exits_to_sibling_and_upper_lpad_loop(i1 %c) personality ptr null {
entry:
  br label %outer.header

outer.header:
  br label %inner.header

inner.header:
  invoke void @f()
  to label %inner.body unwind label %lpad

inner.body:
  invoke void @f()
  to label %inner.latch unwind label %lpad

inner.latch:
  br i1 %c, label %inner.body, label %inner.header

lpad:
  %lp = landingpad { ptr, i32 }
  cleanup
  invoke void @g({ ptr, i32 } %lp)
  to label %outer.header unwind label %lpad
}

; The %lpad loop has two backedges.
;
; Loops: outer.header { inner.header { inner.body }, lpad }
;
;           [entry]
;              |
;              v
;       [outer.header] <-----------------+
;              |             +--+        |
;              v             |  v        |
;   +-> [inner.header] ---> [lpad] --> [lpad.body]
;   |          |             ^  ^        |
;   |          v             |  +--------+
;   |   [inner.body] --------+
;   |     ^    |
;   |     |    v
;   +-- [inner.latch]
define void @lpad_loop_multiple_backedges(i1 %c) personality ptr null {
entry:
  br label %outer.header

outer.header:
  br label %inner.header

inner.header:
  invoke void @f()
  to label %inner.body unwind label %lpad

inner.body:
  invoke void @f()
  to label %inner.latch unwind label %lpad

inner.latch:
  br i1 %c, label %inner.body, label %inner.header

lpad:
  %lp = landingpad { ptr, i32 }
  cleanup
  invoke void @f()
  to label %lpad.body unwind label %lpad

lpad.body:
  invoke void @f()
  to label %outer.header unwind label %lpad
}

; %lpad has a PHI with a different value from each predecessor.
;
; Loops: outer.header { inner.header { inner.body }, lpad }
;
;           [entry]
;              |
;              v
;       [outer.header] <------+
;              |              |
;              v              |
;   +-> [inner.header] ---> [lpad] <-+
;   |          |             ^  |    |
;   |          v             |  +----+
;   |   [inner.body] --------+
;   |     ^    |
;   |     |    v
;   +-- [inner.latch]
define void @lpad_loop_phi(i1 %c) personality ptr null {
entry:
  br label %outer.header

outer.header:
  br label %inner.header

inner.header:
  invoke void @f()
  to label %inner.body unwind label %lpad

inner.body:
  invoke void @f()
  to label %inner.latch unwind label %lpad

inner.latch:
  br i1 %c, label %inner.body, label %inner.header

lpad:
  %iv = phi i32 [ 0, %inner.header ], [ 1, %inner.body ], [ %iv.next, %lpad ]
  %lp = landingpad { ptr, i32 }
  cleanup
  %iv.next = add i32 %iv, 1
  invoke void @h(i32 %iv)
  to label %outer.header unwind label %lpad
}

; %loop and the %lpad loop exit to each other. Together they form an irreducible
; cycle, which is not a loop, but both loops should still be simplified.
;
; Loops: outer.header { loop, lpad }
;
;                     [entry]
;                        |
;                        v
;       +--------> [outer.header]
;       |            |       |  ^
;       |            |       v  |
;       |            |     [to.lpad] --+
;       |            v                 v
;   [loop.latch] <-- [loop] -------> [lpad] <-+
;        |            ^  ^            |  |    |
;        +------------+  +------------+  +----+
define void @lpad_loop_and_sibling_exit_to_each_other(i1 %c, i1 %e) personality ptr null {
entry:
  br label %outer.header

outer.header:
  br i1 %e, label %to.lpad, label %loop

to.lpad:
  invoke void @f()
  to label %outer.header unwind label %lpad

loop:
  invoke void @f()
  to label %loop.latch unwind label %lpad

loop.latch:
  br i1 %c, label %loop, label %outer.header

lpad:
  %lp = landingpad { ptr, i32 }
  cleanup
  invoke void @f()
  to label %loop unwind label %lpad
}

; The %lpad loop has a nested loop.
;
; Loops: outer.header { a.header { b.header { c.body } }, lpad { lpad.sub } }
;
;              [entry]
;                 |
;                 v
;          [outer.header] <----------------------------+
;                 |                                    |
;                 v                                    |
;   +-----> [a.header] -----> [lpad] --> [lpad.sub]    |
;   |             |            ^  ^       |  |  ^      |
;   |             v            |  +-------+  |  |      |
;   |  +--> [b.header]         |             v  |      |
;   |  |          |            |     [lpad.sub.latch] -+
;   |  |          v            |
;   |  |    [c.body] ----------+
;   |  |     ^    |
;   |  |     |    v
;   |  |    [c.latch]
;   |  |          |
;   |  |          v
;   |  +--- [b.latch]
;   |             |
;   +-------------+
define void @lpad_loop_backedge_from_subloop(i1 %c, i1 %d, i1 %e) personality ptr null {
entry:
  br label %outer.header

outer.header:
  br label %a.header

a.header:
  invoke void @f()
  to label %b.header unwind label %lpad

b.header:
  br label %c.body

c.body:
  invoke void @f()
  to label %c.latch unwind label %lpad

c.latch:
  br i1 %c, label %c.body, label %b.latch

b.latch:
  br i1 %d, label %b.header, label %a.header

lpad:
  %lp = landingpad { ptr, i32 }
  cleanup
  br label %lpad.sub

lpad.sub:
  invoke void @f()
  to label %lpad.sub.latch unwind label %lpad

lpad.sub.latch:
  br i1 %e, label %lpad.sub, label %outer.header
}

; %lpad is the header of the outer loop. Two backedges: one from the inner loop,
; one from the outer one.
;
; Loops: lpad { inner }
;
;   [exit] <------ [entry]
;     ^               |
;     |               v
;     |    +------> [lpad] <-----+
;     |    |          |          |
;     |    |          v          |
;     |    |       [inner] ------+
;     |    |        ^  |
;     |    |        |  v
;     |    |       [inner.latch]
;     |    |          |
;     |    |          v
;     |    +------ [outer.latch]
;     |               |
;     +---------------+
define void @lpad_is_header_of_enclosing_loop(i1 %c) personality ptr null {
entry:
  invoke void @f()
  to label %exit unwind label %lpad

lpad:
  %lp = landingpad { ptr, i32 }
  cleanup
  br label %inner

inner:
  invoke void @f()
  to label %inner.latch unwind label %lpad

inner.latch:
  br i1 %c, label %inner, label %outer.latch

outer.latch:
  invoke void @f()
  to label %exit unwind label %lpad

exit:
  ret void
}

; %lpad is the header of the outermost loop. Two backedges: one from the
; innermost loop, one from the outermost one.
;
; Loops: lpad { mid { inner } }
;
;   [exit] <------------ [entry]
;     ^                     |
;     |                     v
;     |    +------------> [lpad] <-----+
;     |    |                |          |
;     |    |                v          |
;     |    |    +-------> [mid]        |
;     |    |    |           |          |
;     |    |    |           v          |
;     |    |    |        [inner] ------+
;     |    |    |         ^  |
;     |    |    |         |  v
;     |    |    |        [inner.latch]
;     |    |    |           |
;     |    |    |           v
;     |    |    +------- [mid.latch]
;     |    |                |
;     |    |                v
;     |    +------------ [outer.latch]
;     |                     |
;     +---------------------+
define void @lpad_is_header_of_loop_two_levels_out(i1 %c, i1 %d) personality ptr null {
entry:
  invoke void @f()
  to label %exit unwind label %lpad

lpad:
  %lp = landingpad { ptr, i32 }
  cleanup
  br label %mid

mid:
  br label %inner

inner:
  invoke void @f()
  to label %inner.latch unwind label %lpad

inner.latch:
  br i1 %c, label %inner, label %mid.latch

mid.latch:
  br i1 %d, label %mid, label %outer.latch

outer.latch:
  invoke void @f()
  to label %exit unwind label %lpad

exit:
  ret void
}
