define void @requested() {
entry:
  %a0 = add i32 0, 1
  %a1 = add i32 1, 1
  %a2 = add i32 2, 1
  call void @callee1()
  ret void
}

define void @callee1() {
entry:
  %a0 = add i32 0, 1
  %a1 = add i32 1, 1
  %a2 = add i32 2, 1
  call void @callee2()
  ret void
}

define void @callee2() {
entry:
  %a0 = add i32 0, 1
  %a1 = add i32 1, 1
  %a2 = add i32 2, 1
  call void @large()
  ret void
}

define void @large() {
entry:
  %a0 = add i32 0, 1
  %a1 = add i32 1, 1
  %a2 = add i32 2, 1
  %a3 = add i32 3, 1
  %a4 = add i32 4, 1
  %a5 = add i32 5, 1
  %last = add i32 0, 1
  ret void
}

define void @plain1() {
entry:
  %a0 = add i32 0, 1
  %a1 = add i32 1, 1
  %a2 = add i32 2, 1
  call void @plain2()
  ret void
}

define void @plain2() {
entry:
  %a0 = add i32 0, 1
  %a1 = add i32 1, 1
  %a2 = add i32 2, 1
  %last = add i32 0, 1
  ret void
}
