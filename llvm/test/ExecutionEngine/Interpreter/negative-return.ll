; RUN: not %lli --force-interpreter %s

define i32 @main() {
  ret i32 -7
}
