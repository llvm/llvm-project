; RUN: not llubi --verbose < %s 2>&1 | FileCheck %s

define void @main() {
  %x = sdiv i32 1, 0
  ret void
}
