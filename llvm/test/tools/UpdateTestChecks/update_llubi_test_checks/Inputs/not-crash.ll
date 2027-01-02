; RUN: not --crash llubi -passes=trigger-crash-module -disable-output < %s 2>&1 | FileCheck %s

define void @main() {
  ret void
}
