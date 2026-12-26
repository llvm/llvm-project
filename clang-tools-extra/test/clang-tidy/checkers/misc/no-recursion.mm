// RUN: %check_clang_tidy %s misc-no-recursion %t

__attribute__((objc_root_class))
@interface Foo
@end

@implementation Foo
- (void)notRecursive {
}

- (void)direct {
  [self notRecursive];
  [self direct];
}
// CHECK-NOTES: :[[@LINE-4]]:1: warning: method '-[Foo direct]' is within a recursive call chain [misc-no-recursion]
// CHECK-NOTES: :[[@LINE-5]]:1: note: example recursive call chain, starting from method '-[Foo direct]'
// CHECK-NOTES: :[[@LINE-4]]:3: note: Frame #1: method '-[Foo direct]' calls method '-[Foo direct]' here:
// CHECK-NOTES: :[[@LINE-5]]:3: note: ... which was the starting point of the recursive call chain; there may be other cycles

+ (void)classMethod {
  [Foo classMethod];
}
// CHECK-NOTES: :[[@LINE-3]]:1: warning: method '+[Foo classMethod]' is within a recursive call chain [misc-no-recursion]
// CHECK-NOTES: :[[@LINE-4]]:1: note: example recursive call chain, starting from method '+[Foo classMethod]'
// CHECK-NOTES: :[[@LINE-4]]:3: note: Frame #1: method '+[Foo classMethod]' calls method '+[Foo classMethod]' here:
// CHECK-NOTES: :[[@LINE-5]]:3: note: ... which was the starting point of the recursive call chain; there may be other cycles
@end

void throughBlock() {
  ^{
    throughBlock();
  }();
}
// CHECK-NOTES: :[[@LINE-5]]:6: warning: function 'throughBlock' is within a recursive call chain [misc-no-recursion]
// CHECK-NOTES: :[[@LINE-5]]:3: warning: block is within a recursive call chain [misc-no-recursion]
// CHECK-NOTES: :[[@LINE-7]]:6: note: example recursive call chain, starting from function 'throughBlock'
// CHECK-NOTES: :[[@LINE-7]]:3: note: Frame #1: function 'throughBlock' calls block here:
// CHECK-NOTES: :[[@LINE-7]]:5: note: Frame #2: block calls function 'throughBlock' here:
// CHECK-NOTES: :[[@LINE-8]]:5: note: ... which was the starting point of the recursive call chain; there may be other cycles
