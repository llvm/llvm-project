#import "Foo.h"

@implementation Foo
@end

int main() {
  Foo *foo = [Foo new];
  foo.debugInfoProperty = @"debug info";
  NSLog(@"%@", foo.categoryProperty); // break here
  return 0;
}
