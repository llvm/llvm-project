#import <Foundation/Foundation.h>

@interface Counter : NSObject {
@public
  int _count;
}
@property(nonatomic) int step;
- (int)increment;
+ (int)answer;
@end

@implementation Counter
- (int)increment {
  _count += self.step;
  return _count;
}
+ (int)answer {
  return 42;
}
@end

int main(void) {
  Counter *counter = [Counter new];
  counter.step = 3;
  counter->_count = 10;
  return [counter increment]; // break here
}
