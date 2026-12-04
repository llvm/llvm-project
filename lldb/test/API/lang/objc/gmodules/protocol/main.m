#import "protocols.h"

@implementation ConformsToProtocol
- (NSString *)requiredMethod {
  return @"required";
}
- (int)optionalMethod {
  return self.intProperty;
}
@end

int main(void) {
  ConformsToProtocol *object = [[ConformsToProtocol alloc] init];
  object.intProperty = 5;
  id<TestProtocol> as_id = object;
  NSObject<TestProtocol> *as_nsobject = object;
  return [as_id optionalMethod] +
         (int)[as_nsobject requiredMethod].length; // break here
}
