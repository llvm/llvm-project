#import "interfaces.h"

@implementation BaseClass
- (int)overriddenMethod {
  return _baseIvar;
}
@end

@implementation DerivedClass
- (int)overriddenMethod {
  return 4 * self.derivedProperty;
}
@end

int main(void) {
  DerivedClass *derived = [[DerivedClass alloc] init];
  derived.baseIvar = 4;
  derived.derivedProperty = 3;
  derived.stringProperty = @"string";
  BaseClass *base = derived;
  ImplementedElsewhere *elsewhere = make_implemented_elsewhere();
  return [base overriddenMethod] + elsewhere.value; // break here
}
