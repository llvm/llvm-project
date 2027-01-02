#import "categories.h"

@interface ClassWithCategory () {
@public
  int _extensionIvar;
}
@property(nonatomic) int extensionProperty;
@end

@implementation ClassWithCategory
@end

@implementation ClassWithCategory (TestCategory)
- (int)categoryMethod {
  return self.mainProperty + 1;
}
@end

@implementation NSString (TestCategory)
- (NSString *)categoryMethodOnNSString {
  return [self uppercaseString];
}
@end

int main(void) {
  ClassWithCategory *object = [[ClassWithCategory alloc] init];
  object.mainProperty = 100;
  object.extensionProperty = 5;
  object->_extensionIvar = 6;
  NSString *string = @"hello";
  return [object categoryMethod] +
         (int)[string categoryMethodOnNSString].length; // break here
}
