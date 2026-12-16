#import "Foo.h"

@implementation Foo (NoDebugInfo)
- (NSString *)categoryProperty {
  return @"category";
}
@end
