#import "interfaces.h"

@implementation ImplementedElsewhere
@end

ImplementedElsewhere *make_implemented_elsewhere(void) {
  ImplementedElsewhere *object = [[ImplementedElsewhere alloc] init];
  object.value = 11;
  return object;
}
