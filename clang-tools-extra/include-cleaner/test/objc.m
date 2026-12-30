#import "objc_class.h"
#import "framework_wrapper.h" // Provides <Foo/Bar.h> transitively
#import "foobar.h" // Provides foo() transitively

@compatibility_alias MyAlias MyClass;

@implementation MyClass
+ (id)alloc { return 0; }
- (id)init { return self; }
- (void)doSomething {}
@end

void test() {
  MyClass *obj = [[MyClass alloc] init];
  MyAlias *obj2 = [[MyAlias alloc] init];
  [obj doSomething];
  foo_framework();
  int x = foo();
}

// RUN: clang-include-cleaner -print=changes %s -- -I%S/Inputs/ -F%S/Inputs/Frameworks/ | FileCheck --check-prefix=CHANGE %s
// CHANGE: - "framework_wrapper.h"
// CHANGE-NEXT: - "foobar.h"
// CHANGE-NEXT: + "foo.h"
// CHANGE-NEXT: + <Foo/Foo.h>

// RUN: clang-include-cleaner -print %s -- -I%S/Inputs/ -F%S/Inputs/Frameworks/ | FileCheck --match-full-lines --check-prefix=PRINT %s
// PRINT: #include "foo.h"
// PRINT-NEXT: #import "objc_class.h"
// PRINT-NEXT: #include <Foo/Foo.h>
// PRINT-NOT: {{^}}#import "foobar.h"{{$}}
// PRINT-NOT: {{^}}#import "framework_wrapper.h"{{$}}
