#import <Foundation/Foundation.h>

@interface Foo : NSObject
@property(copy) NSString *debugInfoProperty;
@end

@interface Foo (NoDebugInfo)
@property(readonly) NSString *categoryProperty;
@end
