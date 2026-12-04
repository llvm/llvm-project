#import <Foundation/Foundation.h>

@interface ClassWithCategory : NSObject
@property(nonatomic) int mainProperty;
@end

@interface ClassWithCategory (TestCategory)
- (int)categoryMethod;
@end

@interface NSString (TestCategory)
- (NSString *)categoryMethodOnNSString;
@end
