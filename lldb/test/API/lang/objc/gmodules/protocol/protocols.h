#import <Foundation/Foundation.h>

@protocol TestProtocol
- (NSString *)requiredMethod;
@optional
- (int)optionalMethod;
@end

@interface ConformsToProtocol : NSObject <TestProtocol>
@property(nonatomic) int intProperty;
@end
