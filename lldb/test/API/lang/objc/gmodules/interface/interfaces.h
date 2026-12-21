#import <Foundation/Foundation.h>

@interface BaseClass : NSObject {
@public
  int _baseIvar;
}
@property(nonatomic) int baseIvar;
@property(nonatomic, copy) NSString *stringProperty;
- (int)overriddenMethod;
@end

@interface DerivedClass : BaseClass
@property(nonatomic) int derivedProperty;
@end

@interface ImplementedElsewhere : NSObject
@property(nonatomic) int value;
@end

ImplementedElsewhere *make_implemented_elsewhere(void);
