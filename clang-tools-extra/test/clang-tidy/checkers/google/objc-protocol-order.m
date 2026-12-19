// RUN: %check_clang_tidy %s google-objc-protocol-order %t

@protocol AlphaProtocol
@end

@protocol BetaProtocol
@end

@protocol GammaProtocol
@end

@interface BaseClass
@end

// Already sorted: no warning.
@interface SortedClass : BaseClass <AlphaProtocol, BetaProtocol, GammaProtocol>
@end

// Single protocol: no warning.
@interface SingleProtocolClass : BaseClass <GammaProtocol>
@end

// Unsorted interface protocols.
@interface UnsortedClass : BaseClass <GammaProtocol, AlphaProtocol, BetaProtocol>
// CHECK-MESSAGES: :[[@LINE-1]]:39: warning: protocol list is not sorted alphabetically [google-objc-protocol-order]
// CHECK-FIXES: @interface UnsortedClass : BaseClass <AlphaProtocol, BetaProtocol, GammaProtocol>
@end

// Unsorted class extension protocols.
@interface UnsortedClass () <GammaProtocol, AlphaProtocol>
// CHECK-MESSAGES: :[[@LINE-1]]:30: warning: protocol list is not sorted alphabetically [google-objc-protocol-order]
// CHECK-FIXES: @interface UnsortedClass () <AlphaProtocol, GammaProtocol>
@end

// Unsorted category protocols.
@interface UnsortedClass (MyCategory) <BetaProtocol, AlphaProtocol>
// CHECK-MESSAGES: :[[@LINE-1]]:40: warning: protocol list is not sorted alphabetically [google-objc-protocol-order]
// CHECK-FIXES: @interface UnsortedClass (MyCategory) <AlphaProtocol, BetaProtocol>
@end

// Unsorted protocol inheritance.
@protocol DerivedProtocol <GammaProtocol, BetaProtocol, AlphaProtocol>
// CHECK-MESSAGES: :[[@LINE-1]]:28: warning: protocol list is not sorted alphabetically [google-objc-protocol-order]
// CHECK-FIXES: @protocol DerivedProtocol <AlphaProtocol, BetaProtocol, GammaProtocol>
@end

// Multiline protocol list preserves formatting.
@interface MultilineClass : BaseClass <
    GammaProtocol,
    AlphaProtocol,
    BetaProtocol>
// CHECK-MESSAGES: :[[@LINE-3]]:5: warning: protocol list is not sorted alphabetically [google-objc-protocol-order]
// CHECK-FIXES: @interface MultilineClass : BaseClass <
// CHECK-FIXES-NEXT:     AlphaProtocol,
// CHECK-FIXES-NEXT:     BetaProtocol,
// CHECK-FIXES-NEXT:     GammaProtocol>
@end
