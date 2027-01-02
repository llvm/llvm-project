// RUN: %clang_cc1 -fsyntax-only -verify -Wthread-safety -Wdirect-ivar-access -Wno-objc-root-class %s
// RUN: %clang_cc1 -fsyntax-only -verify -fexperimental-late-parse-attributes -Wthread-safety -Wdirect-ivar-access -Wno-objc-root-class %s

#define CAPABILITY(x) __attribute__((capability(x)))
#define SCOPED_CAPABILITY __attribute__((scoped_lockable))
#define REQUIRES(...) __attribute__((requires_capability(__VA_ARGS__)))
#define ACQUIRE(...) __attribute__((acquire_capability(__VA_ARGS__)))
#define RELEASE(...) __attribute__((release_capability(__VA_ARGS__)))

struct CAPABILITY("mutex") Mutex {};

class SCOPED_CAPABILITY ScopedLock {
public:
  ScopedLock(Mutex &m) ACQUIRE(m);
  ~ScopedLock() RELEASE();
};

// Resolving a bare pseudo-object property expression (self.prop) in a
// thread-safety attribute must stay in an unevaluated context, matching
// [self prop] and !self.prop (must not ODR-use or instantiate ~TplMu()).
template <typename T>
struct CAPABILITY("mutex") TplMu {
  TplMu() = default;
  const TplMu &operator!() const;
  ~TplMu() {
    static_assert(sizeof(T) == 0, "destructor must not be instantiated");
  }
};

@interface UnevaluatedPropTest
@property (nonatomic, readonly) TplMu<int> prop1;
@property (nonatomic, readonly) TplMu<char> prop2;
@property (nonatomic, readonly) TplMu<short> prop3;
- (void)msgGetter REQUIRES([self prop1]);
- (void)negPropGetter REQUIRES(!self.prop2);
- (void)barePropGetter REQUIRES(self.prop3);
@end

// Objective-C++ late-parsed method parameter attributes on scoped_lockable
// references and function pointers.
@interface ObjCXXParamAttrTest {
  Mutex _mu;
}
- (void)withScopedSelf:(ScopedLock &) ACQUIRE(self->_mu) lock;
- (void)withScopedBare:(ScopedLock &) ACQUIRE(_mu) lock;
- (void)withScopedForwardProp:(ScopedLock &) ACQUIRE(self.laterProp) lock;
- (void)withScopedSibling:(ScopedLock &) ACQUIRE(m) lock mutex:(Mutex &)m;
- (void)withCallback:(void (*)(Mutex *p)) REQUIRES(p) cb;
- (void)withCallbackSelf:(void (*)(void)) REQUIRES(self->_mu) cb;
- (void)withBadRef:(int &) ACQUIRE(_mu) x; // expected-warning{{'acquire_capability' attribute applies to function parameters only if their type is a function pointer or a reference to a 'scoped_lockable'-annotated type}}
@property (nonatomic, readonly) Mutex *laterProp;
@end

// Objective-C++ references to Objective-C capability pointers (e.g. ObjCMutex *&)
// resolve through getObjCInterfaceDecl for ParamIdx and acquired_after checks.
CAPABILITY("mutex")
@interface ObjCCapRefTest
- (void)lock ACQUIRE();
- (void)unlock RELEASE();
@end

void acquireObjCCapRefIdx(ObjCCapRefTest *&ref) ACQUIRE(1);
void acquireObjCCapConstRefIdx(ObjCCapRefTest *const &ref) ACQUIRE(1);

struct ObjCCapRefHolder {
  ObjCCapRefTest *&lock1;
  ObjCCapRefTest *&lock2 __attribute__((acquired_after(lock1)));
};
