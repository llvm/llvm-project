// RUN: %clang_analyze_cc1 -analyzer-checker=webkit.NoUncountedMemberChecker,alpha.webkit.UncountedCallArgsChecker,alpha.webkit.UncountedLocalVarsChecker,webkit.UncountedLambdaCapturesChecker -verify %s

#include "mock-types.h"

#define LIFETIME_BOUND [[clang::lifetimebound]]
#define FORBID_HEAP_ALLOCATION \
private: \
    void* operator new(__SIZE_TYPE__) = delete; \
    void* operator new[](__SIZE_TYPE__) = delete; \
public:

RefCountable* provide();
void someFunction();
void consume(RefCountable&);

class RefView {
    FORBID_HEAP_ALLOCATION
public:
    explicit RefView(RefCountable& object LIFETIME_BOUND) : m_object(object) { }
    void run() const { consume(m_object); }
    RefCountable& m_object;
};

struct HoldsRefView {
    RefView m_view;
// expected-warning@-1{{Member variable 'm_view' (of 'HoldsRefView') is a stack-only 'RefView' whose member 'm_object' is a reference to RefPtr-capable type 'RefCountable'}}
};

void fromParameter(RefCountable& object)
{
    RefView view { object };
    someFunction();
    view.run();
}

void fromEarlierGuard()
{
    RefPtr<RefCountable> guard = provide();
    RefView view { *guard };
    someFunction();
    view.run();
}

void fromRawSource()
{
    RefView view { *provide() };
// expected-warning@-1{{Local variable 'view' is a raw reference to RefPtr-capable type 'RefCountable'}}
    someFunction();
    view.run();
}

void temporaryFromRawSource()
{
    RefView { *provide() }.run();
// expected-warning@-1{{Function argument '*provide()' (to 'RefView::run') is a raw reference to RefPtr-capable type 'RefCountable'}}
}

void escape(WTF::Function<void()>&&);

void lambdaCapture(RefCountable& object)
{
    RefView view { object };
    escape([view] { view.run(); });
// expected-warning@-1{{Captured variable 'view' is a stack-only 'RefView' whose member 'm_object' is a reference to RefPtr-capable type 'RefCountable'}}
}
