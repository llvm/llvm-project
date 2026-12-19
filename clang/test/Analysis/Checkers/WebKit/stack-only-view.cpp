// RUN: %clang_analyze_cc1 -analyzer-checker=alpha.webkit.NoUncheckedPtrMemberChecker,alpha.webkit.UncheckedCallArgsChecker,alpha.webkit.UncheckedLocalVarsChecker,alpha.webkit.UncheckedLambdaCapturesChecker -verify %s

#include "mock-types.h"

#define LIFETIME_BOUND [[clang::lifetimebound]]
#define FORBID_HEAP_ALLOCATION \
private: \
    void* operator new(__SIZE_TYPE__) = delete; \
    void* operator new[](__SIZE_TYPE__) = delete; \
public:

CheckedObj* provide();
void someFunction();
void consume(const CheckedObj&);
int nontrivialRead(const CheckedObj&);

// A stack-only view split across a base and a derived class.
class ViewBase {
    FORBID_HEAP_ALLOCATION
public:
    const CheckedObj& object() const LIFETIME_BOUND { return m_object; }
protected:
    ViewBase(const CheckedObj& object LIFETIME_BOUND) : m_object(object) { }
    const CheckedObj& m_object;
};

class View final : public ViewBase {
public:
    explicit View(const CheckedObj& object LIFETIME_BOUND) : ViewBase(object) { }
    int value() const { return nontrivialRead(m_object); }
    void touch() const { m_object.constMethod(); }
    int operator()() const { return nontrivialRead(m_object); }
    View copyOfThis() const { View copy = *this; someFunction(); copy.value(); return copy; }
    const CheckedObj& m_public { m_object };
};

void useView(const View&);
void useViewByValue(View);

// Heap-allocatable classes holding references are still reported.
class HeapView {
public:
    explicit HeapView(const CheckedObj& object) : m_object(object) { }
    const CheckedObj& m_object;
// expected-warning@-1{{Member variable 'm_object' (of 'HeapView') is a reference to CheckedPtr-capable type 'CheckedObj'}}
};

// Forbidding heap allocation on a polymorphic class does not make it
// stack-only: such classes are abstract bases of heap-allocated subclasses.
class PolymorphicBase {
    FORBID_HEAP_ALLOCATION
public:
    virtual ~PolymorphicBase();
    explicit PolymorphicBase(CheckedObj& object) : m_object(object) { }
    CheckedObj& m_object;
// expected-warning@-1{{Member variable 'm_object' (of 'PolymorphicBase') is a reference to CheckedPtr-capable type 'CheckedObj'}}
};

// Deleting only the scalar operator new does not make a class stack-only.
class OnlyScalarNewDeleted {
    void* operator new(__SIZE_TYPE__) = delete;
public:
    explicit OnlyScalarNewDeleted(CheckedObj& object) : m_object(object) { }
    CheckedObj& m_object;
// expected-warning@-1{{Member variable 'm_object' (of 'OnlyScalarNewDeleted') is a reference to CheckedPtr-capable type 'CheckedObj'}}
};

// A view must not be embedded in, or be a base of, a heap-allocatable class.
struct HoldsView {
    View m_view;
// expected-warning@-1{{Member variable 'm_view' (of 'HoldsView') is a stack-only 'View' whose member 'm_public' is a reference to CheckedPtr-capable type 'CheckedObj'}}
};

struct HoldsViewArray {
    View m_views[2];
// expected-warning@-1{{Member variable 'm_views' (of 'HoldsViewArray') is a stack-only 'View' whose member 'm_public' is a reference to CheckedPtr-capable type 'CheckedObj'}}
};

class HeapDerived : public ViewBase {
// expected-warning@-1{{Class 'HeapDerived' can be heap-allocated but derives from stack-only 'ViewBase' whose member 'm_object' is a reference to CheckedPtr-capable type 'CheckedObj'}}
public:
    void* operator new(__SIZE_TYPE__ size) { return ::operator new(size); }
    explicit HeapDerived(const CheckedObj& object) : ViewBase(object) { }
};

// A view embedded in another view.
class OuterView {
    FORBID_HEAP_ALLOCATION
public:
    explicit OuterView(View inner LIFETIME_BOUND) : m_inner(inner) { }
    int run() const { return m_inner.value(); }
    View m_inner;
};

struct HoldsOuterView {
    OuterView m_outer;
// expected-warning@-1{{Member variable 'm_outer' (of 'HoldsOuterView') is a stack-only 'OuterView' whose member 'm_public' is a reference to CheckedPtr-capable type 'CheckedObj'}}
};

struct CheckedObjWithView : CheckedObj {
    View view() const LIFETIME_BOUND { return View { *this }; }
    View viewNoLifetimeBound() const { return View { *this }; }
};
CheckedObjWithView* provideWithView();
View* provideViewPointer();

void localFromParameter(const CheckedObj& object)
{
    View view { object };
    someFunction();
    view.value();
}

void localFromEarlierGuard()
{
    CheckedPtr<CheckedObj> guard = provide();
    View view { *guard };
    someFunction();
    view.value();
}

void localFromMutatedGuard()
{
    CheckedPtr<CheckedObj> guard = provide();
    View view { *guard };
// expected-warning@-1{{Local variable 'view' is a raw reference to CheckedPtr-capable type 'CheckedObj'}}
    guard = nullptr;
    someFunction();
    view.value();
}

void staticLocalFromGuard()
{
    CheckedPtr<CheckedObj> guard = provide();
    static View view { *guard };
// expected-warning@-1{{Static local variable 'view' is a stack-only view 'View' with static storage}}
    someFunction();
    view.value();
}

void localFromRawSource()
{
    View view { *provide() };
// expected-warning@-1{{Local variable 'view' is a raw reference to CheckedPtr-capable type 'CheckedObj'}}
    someFunction();
    view.value();
}

void rawReferenceLocalFromRawSource()
{
    CheckedObj& ref = *provide();
// expected-warning@-1{{Local variable 'ref' is a raw reference to CheckedPtr-capable type 'CheckedObj'}}
    someFunction();
    consume(ref);
}

void localFromTemporaryGuard()
{
    View view { *CheckedPtr<CheckedObj>(provide()) };
// expected-warning@-1{{Local variable 'view' is a raw reference to CheckedPtr-capable type 'CheckedObj'}}
    someFunction();
    view.value();
}

void localFromConditional(bool condition)
{
    CheckedPtr<CheckedObj> guard = provide();
    View view { condition ? *guard : *provide() };
// expected-warning@-1{{Local variable 'view' is a raw reference to CheckedPtr-capable type 'CheckedObj'}}
    someFunction();
    view.value();
}

void localFromConditionalOfViews(bool condition, const View& a, const View& b)
{
    View view = condition ? a : b;
    someFunction();
    view.value();
}

void localFromAccessor(const CheckedObjWithView& object)
{
    auto view = object.view();
    someFunction();
    view.value();
}

void localFromAccessorOnRawSource()
{
    auto view = provideWithView()->view();
// expected-warning@-1{{Local variable 'view' is a raw pointer to CheckedPtr-capable type 'CheckedObjWithView'}}
    someFunction();
    view.value();
}

void localFromUnannotatedAccessor(const CheckedObjWithView& object)
{
    auto view = object.viewNoLifetimeBound();
// expected-warning@-1{{Local variable 'view' is a stack-only view 'View' whose referents cannot be determined}}
    someFunction();
    view.value();
}

void localCopiesAndMoves(const CheckedObj& object)
{
    View view { object };
    View copy = view;
    View moved = std::move(copy);
    someFunction();
    moved.value();
}

void localMoveOfTemporary()
{
    View view = std::move(View { *provide() });
// expected-warning@-1{{Local variable 'view' is a raw reference to CheckedPtr-capable type 'CheckedObj'}}
// expected-warning@-2{{Function argument '*provide()' (parameter 't' to 'std::move<View>') is a raw reference to CheckedPtr-capable type 'CheckedObj'}}
    someFunction();
    view.value();
}

void localReferenceToTemporary()
{
    const View& view = View { *provide() };
// expected-warning@-1{{Local variable 'view' is a raw reference to CheckedPtr-capable type 'CheckedObj'}}
    someFunction();
    view.value();
}

void localNestedView()
{
    OuterView outer { View { *provide() } };
// expected-warning@-1{{Local variable 'outer' is a raw reference to CheckedPtr-capable type 'CheckedObj'}}
    someFunction();
    outer.run();
}

void localPointerToView(const CheckedObj& object)
{
    View view { object };
    View* pointer = &view;
    someFunction();
    pointer->value();
    View* unknown = provideViewPointer();
// expected-warning@-1{{Local variable 'unknown' is a pointer to stack-only view 'View' whose referents cannot be determined}}
    someFunction();
    unknown->value();
}

void localReadsFromView(const View& view)
{
    const CheckedObj& fromMember = view.m_public;
    const CheckedObj& fromAccessor = view.object();
    someFunction();
    consume(fromMember);
    consume(fromAccessor);
}

void localReadsFromTemporaryView()
{
    const CheckedObj& fromMember = View { *provide() }.m_public;
// expected-warning@-1{{Local variable 'fromMember' is a raw reference to CheckedPtr-capable type 'CheckedObj'}}
    someFunction();
    consume(fromMember);
}

void temporaries(const CheckedObj& object, const CheckedObjWithView& withView)
{
    View { object }.value();
    useView(View { object });
    withView.view().value();
    nontrivialRead(View { object }.object());

    View { *provide() }.value();
// expected-warning@-1{{Function argument '*provide()' (to 'View::value') is a raw reference to CheckedPtr-capable type 'CheckedObj'}}
    View { *provide() }();
// expected-warning@-1{{Function argument '*provide()' (to 'View::operator()') is a raw reference to CheckedPtr-capable type 'CheckedObj'}}
    useView(View { *provide() });
// expected-warning@-1{{Function argument '*provide()' (to 'useView') is a raw reference to CheckedPtr-capable type 'CheckedObj'}}
    useViewByValue(View { *provide() });
// expected-warning@-1{{Function argument '*provide()' (to 'useViewByValue') is a raw reference to CheckedPtr-capable type 'CheckedObj'}}
    provideWithView()->view().value();
// expected-warning@-1{{Function argument 'provideWithView()' (to 'View::value') is a raw pointer to CheckedPtr-capable type 'CheckedObjWithView'}}
    withView.viewNoLifetimeBound().value();
// expected-warning@-1{{Function argument 'withView.viewNoLifetimeBound()' (parameter 'this' to 'View::value') is a stack-only view 'View' whose referents cannot be determined}}
    nontrivialRead(View { *provide() }.m_public);
// expected-warning@-1{{Function argument 'View{*provide()}.m_public' (to 'nontrivialRead') is a raw reference to CheckedPtr-capable type 'CheckedObj'}}
    nontrivialRead(View { *provide() }.object());
// expected-warning@-1{{Function argument 'View{*provide()}.object()' (to 'nontrivialRead') is a raw reference to CheckedPtr-capable type 'CheckedObj'}}
    OuterView { View { *provide() } }.run();
// expected-warning@-1{{Function argument '*provide()' (to 'OuterView::run') is a raw reference to CheckedPtr-capable type 'CheckedObj'}}
}

void readsFromParameterView(const View& view)
{
    nontrivialRead(view.m_public);
    nontrivialRead(view.object());
    consume(view.object());
}

CheckedObj& singleton();
void usePointer(View*);

void nullPointersToViews()
{
    View* pointer = nullptr;
    someFunction();
    usePointer(nullptr);
    usePointer(pointer);
}

void dereferenceCheckedPointer(const CheckedObj& object)
{
    View view { object };
    View* pointer = &view;
    someFunction();
    useView(*pointer);
    (*pointer).value();
    View copy = *pointer;
    someFunction();
    copy.value();
}

void reassignedPointerParameter(View* pointer)
{
    pointer = provideViewPointer();
// expected-warning@-1{{Parameter 'pointer' is a pointer to stack-only view 'View' whose referents cannot be determined}}
    someFunction();
    pointer->value();
}

void staticViews(const CheckedObj& object)
{
    View view { object };
    static View copy = view;
// expected-warning@-1{{Static local variable 'copy' is a stack-only view 'View' with static storage}}
    static View fromParameter { object };
// expected-warning@-1{{Static local variable 'fromParameter' is a stack-only view 'View' with static storage}}
    static View* pointer = &view;
// expected-warning@-1{{Static local variable 'pointer' is a pointer to stack-only view 'View' with static storage}}
    someFunction();
    copy.value();
    fromParameter.value();
    pointer->value();
}

// A stack-only class that holds no reference is an ordinary source.
struct StackOnlyToken {
    FORBID_HEAP_ALLOCATION
    explicit StackOnlyToken(int value) : m_value(value) { }
    View makeView() const LIFETIME_BOUND { return View { singleton() }; }
    int m_value;
};

struct HoldsToken {
    StackOnlyToken m_token { 1 };
};

void viewFromToken(const HoldsToken& holder)
{
    auto view = holder.m_token.makeView();
    someFunction();
    view.value();
}

// Whoever constructs a view vouches for its [[clang::lifetimebound]] arguments,
// so the view must not refer to anything else.
class MisinitializedView {
    FORBID_HEAP_ALLOCATION
public:
    explicit MisinitializedView(const CheckedObj& object LIFETIME_BOUND) : m_object(*provide()) { (void)object; }
// expected-warning@-1{{Member 'm_object' of stack-only view 'MisinitializedView' is not initialized from [[clang::lifetimebound]] parameters}}
    MisinitializedView(const CheckedObj& first LIFETIME_BOUND, const CheckedObj& second) : m_object(first), m_other(second) { }
// expected-warning@-1{{Member 'm_other' of stack-only view 'MisinitializedView' is not initialized from [[clang::lifetimebound]] parameters}}
    const CheckedObj& m_object;
    const CheckedObj& m_other { m_object };
};

class DerivedView : public ViewBase {
public:
    explicit DerivedView(const CheckedObj& object LIFETIME_BOUND) : ViewBase(object) { }
    explicit DerivedView(int) : ViewBase(*provide()) { }
// expected-warning@-1{{Base of stack-only view 'DerivedView' is not initialized from [[clang::lifetimebound]] parameters}}
};

class ViewOfView {
    FORBID_HEAP_ALLOCATION
public:
    explicit ViewOfView(const View& view LIFETIME_BOUND) : m_view(view) { }
    explicit ViewOfView(const CheckedObj& object) : m_view(View { object }) { }
// expected-warning@-1{{Member 'm_view' of stack-only view 'ViewOfView' is not initialized from [[clang::lifetimebound]] parameters}}
    View m_view;
};

// A reference member that holds nothing the checker tracks does not vouch for
// what is reached through it.
struct Indirect {
    CheckedObj object;
};

class ViewThroughIndirect {
    FORBID_HEAP_ALLOCATION
public:
    explicit ViewThroughIndirect(const Indirect& indirect) : m_indirect(indirect), m_object(m_indirect.object) { }
// expected-warning@-1{{Member 'm_object' of stack-only view 'ViewThroughIndirect' is not initialized from [[clang::lifetimebound]] parameters}}
    const Indirect& m_indirect;
    const CheckedObj& m_object;
};

class ArrayOfViews {
    FORBID_HEAP_ALLOCATION
public:
    ArrayOfViews(const CheckedObj& first LIFETIME_BOUND, const CheckedObj& second) : m_views { View { first }, View { second } } { }
// expected-warning@-1{{Member 'm_views' of stack-only view 'ArrayOfViews' is not initialized from [[clang::lifetimebound]] parameters}}
    View m_views[2];
};

class DelegatingView {
    FORBID_HEAP_ALLOCATION
public:
    explicit DelegatingView(const CheckedObj& object LIFETIME_BOUND) : m_object(object) { }
    DelegatingView() : DelegatingView(*provide()) { }
// expected-warning@-1{{Constructor of stack-only view 'DelegatingView' delegates with arguments that are not [[clang::lifetimebound]] parameters}}
    const CheckedObj& m_object;
};

void escape(WTF::Function<void()>&&);
void noEscape([[clang::noescape]] WTF::Function<void()>&&);

void lambdaCaptures(const CheckedObj& object, const View& viewReference, View* viewPointer)
{
    View view { object };
    escape([view] { view.value(); });
// expected-warning@-1{{Captured variable 'view' is a stack-only 'View' whose member 'm_public' is a reference to CheckedPtr-capable type 'CheckedObj'}}
    escape([&view] { view.value(); });
// expected-warning@-1{{Captured variable 'view' is a stack-only 'View' whose member 'm_public' is a reference to CheckedPtr-capable type 'CheckedObj'}}
    escape([=] { view.value(); });
// expected-warning@-1{{Implicitly captured variable 'view' is a stack-only 'View' whose member 'm_public' is a reference to CheckedPtr-capable type 'CheckedObj'}}
    escape([viewReference] { viewReference.value(); });
// expected-warning@-1{{Captured variable 'viewReference' is a stack-only 'View' whose member 'm_public' is a reference to CheckedPtr-capable type 'CheckedObj'}}
    escape([viewPointer] { viewPointer->value(); });
// expected-warning@-1{{Captured variable 'viewPointer' points to stack-only 'View' whose member 'm_public' is a reference to CheckedPtr-capable type 'CheckedObj'}}
    escape([copy = View { object }] { copy.value(); });
// expected-warning@-1{{Captured variable 'copy' is a stack-only 'View' whose member 'm_public' is a reference to CheckedPtr-capable type 'CheckedObj'}}
    noEscape([view] { view.value(); });
    [view] { view.value(); }();
}

struct ViewMethods : ViewBase {
    explicit ViewMethods(const CheckedObj& object LIFETIME_BOUND) : ViewBase(object) { }
    void schedule() const
    {
        escape([this] { nontrivialRead(m_object); });
// expected-warning@-1{{Captured 'this' points to stack-only 'ViewMethods' whose member 'm_object' is a reference to CheckedPtr-capable type 'CheckedObj'}}
        escape([*this] { nontrivialRead(m_object); });
// expected-warning@-1{{Captured '*this' is a stack-only 'ViewMethods' whose member 'm_object' is a reference to CheckedPtr-capable type 'CheckedObj'}}
        noEscape([this] { nontrivialRead(m_object); });
    }
};

// A suppressed reference member was vouched for by its author, so it does not
// make the class a view.
class SuppressedReference {
    FORBID_HEAP_ALLOCATION
public:
    explicit SuppressedReference(const CheckedObj& object) : m_object(object) { }
    [[clang::suppress]] const CheckedObj& m_object;
};

void useSuppressed()
{
    SuppressedReference holder { *provide() };
    someFunction();
}

// A pointer to another view, such as an enclosing scope, is not a view member.
class ScopeChain {
    FORBID_HEAP_ALLOCATION
public:
    explicit ScopeChain(const CheckedObj& object LIFETIME_BOUND) : m_object(object), m_previous(s_current) { s_current = this; }
    ~ScopeChain() { s_current = m_previous; }
    const CheckedObj& m_object;
    ScopeChain* m_previous;
    static ScopeChain* s_current;
};

// A view must not launder a reference held by an object the checker does not
// track: call sites only vouch for checkable arguments and views.
struct Untracked {
    const CheckedObj& object;
// expected-warning@-1{{Member variable 'object' (of 'Untracked') is a reference to CheckedPtr-capable type 'CheckedObj'}}
    const CheckedObj& get() const LIFETIME_BOUND { return object; }
};

class LaunderingView {
    FORBID_HEAP_ALLOCATION
public:
    explicit LaunderingView(const Untracked& untracked LIFETIME_BOUND) : m_object(untracked.object) { }
// expected-warning@-1{{Member 'm_object' of stack-only view 'LaunderingView' is not initialized from [[clang::lifetimebound]] parameters}}
    LaunderingView(const Untracked& untracked LIFETIME_BOUND, int) : m_object(untracked.get()) { }
// expected-warning@-1{{Member 'm_object' of stack-only view 'LaunderingView' is not initialized from [[clang::lifetimebound]] parameters}}
    const CheckedObj& m_object;
};

// A view's own delegating initializer is checked against the constructor's
// [[clang::lifetimebound]] parameters, not as a call argument.
struct ObjectWithStyle : CheckedObj {
    const CheckedObj& style() const LIFETIME_BOUND;
};

class DelegatesThroughAccessor {
    FORBID_HEAP_ALLOCATION
public:
    explicit DelegatesThroughAccessor(const ObjectWithStyle& object LIFETIME_BOUND) : DelegatesThroughAccessor(object, object.style()) { }
    DelegatesThroughAccessor(const ObjectWithStyle& object LIFETIME_BOUND, const CheckedObj& style LIFETIME_BOUND) : m_object(object), m_style(style) { nontrivialRead(m_style); }
    const CheckedObj& m_object;
    const CheckedObj& m_style;
};

// A pointer that is itself const is a nullable reference: it can hold what a
// view refers to. A reseatable pointer cannot.
class HandleView {
    FORBID_HEAP_ALLOCATION
public:
    HandleView(const CheckedObj& object LIFETIME_BOUND, const CheckedObj* parent LIFETIME_BOUND) : m_object(object), m_parent(parent) { }
    const CheckedObj& object() const LIFETIME_BOUND { return m_object; }
    const CheckedObj& parent() const LIFETIME_BOUND { return *m_parent; }
    const CheckedObj& m_object;
    const CheckedObj* const m_parent;
    const CheckedObj* m_reseatable { nullptr };
// expected-warning@-1{{Member variable 'm_reseatable' (of 'HandleView') is a raw pointer to CheckedPtr-capable type 'CheckedObj'}}
};

class HandleIterator {
    FORBID_HEAP_ALLOCATION
public:
    HandleView operator*() const LIFETIME_BOUND { return HandleView { *m_object, m_parent.get() }; }
    HandleIterator& operator++();
private:
    CheckedPtr<CheckedObj> m_object;
    CheckedPtr<CheckedObj> m_parent;
};

class HandlePainter {
    FORBID_HEAP_ALLOCATION
public:
    explicit HandlePainter(const HandleView& handle LIFETIME_BOUND) : m_object(handle.object()), m_parent(handle.m_parent) { }
    int paint() const { return nontrivialRead(m_object); }
    const CheckedObj& m_object;
    const CheckedObj* const m_parent;
};

void paintHandles(const HandleIterator& iterator)
{
    auto handle = *iterator;
    HandlePainter painter { handle };
    someFunction();
    painter.paint();
    nontrivialRead(handle.parent());
    HandlePainter { *iterator }.paint();
}

// A view parameter needs no [[clang::lifetimebound]]: the caller vouches for
// what the view refers to, and the attribute would bind the result to the
// view object instead.
class PainterOfHandle {
    FORBID_HEAP_ALLOCATION
public:
    explicit PainterOfHandle(const HandleView& handle) : m_handle(handle), m_object(handle.object()) { }
    int paint() const { return nontrivialRead(m_object); }
    const HandleView m_handle;
    const CheckedObj& m_object;
};

void paintWithHandleParameter(const HandleIterator& iterator, const CheckedObj& object)
{
    PainterOfHandle painter { *iterator };
    someFunction();
    painter.paint();
    PainterOfHandle fromRaw { HandleView { *provide(), nullptr } };
// expected-warning@-1{{Local variable 'fromRaw' is a raw reference to CheckedPtr-capable type 'CheckedObj'}}
    someFunction();
    fromRaw.paint();
    (void)object;
}
