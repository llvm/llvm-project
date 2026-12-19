// RUN: %clang_analyze_cc1 -analyzer-checker=alpha.webkit.UnborrowedLocalVarsChecker,alpha.webkit.UnborrowedCallArgsChecker,alpha.webkit.UnborrowedLambdaCapturesChecker -verify %s

#include "mock-canborrow.h"

#define FORBID_HEAP_ALLOCATION \
private: \
    void* operator new(__SIZE_TYPE__) = delete; \
    void* operator new[](__SIZE_TYPE__) = delete; \
public:

void use(char&);
void someFunction();

class StackHelper {
    FORBID_HEAP_ALLOCATION
public:
    explicit StackHelper(Vector<char>& vector) : m_vector(vector) { }
    Vector<char>& vector() const LIFETIME_BOUND { return m_vector; }
    void bad() {
        char& c = m_vector[0];
// expected-warning@-1{{Local variable 'c' is a loan on CanBorrow type 'Vector<char>' that is not guarded by const or a Borrow}}
        m_vector.append('x');
        use(c);
    }
    // Not reported: the loan is traced to the LIFETIME_BOUND receiver, and
    // StackHelper itself is not CanBorrow. Stack-only views do not change this.
    void bad2() {
        char& c = vector()[0];
        m_vector.append('x');
        use(c);
    }
    Vector<char>& m_vector;
};

void helperWithoutLifetimeBound(Vector<char>& vector)
{
    StackHelper helper(vector);
    someFunction();
    helper.bad();
}
