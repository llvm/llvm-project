// RUN: %check_clang_tidy -std=c++20-or-later %s modernize-use-integer-sign-comparison %t

// CHECK-FIXES: #include <utility>

// The code that triggers the check
#define MAX_MACRO(a, b) (a < b) ? b : a

unsigned int FuncParameters(int bla) {
    unsigned int result = 0;
    if (result == bla)
        return 0;
// CHECK-MESSAGES: :[[@LINE-2]]:9: warning: comparison between 'signed' and 'unsigned' integers [modernize-use-integer-sign-comparison]
// CHECK-FIXES: if (std::cmp_equal(result , bla))

    return 1;
}

template <typename T>
void TemplateFuncParameter(T val) {
    unsigned long uL = 0;
    if (val >= uL)
        return;
// CHECK-MESSAGES-NOT: warning:
}

template <typename T1, typename T2>
int TemplateFuncParameters(T1 val1, T2 val2) {
    if (val1 >= val2)
        return 0;
// CHECK-MESSAGES-NOT: warning:
    return 1;
}

int AllComparisons() {
    unsigned int uVar = 42;
    unsigned short uArray[7] = {0, 1, 2, 3, 9, 7, 9};

    int sVar = -42;
    short sArray[7] = {-1, -2, -8, -94, -5, -4, -6};

    enum INT_TEST {
      VAL1 = 0,
      VAL2 = -1
    };

    char ch = 'a';
    unsigned char uCh = 'a';
    signed char sCh = 'a';
    bool bln = false;

    if (bln == sVar)
      return 0;
// CHECK-MESSAGES-NOT: warning:

    if (ch > uCh)
      return 0;
// CHECK-MESSAGES-NOT: warning:

    if (sVar <= INT_TEST::VAL2)
      return 0;
// CHECK-MESSAGES-NOT: warning:

    if (uCh < sCh)
      return -1;
// CHECK-MESSAGES: :[[@LINE-2]]:9: warning: comparison between 'signed' and 'unsigned' integers [modernize-use-integer-sign-comparison]
// CHECK-FIXES: if (std::cmp_less(uCh , sCh))

    if ((int)uVar < sVar)
        return 0;
// CHECK-MESSAGES: :[[@LINE-2]]:9: warning: comparison between 'signed' and 'unsigned' integers [modernize-use-integer-sign-comparison]
// CHECK-FIXES: if (std::cmp_less(uVar, sVar))

    (uVar != sVar) ? uVar = sVar
                   : sVar = uVar;
// CHECK-MESSAGES: :[[@LINE-2]]:6: warning: comparison between 'signed' and 'unsigned' integers [modernize-use-integer-sign-comparison]
// CHECK-FIXES: (std::cmp_not_equal(uVar , sVar)) ? uVar = sVar

    while (uArray[0] <= sArray[0])
        return 0;
// CHECK-MESSAGES: :[[@LINE-2]]:12: warning: comparison between 'signed' and 'unsigned' integers [modernize-use-integer-sign-comparison]
// CHECK-FIXES: while (std::cmp_less_equal(uArray[0] , sArray[0]))

    if (uArray[1] > sArray[1])
        return 0;
// CHECK-MESSAGES: :[[@LINE-2]]:9: warning: comparison between 'signed' and 'unsigned' integers [modernize-use-integer-sign-comparison]
// CHECK-FIXES: if (std::cmp_greater(uArray[1] , sArray[1]))

    MAX_MACRO(uVar, sArray[0]);
// CHECK-MESSAGES: :[[@LINE-1]]:15: warning: comparison between 'signed' and 'unsigned' integers [modernize-use-integer-sign-comparison]

    if (static_cast<unsigned int>(uArray[2]) < static_cast<int>(sArray[2]))
        return 0;
// CHECK-MESSAGES: :[[@LINE-2]]:9: warning: comparison between 'signed' and 'unsigned' integers [modernize-use-integer-sign-comparison]
// CHECK-FIXES: if (std::cmp_less(uArray[2],sArray[2]))

    if ((unsigned int)uArray[3] < (int)sArray[3])
        return 0;
// CHECK-MESSAGES: :[[@LINE-2]]:9: warning: comparison between 'signed' and 'unsigned' integers [modernize-use-integer-sign-comparison]
// CHECK-FIXES: if (std::cmp_less(uArray[3],sArray[3]))

    if ((unsigned int)(uArray[4]) < (int)(sArray[4]))
        return 0;
// CHECK-MESSAGES: :[[@LINE-2]]:9: warning: comparison between 'signed' and 'unsigned' integers [modernize-use-integer-sign-comparison]
// CHECK-FIXES: if (std::cmp_less((uArray[4]),(sArray[4])))

    if (uArray[5] > sArray[5])
        return 0;
// CHECK-MESSAGES: :[[@LINE-2]]:9: warning: comparison between 'signed' and 'unsigned' integers [modernize-use-integer-sign-comparison]
// CHECK-FIXES: if (std::cmp_greater(uArray[5] , sArray[5]))

    #define VALUE sArray[6]
    if (uArray[6] > VALUE)
        return 0;
// CHECK-MESSAGES: :[[@LINE-2]]:9: warning: comparison between 'signed' and 'unsigned' integers [modernize-use-integer-sign-comparison]
// CHECK-FIXES: if (std::cmp_greater(uArray[6] , VALUE))

    if (unsigned(uArray[7]) >= int(sArray[7]))
        return 0;
// CHECK-MESSAGES: :[[@LINE-2]]:9: warning: comparison between 'signed' and 'unsigned' integers [modernize-use-integer-sign-comparison]
// CHECK-FIXES: if (std::cmp_greater_equal(uArray[7],sArray[7]))


    FuncParameters(uVar);
    TemplateFuncParameter(sVar);
    TemplateFuncParameters(uVar, sVar);

    return 0;
}

// Casts that change the value are kept.
bool NarrowingSignedCast(long long a, unsigned b) {
    return (int)a == b;
// CHECK-MESSAGES: :[[@LINE-1]]:12: warning: comparison between 'signed' and 'unsigned' integers [modernize-use-integer-sign-comparison]
// CHECK-FIXES: return std::cmp_equal((int)a , b);
}

bool NarrowingUnsignedCast(unsigned long long a, int b) {
    return b < static_cast<unsigned>(a);
// CHECK-MESSAGES: :[[@LINE-1]]:12: warning: comparison between 'signed' and 'unsigned' integers [modernize-use-integer-sign-comparison]
// CHECK-FIXES: return std::cmp_less(b , static_cast<unsigned>(a));
}

bool NarrowingBothCasts(long long a, unsigned long long b) {
    return int(a) != unsigned(b);
// CHECK-MESSAGES: :[[@LINE-1]]:12: warning: comparison between 'signed' and 'unsigned' integers [modernize-use-integer-sign-comparison]
// CHECK-FIXES: return std::cmp_not_equal(int(a) , unsigned(b));
}

bool NarrowingAndWideningCasts(long long a, unsigned b) {
    return (int)a < (unsigned long long)b;
// CHECK-MESSAGES: :[[@LINE-1]]:12: warning: comparison between 'signed' and 'unsigned' integers [modernize-use-integer-sign-comparison]
// CHECK-FIXES: return std::cmp_less((int)a ,b);
}

bool ConstantCast(unsigned a) {
    return a == (int)0xFFFFFFFFu;
// CHECK-MESSAGES: :[[@LINE-1]]:12: warning: comparison between 'signed' and 'unsigned' integers [modernize-use-integer-sign-comparison]
// CHECK-FIXES: return std::cmp_equal(a , (int)0xFFFFFFFFu);
}

using Int64 = long long;
bool BracedCast(int a, unsigned long long b) {
    return Int64{a} == b;
// CHECK-MESSAGES: :[[@LINE-1]]:12: warning: comparison between 'signed' and 'unsigned' integers [modernize-use-integer-sign-comparison]
// CHECK-FIXES: return std::cmp_equal(Int64{a} , b);
}

// Casts that keep the value or only change its signedness are removed.
bool WideningCast(int a, unsigned long long b) {
    return (long long)a == b;
// CHECK-MESSAGES: :[[@LINE-1]]:12: warning: comparison between 'signed' and 'unsigned' integers [modernize-use-integer-sign-comparison]
// CHECK-FIXES: return std::cmp_equal(a, b);
}

bool SignCast(int a, unsigned b) {
    return (unsigned)a == b;
// CHECK-MESSAGES: :[[@LINE-1]]:12: warning: comparison between 'signed' and 'unsigned' integers [modernize-use-integer-sign-comparison]
// CHECK-FIXES: return std::cmp_equal(a, b);
}

template <typename T>
struct ClassTemplate {
    int Size;
    bool MemberSignCast(unsigned b) {
        return static_cast<unsigned>(Size) < b;
// CHECK-MESSAGES: :[[@LINE-1]]:16: warning: comparison between 'signed' and 'unsigned' integers [modernize-use-integer-sign-comparison]
// CHECK-FIXES: return std::cmp_less(Size, b);
    }
};

// The std::cmp_{} functions do not accept these types, so the casts are kept.
enum Color { Red, Green };
struct ConvertibleToInt {
    operator int() const;
};

bool CharOperand(char a, unsigned b) {
    return (int)a == b;
// CHECK-MESSAGES: :[[@LINE-1]]:12: warning: comparison between 'signed' and 'unsigned' integers [modernize-use-integer-sign-comparison]
// CHECK-FIXES: return std::cmp_equal((int)a , b);
}

bool WideCharOperand(wchar_t a, unsigned b) {
    return (int)a == b;
// CHECK-MESSAGES: :[[@LINE-1]]:12: warning: comparison between 'signed' and 'unsigned' integers [modernize-use-integer-sign-comparison]
// CHECK-FIXES: return std::cmp_equal((int)a , b);
}

bool EnumOperand(Color a, unsigned b) {
    return (int)a == b;
// CHECK-MESSAGES: :[[@LINE-1]]:12: warning: comparison between 'signed' and 'unsigned' integers [modernize-use-integer-sign-comparison]
// CHECK-FIXES: return std::cmp_equal((int)a , b);
}

bool FloatingOperand(double a, unsigned b) {
    return (int)a == b;
// CHECK-MESSAGES: :[[@LINE-1]]:12: warning: comparison between 'signed' and 'unsigned' integers [modernize-use-integer-sign-comparison]
// CHECK-FIXES: return std::cmp_equal((int)a , b);
}

bool ClassOperand(ConvertibleToInt a, unsigned b) {
    return (int)a == b;
// CHECK-MESSAGES: :[[@LINE-1]]:12: warning: comparison between 'signed' and 'unsigned' integers [modernize-use-integer-sign-comparison]
// CHECK-FIXES: return std::cmp_equal((int)a , b);
}

template <typename T>
bool DependentOperand(T a, unsigned b) {
    return (int)a == b;
// CHECK-MESSAGES: :[[@LINE-1]]:12: warning: comparison between 'signed' and 'unsigned' integers [modernize-use-integer-sign-comparison]
// CHECK-FIXES: return std::cmp_equal((int)a , b);
}

// These do not compare signed and unsigned integers.
bool NarrowingToSameSign(unsigned long long a, int b) {
    return (int)a == b;
// CHECK-MESSAGES-NOT: warning:
}

bool CastToFloat(int a, unsigned b) {
    return (float)a == b;
// CHECK-MESSAGES-NOT: warning:
}

bool NegativeLiteral(unsigned long long a) {
    return a == (unsigned long long)-2;
// CHECK-MESSAGES-NOT: warning:
}

bool NegativeStaticCastLiteral(unsigned long long a) {
    return a == static_cast<unsigned long long>(-2);
// CHECK-MESSAGES-NOT: warning:
}

bool OneKeptCast(long long a, unsigned b) {
    return (int)a < (int)b;
// CHECK-MESSAGES-NOT: warning:
}

bool CastToWideChar(int a, unsigned b) {
    return static_cast<wchar_t>(a) < b;
// CHECK-MESSAGES-NOT: warning:
}

constexpr int NegativeConstant = -3;
bool NegativeNamedConstant(unsigned long long a) {
    return a == (unsigned long long)NegativeConstant;
// CHECK-MESSAGES-NOT: warning:
}
