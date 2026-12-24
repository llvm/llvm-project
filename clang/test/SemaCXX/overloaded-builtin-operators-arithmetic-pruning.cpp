// RUN: %clang_cc1 -fsyntax-only -std=c++20 -verify %s

// The built-in operator candidates that only have arithmetic or vector
// parameter types are only added if every operand might convert to such a
// type. Check that this doesn't lose candidates.

enum class Scoped { A };
enum Unscoped { UA };
typedef int Vec __attribute__((vector_size(16)));

struct ConvTemplate { template <class T> operator T() const; };
struct ConvInt { operator int() const; };
struct ConvConvInt { operator ConvInt() const; };
struct ConvIntRef { operator int &() const; };
struct ConvScoped { operator Scoped() const; };
struct ConvUnscoped { operator Unscoped() const; };
struct ConvPtr { operator int *() const; };
struct ConvVec { operator Vec() const; };
struct ExplicitBool { explicit operator bool() const; };

Scoped operator|(Scoped, Scoped);

void test(Scoped S, Unscoped U, ConvTemplate CT, ConvInt CI, ConvIntRef CIR,
          ConvConvInt CCI, ConvScoped CS, ConvUnscoped CU, ConvPtr CP, ConvVec CV,
          ExplicitBool EB, int I, int *P, Vec V, _Atomic(int) AI) {
  // Conversion function templates might convert to anything.
  (void)(CT == 1); // expected-error {{use of overloaded operator '==' is ambiguous (with operand types 'ConvTemplate' and 'int')}} \
                   // expected-note-re 1+ {{built-in candidate operator==({{.*}}, int)}}
  (void)(1 - CT);  // expected-error {{use of overloaded operator '-' is ambiguous (with operand types 'int' and 'ConvTemplate')}} \
                   // expected-note-re 1+ {{built-in candidate operator-(int, {{.*}})}}

  (void)(CI == 1);
  (void)(CI + CI);
  (void)(CI << CU);
  (void)(-CI);
  (void)(~CU);
  (void)(U + CI);
  (void)(U | U);
  (void)(CI ? U : CI);
  CIR += CI;
  CIR |= CU;
  ++CIR;
  I += CI;
  I <<= CU;
  AI += CI;
  AI |= CI;
  (void)(AI == CI);
  (void)(CP == P);
  (void)(CP + CI);
  (void)(CV + CV);
  (void)(CV == V);
  V += CV;

  (void)(S == Scoped::A);
  (void)(S | S);
  (void)(CS == Scoped::A);

  (void)(S == 1);  // expected-error {{invalid operands to binary expression ('Scoped' and 'int')}} \
                   // expected-note {{no implicit conversion for scoped enum}}
  (void)(S + CI);  // expected-error {{invalid operands to binary expression ('Scoped' and 'ConvInt')}}
  (void)(CS == 1); // expected-error {{invalid operands to binary expression ('ConvScoped' and 'int')}}
  (void)(CCI == 1); // expected-error {{invalid operands to binary expression ('ConvConvInt' and 'int')}}
  (void)(CP == 1); // expected-error {{invalid operands to binary expression ('ConvPtr' and 'int')}}
  (void)(EB == 1); // expected-error {{invalid operands to binary expression ('ExplicitBool' and 'int')}}
  (void)(AI + S);  // expected-error {{invalid operands to binary expression ('_Atomic(int)' and 'Scoped')}} \
                   // expected-note {{no implicit conversion for scoped enum}}
  I += S;          // expected-error {{invalid operands to binary expression ('int' and 'Scoped')}} \
                   // expected-note {{no implicit conversion for scoped enum}}
  (void)(CV + S);  // expected-error {{invalid operands to binary expression ('ConvVec' and 'Scoped')}}
  (void)(-S);      // expected-error {{invalid argument type 'Scoped' to unary expression}}
}

namespace cartesian_pruning {
enum FixedShort : short { FS };
enum FixedLong : long { FL };
enum FixedUInt : unsigned { FU };
enum FixedBool : bool { FB };
enum OpaqueFixed : short;
enum FixedC16 : char16_t { FC16 };
enum FixedC32 : char32_t { FC32 };

struct BitFields {
  unsigned long ul : 5;
  long l : 5;
  short s : 5;
  bool b : 1;
  Unscoped e : 2;
};

struct ConvIntAndDouble {
  operator int() const;    // expected-note {{candidate function}}
  operator double() const; // expected-note {{candidate function}}
};

struct ConvVolIntRef {
  operator volatile int &() const;
};

struct ConvVecRef { // expected-note 2 {{candidate function (the implicit}}
  operator Vec &() const;
};

struct ConvIntRefAssign { // expected-note 2 {{candidate function (the implicit}}
  operator int &() const;
};

struct ConvBitInt {
  operator _BitInt(17)() const;
};

struct UserTag {};
UserTag operator+(FixedShort, double); // expected-note {{candidate function}}

// User-defined operator taking the exact fixed underlying type (short) still
// beats the built-in promoted (int, int) candidate via [over.ics.rank]p4.
enum FixedShortPref : short { FSP };
UserTag operator-(FixedShortPref, int);
enum FixedShortTie : short { FST };
UserTag operator-(short, FixedShortTie);

void test_promotions_and_types(OpaqueFixed OF, BitFields BF, bool B,
                               char16_t C16, char32_t C32, float F,
                               volatile int &VI, _Atomic(int) AI,
                               _BitInt(17) BI17, _BitInt(7) BI7,
                               ConvBitInt CBI, ConvInt CI) {
  // Ambiguity against a user-defined operator reports only the non-dominated
  // built-in candidate rather than strictly-dominated promoted pairs.
  (void)(FS + 1); // expected-error {{use of overloaded operator '+' is ambiguous (with operand types 'cartesian_pruning::FixedShort' and 'int')}} \
                  // expected-note {{built-in candidate operator+(int, int)}}

  static_assert(__is_same(decltype(FSP - 1), UserTag));
  static_assert(__is_same(decltype(FST - FST), UserTag));
  static_assert(__is_same(decltype(FL + 1), long));
  static_assert(__is_same(decltype(FU + 1), unsigned));
  static_assert(__is_same(decltype(FB + 1), int));
  static_assert(__is_same(decltype(OF + 1), int));
  static_assert(__is_same(decltype(FC16 + 1), int));
  static_assert(__is_same(decltype(FC32 + 1), unsigned));
  static_assert(__is_same(decltype(B + CI), int));
  static_assert(__is_same(decltype(C16 + CI), int));
  static_assert(__is_same(decltype(C32 + CI), unsigned));
  static_assert(__is_same(decltype(F + CI), float));
  static_assert(__is_same(decltype(VI + CI), int));
  static_assert(__is_same(decltype(AI + CI), int));

  // Lvalue and prvalue bit-fields promote to int when their width fits.
  static_assert(__is_same(decltype(BF.ul + CI), int));
  static_assert(__is_same(decltype(BF.l + CI), int));
  static_assert(__is_same(decltype(BF.s + CI), int));
  static_assert(__is_same(decltype(BF.b + CI), int));
  static_assert(__is_same(decltype(BF.e + 1), int));
  static_assert(__is_same(decltype(BitFields{}.ul + CI), int));
  static_assert(__is_same(decltype(BitFields{}.l + CI), int));
  static_assert(__is_same(decltype(BitFields{}.s + CI), int));
  static_assert(__is_same(decltype(BitFields{}.b + CI), int));

  // _BitInt operands and conversions.
  static_assert(__is_same(decltype(BI17 + CI), int));
  static_assert(__is_same(decltype(BI7 + CBI), _BitInt(17)));
  static_assert(__is_same(decltype(CBI + BI17), _BitInt(17)));
  (void)(CBI | BI17);

  // Conditional operator and bitwise operators.
  static_assert(__is_same(decltype(B ? F : CI), float));
  static_assert(__is_same(decltype(B ? FS : CI), int));
  (void)(1.0f << CI); // expected-error {{use of overloaded operator '<<' is ambiguous}} \
                      // expected-note-re 1+ {{built-in candidate operator<<({{.*}}, int)}}
}

void test_ambiguous_udc(ConvIntAndDouble CID) {
  (void)(CID + 1); // expected-error {{use of overloaded operator '+' is ambiguous}} \
                   // expected-note {{because of ambiguity in conversion of 'ConvIntAndDouble' to 'float'}} \
                   // expected-note-re 1+ {{built-in candidate operator+({{.*}}, int)}}
}

void test_assignments(ConvIntRefAssign CIRA, ConvVolIntRef CVIR, ConvVecRef CVR,
                      ConvInt CI, Unscoped U, volatile int &VI, _Atomic(int) AI,
                      Vec V) {
  // Built-in '=' suppresses user-defined conversions on the left operand,
  // while compound assignments still consider them.
  CIRA = 1; // expected-error {{no viable overloaded '='}}
  CIRA += 1;
  CIRA += {1};
  CIRA += {}; // expected-error {{use of overloaded operator '+=' is ambiguous}} \
              // expected-note-re 1+ {{built-in candidate operator+=(int &, {{.*}})}}
  CIRA |= CI;
  CVIR += 1;
  CVR = V; // expected-error {{no viable overloaded '='}}
  CVR += V;
  VI += CI;
  AI += CI;
  U = UA;
  U += 1; // expected-error {{assigning to 'Unscoped' from incompatible type 'int'}}
  U |= 1; // expected-error {{assigning to 'Unscoped' from incompatible type 'int'}}
}

#ifdef __FLT16_MANT_DIG__
void test_float16(_Float16 F16, ConvInt CI) {
  // _Float16 converts to every promoted arithmetic type with conversion rank,
  // so all remain viable and ambiguous (not prematurely pruned).
  (void)(F16 + CI); // expected-error {{use of overloaded operator '+' is ambiguous (with operand types '_Float16' and 'ConvInt')}} \
                    // expected-note-re 1+ {{built-in candidate operator+({{.*}}, int)}}
}
#endif
} // namespace cartesian_pruning
