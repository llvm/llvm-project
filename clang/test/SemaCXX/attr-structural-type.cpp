// RUN: %clang_cc1 -fsyntax-only -verify -std=c++20 %s

template <auto> struct Id {};

struct NonStructural {
  constexpr NonStructural(int n = 0) : n(n) {}
private:
  int n; // #nonstructural-member
};

struct [[gnu::structural_type]] Gnu {
  constexpr Gnu(int n) : n(n) {}
private:
  int n;
};
static_assert(__is_same(Id<Gnu{1}>, Id<Gnu{1}>));
static_assert(!__is_same(Id<Gnu{1}>, Id<Gnu{2}>));

struct [[gnu::structural_type]] Protected {
  constexpr Protected(int n) : n(n) {}
protected:
  int n;
};
static_assert(__is_same(Id<Protected{1}>, Id<Protected{1}>));

struct [[__gnu__::__structural_type__]] Reserved {
  constexpr Reserved(int n) : n(n) {}
private:
  int n;
};
static_assert(__is_same(Id<Reserved{1}>, Id<Reserved{1}>));
static_assert(!__is_same(Id<Reserved{1}>, Id<Reserved{2}>));

template <class T>
struct __attribute__((structural_type)) Box {
  constexpr Box(T v) : v(v) {}
private:
  T v; // #box-member
};
static_assert(__is_same(Id<Box<int>{1}>, Id<Box<int>{1}>));
static_assert(!__is_same(Id<Box<int>{1}>, Id<Box<int>{2}>));

struct PublicMembers {
  int x;
};
struct [[gnu::structural_type]] PrivateBase : private PublicMembers {
  constexpr PrivateBase(int x) : PublicMembers{x} {}
};
static_assert(__is_same(Id<PrivateBase{1}>, Id<PrivateBase{1}>));
static_assert(!__is_same(Id<PrivateBase{1}>, Id<PrivateBase{2}>));

struct [[gnu::structural_type]] Forward;
struct Forward {
  constexpr Forward(int n) : n(n) {}
private:
  int n;
};
static_assert(__is_same(Id<Forward{1}>, Id<Forward{1}>));


struct [[gnu::structural_type]] {
} s;

static_assert(__is_same(Id<decltype(s){}>, Id<decltype(s){}>));


struct Late {
  constexpr Late(int n) : n(n) {}
private:
  int n; // #late-member
} __attribute__((structural_type)); // expected-warning {{attribute 'structural_type' after definition is ignored}}
template <Late> struct UseLate; // expected-error {{is not a structural type}}
// expected-note@#late-member {{'Late' is not a structural type because it has a non-static data member that is not public}}

template <class T>
struct [[gnu::structural_type]] View {
  constexpr View(const T *p, __SIZE_TYPE__ n) : p(p), n(n) {}
private:
  const T *p;
  __SIZE_TYPE__ n;
};

constexpr char hello[] = "hi";
constexpr char hello_again[] = "hi";
static_assert(__is_same(Id<View<char>{hello, 2}>, Id<View<char>{hello, 2}>));
static_assert(!__is_same(Id<View<char>{hello, 2}>, Id<View<char>{hello, 1}>));
static_assert(!__is_same(Id<View<char>{hello, 2}>, Id<View<char>{hello_again, 2}>));

template <class T>
struct [[gnu::structural_type]] Optional {
  constexpr Optional() : engaged(false), value() {}
  constexpr Optional(T v) : engaged(true), value(v) {}
private:
  bool engaged;
  T value;
};
static_assert(__is_same(Id<Optional<int>{}>, Id<Optional<int>{}>));
static_assert(__is_same(Id<Optional<int>{7}>, Id<Optional<int>{7}>));
static_assert(!__is_same(Id<Optional<int>{}>, Id<Optional<int>{0}>));
static_assert(!__is_same(Id<Optional<int>{7}>, Id<Optional<int>{8}>));

template <class T>
struct [[gnu::structural_type]] OptionalRef {
  constexpr OptionalRef() : p(nullptr) {}
  constexpr OptionalRef(T &r) : p(&r) {}
private:
  T *p;
};
constexpr int one = 1, also_one = 1;
static_assert(__is_same(Id<OptionalRef<const int>{one}>, Id<OptionalRef<const int>{one}>));
static_assert(!__is_same(Id<OptionalRef<const int>{one}>, Id<OptionalRef<const int>{also_one}>));
static_assert(!__is_same(Id<OptionalRef<const int>{one}>, Id<OptionalRef<const int>{}>));

template <class T, class U>
struct [[gnu::structural_type]] Variant {
  constexpr Variant(T v) : index(0), storage(v) {}
  constexpr Variant(U v) : index(1), storage(v) {}
private:
  union Storage {
    constexpr Storage(T v) : t(v) {}
    constexpr Storage(U v) : u(v) {}
    T t;
    U u;
  };
  int index;
  Storage storage;
};
static_assert(__is_same(Id<Variant<int, long>{1}>, Id<Variant<int, long>{1}>));
static_assert(!__is_same(Id<Variant<int, long>{1}>, Id<Variant<int, long>{1L}>));

union [[gnu::structural_type]] Union {
  constexpr Union(int n) : n(n) {}
private:
  int n;
};
static_assert(__is_same(Id<Union{1}>, Id<Union{1}>));
static_assert(!__is_same(Id<Union{1}>, Id<Union{2}>));

struct Private {
  constexpr Private(int n) : n(n) {}
private:
  int n; // #private-member
};
template <Private> struct UsePrivate; // expected-error {{is not a structural type}}
// expected-note@#private-member {{'Private' is not a structural type because it has a non-static data member that is not public}}

struct [[gnu::structural_type]] Mutable {
  mutable int n; // #mutable-member
};
template <Mutable> struct UseMutable; // expected-error {{is not a structural type}}
// expected-note@#mutable-member {{'Mutable' is not a structural type because it has a mutable non-static data member}}

struct [[gnu::structural_type]] RValueRef {
  int &&r; // #rvalue-ref-member
};
template <RValueRef> struct UseRValueRef; // expected-error {{is not a structural type}}
// expected-note@#rvalue-ref-member {{'RValueRef' is not a structural type because it has a non-static data member of rvalue reference type}}

struct [[gnu::structural_type]] NotLiteral { // #not-literal
  NotLiteral();
private:
  int n;
};
template <NotLiteral> struct UseNotLiteral; // expected-error {{non-literal type 'NotLiteral'}}
// expected-note@#not-literal {{'NotLiteral' is not literal because}}

struct [[gnu::structural_type]] HasNonStructuralMember {
  constexpr HasNonStructuralMember() {}
private:
  NonStructural m; // #non-structural-member
};
template <HasNonStructuralMember> struct UseMember; // expected-error {{is not a structural type}}
// expected-note@#non-structural-member {{'HasNonStructuralMember' is not a structural type because it has a non-static data member of non-structural type 'NonStructural'}}
// expected-note@#nonstructural-member {{'NonStructural' is not a structural type because it has a non-static data member that is not public}}

struct [[gnu::structural_type]] HasNonStructuralBase : private NonStructural { // #non-structural-base
  constexpr HasNonStructuralBase() {}
};
template <HasNonStructuralBase> struct UseBase; // expected-error {{is not a structural type}}
// expected-note@#non-structural-base {{'HasNonStructuralBase' is not a structural type because it has a base class of non-structural type 'NonStructural'}}
// expected-note@#nonstructural-member {{'NonStructural' is not a structural type because it has a non-static data member that is not public}}

template <Box<NonStructural>> struct UseBox; // expected-error {{is not a structural type}}
// expected-note@#box-member {{'Box<NonStructural>' is not a structural type because it has a non-static data member of non-structural type 'NonStructural'}}
// expected-note@#nonstructural-member {{'NonStructural' is not a structural type because it has a non-static data member that is not public}}

[[gnu::structural_type]] int variable; // expected-warning {{'gnu::structural_type' attribute only applies to classes}}
[[gnu::structural_type]] void function(); // expected-warning {{'gnu::structural_type' attribute only applies to classes}}
[[gnu::structural_type]] typedef int Alias; // expected-warning {{'gnu::structural_type' attribute only applies to classes}}
enum [[gnu::structural_type]] Enum { Enumerator }; // expected-warning {{'gnu::structural_type' attribute only applies to classes}}
struct WithMembers {
  [[gnu::structural_type]] void member(); // expected-warning {{'gnu::structural_type' attribute only applies to classes}}
  [[gnu::structural_type]] int field; // expected-warning {{'gnu::structural_type' attribute only applies to classes}}
};
template <class T> [[gnu::structural_type]] T variable_template = T(); // expected-warning {{'gnu::structural_type' attribute only applies to classes}}

struct [[gnu::structural_type(1)]] TakesNoArgs {}; // expected-error {{'gnu::structural_type' attribute takes no arguments}}
