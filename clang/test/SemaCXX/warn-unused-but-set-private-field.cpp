// RUN: %clang_cc1 -fsyntax-only -Wunused-but-set-private-field -verify -std=c++11 %s
// RUN: %clang_cc1 -fsyntax-only -Wunused-but-set-private-field -verify -std=c++20 %s
// RUN: %clang_cc1 -fsyntax-only -Wunused -Wno-unused-private-field -Wno-unused-but-set-private-field -verify=off -std=c++20 %s
// off-no-diagnostics

int sideEffect();
void use(int);
void useRef(int &);

class Basic {
public:
  Basic() : InitThenSet(false), InitWithCall(sideEffect()) { SetInCtor = 1; }
  void set(Basic &Other) {
    InitThenSet = true;
    InitWithCall = 2;
    this->ViaThis = 3;
    Other.ViaOther = 4;
    (Parens) = 5;
    Bitfield = 1;
    Compound += 6;
    ++Incremented;
    Incremented--;
    Pointer = nullptr;
    FromCall = sideEffect();
  }

private:
  bool InitThenSet;    // expected-warning {{private field 'InitThenSet' set but not used}}
  int InitWithCall;    // expected-warning {{private field 'InitWithCall' set but not used}}
  int SetInCtor;       // expected-warning {{private field 'SetInCtor' set but not used}}
  int ViaThis;         // expected-warning {{private field 'ViaThis' set but not used}}
  int ViaOther;        // expected-warning {{private field 'ViaOther' set but not used}}
  int Parens;          // expected-warning {{private field 'Parens' set but not used}}
  unsigned Bitfield : 1; // expected-warning {{private field 'Bitfield' set but not used}}
  int Compound = 0;    // expected-warning {{private field 'Compound' set but not used}}
  int Incremented = 0; // expected-warning {{private field 'Incremented' set but not used}}
  int *Pointer;        // expected-warning {{private field 'Pointer' set but not used}}
  int FromCall;        // expected-warning {{private field 'FromCall' set but not used}}
};

// -Wunused-private-field handles fields that are never set.
class NeverSet {
  int Unused;
  int OnlyInitialized = 0;
};

class Used {
public:
  int set() {
    Read = 1;
    Returned = 1;
    Argument = 1;
    ByReference = 1;
    AddressTaken = 1;
    InCondition = true;
    ResultUsed = 1;
    Chained = NotChained = 1;
    PostIncrement = 0;
    PointedTo = nullptr;
    *PointedTo = 1;
    InSizeof = 1;
    ByMemberPointer = 1;
    InOffsetof = 1;
    InLambda = 1;
    int Local = Read;
    use(Local);
    use(Argument);
    useRef(ByReference);
    int *P = &AddressTaken;
    use(*P);
    if (InCondition)
      use(0);
    use(ResultUsed = 2);
    use(NotChained);
    use(PostIncrement++);
    use(sizeof(InSizeof));
    int Used::*MP = &Used::ByMemberPointer;
    use(this->*MP);
    [this] { use(InLambda); }();
    return Returned;
  }
  static constexpr unsigned long offset() {
    return __builtin_offsetof(Used, InOffsetof);
  }

private:
  int Read;
  int Returned;
  int Argument;
  int ByReference;
  int AddressTaken;
  bool InCondition;
  int ResultUsed;
  int Chained; // expected-warning {{private field 'Chained' set but not used}}
  int NotChained;
  int PostIncrement;
  int *PointedTo;
  int InSizeof;
  int ByMemberPointer;
  int InOffsetof;
  int InLambda;
};

class NotPrivate {
public:
  void set() { Public = Protected = 1; }
  int Public;

protected:
  int Protected;
};

class UndefinedMethod {
public:
  void set() { Field = 1; }
  void undefined();

private:
  int Field;
};

class OutOfLine {
public:
  void set();

private:
  int Field; // expected-warning {{private field 'Field' set but not used}}
};
void OutOfLine::set() { Field = 1; }

class UndefinedFriend {
  friend class Unknown;
  void set() { Field = 1; }
  int Field;
};

class HasFriends {
  friend class Friend;
  int SetByFriend; // expected-warning {{private field 'SetByFriend' set but not used}}
  int ReadByFriend;
  void set() { ReadByFriend = 1; }
};
class Friend {
  void f(HasFriends &H) {
    H.SetByFriend = 1;
    use(H.ReadByFriend);
  }
};

struct NonTrivial {
  NonTrivial &operator=(int);
  ~NonTrivial();
};
struct __attribute__((warn_unused)) WarnUnused {
  WarnUnused &operator=(int);
  ~WarnUnused();
};
struct Aggregate {
  int N;
};

class Types {
  void set(Aggregate A) {
    Class = 1;
    Trivial = A;
    Annotated = 1;
    Volatile = 1;
    Reference = 1;
    MaybeUnused = 1;
    Array[0] = 1;
    Trivial2.N = 1;
  }
  Types(int &R) : Reference(R) {}

  NonTrivial Class;
  Aggregate Trivial;
  Aggregate Trivial2;
  WarnUnused Annotated; // expected-warning {{private field 'Annotated' set but not used}}
  volatile int Volatile;
  int &Reference;
  int MaybeUnused __attribute__((unused));
  int Array[2];
};

// Instantiating a template must not count its assignments more than once.
class MemberTemplates {
public:
  template <typename T> void set(T V) {
    OnlySet = 1;
    OnlySetDependent = V;
    SetAndRead = 1;
    SetAndReadInTemplate = V;
    use(SetAndReadInTemplate);
  }
  int get() { return SetAndRead; }

private:
  int OnlySet;          // expected-warning {{private field 'OnlySet' set but not used}}
  int OnlySetDependent; // expected-warning {{private field 'OnlySetDependent' set but not used}}
  int SetAndRead;
  int SetAndReadInTemplate;
};
void instantiate(MemberTemplates &M) {
  M.set(1);
  M.set('a');
  M.set(2L);
}

// The templates aren't instantiated, but could read the fields.
class ReadByFriendTemplate {
  friend struct TemplateReader;
  void set() {
    ReadInTemplate = 1;
    ReadByDependentMemberPointer = 1;
    ReadInDependentSizeof = 1;
    ReadInDependentOffsetof = 1;
    ReadThroughUsing = 1;
    ReadWhereIgnored = 1;
    NotReadInTemplate = 1;
  }
  int ReadInTemplate;
  int ReadByDependentMemberPointer;
  int ReadInDependentSizeof;
  int ReadInDependentOffsetof;
  int ReadThroughUsing;
  int ReadWhereIgnored;
  int NotReadInTemplate; // expected-warning {{private field 'NotReadInTemplate' set but not used}}
};
struct TemplateReader {
  template <typename T> static int get(T V) { return V.ReadInTemplate; }
  template <typename T> static int getByMemberPointer(T &V) {
    return V.*(&T::ReadByDependentMemberPointer);
  }
  template <typename T> static int getSizeof() {
    return sizeof(T::ReadInDependentSizeof);
  }
  template <typename T> static int getOffsetof() {
    return __builtin_offsetof(T, ReadInDependentOffsetof);
  }
  template <typename T> struct Derived : T {
    using T::ReadThroughUsing;
    int get() { return ReadThroughUsing; }
  };
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-but-set-private-field"
  template <typename T> static int getIgnored(T V) {
    return V.ReadWhereIgnored;
  }
#pragma clang diagnostic pop
};

// The template is in a system header, where the warning is ignored.
# 1 "system-header.h" 1 3
struct SystemHeaderReader {
  template <typename T> static int get(T V) { return V.ReadInSystemHeader; }
};
# 1 "warn-unused-but-set-private-field.cpp" 2
class ReadInSystemHeaderTemplate {
  friend struct SystemHeaderReader;
  void set() { ReadInSystemHeader = 1; }
  int ReadInSystemHeader;
};

class Unions {
  void set() { InAnonymousUnion = 1; }
  union {
    int InAnonymousUnion;
    float AsFloat;
  };
};

class Copied {
public:
  Copied(const Copied &) = default;
  Copied &operator=(const Copied &) = default;
  void set() { Field = 1; }

private:
  int Field; // expected-warning {{private field 'Field' set but not used}}
};
void copy(Copied &A, Copied &B) { A = B; }

// An implicit copy assignment doesn't set a field.
class OnlyCopied {
  int Field;
};
void copy(OnlyCopied &A, OnlyCopied &B) { A = B; }

#if __cplusplus >= 202002L
class DefaultedComparison {
public:
  void set() { Field = 1; }
  bool operator==(const DefaultedComparison &) const = default;

private:
  int Field;
};

class DefaultedSpaceship {
public:
  void set() { Field = 1; }
  int operator<=>(const DefaultedSpaceship &) const = default;

private:
  int Field;
};
#endif
