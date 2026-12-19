// RUN: %clang_analyze_cc1 -std=c++20 %s \
// RUN:   -analyzer-checker=core,alpha.cplusplus.PlacementSelfCopy \
// RUN:   -analyzer-output=text -verify -triple x86_64-unknown-linux-gnu
// RUN: %clang_analyze_cc1 -std=c++20 %s -DDECLARED_PLACEMENT_NEW \
// RUN:   -analyzer-checker=core,alpha.cplusplus.PlacementSelfCopy \
// RUN:   -verify=declared -triple x86_64-unknown-linux-gnu

#ifdef DECLARED_PLACEMENT_NEW

// The reserved placement operator has no body, so its return value is not the
// placement argument.
void *operator new(__SIZE_TYPE__, void *P) noexcept;

struct Swapped {
  int X, Y;
  Swapped(const Swapped &O) : X(O.Y), Y(O.X) {}
};

void swapped_copy(Swapped *Dst) {
  ::new (Dst) Swapped(*Dst); // declared-warning{{Object constructed by placement new is initialized from the storage it is placed into}}
}

#else

#include "Inputs/system-header-simulator-cxx.h"

struct Trivial {
  int X;
};

struct NonTrivial {
  int *P;
  NonTrivial(const NonTrivial &Other);
  NonTrivial(NonTrivial &&Other);
};

void copy_from_itself_trivial(Trivial *Dst) {
  ::new (Dst) Trivial(*Dst); // expected-warning{{Object constructed by placement new is initialized from the storage it is placed into}} expected-note{{Object constructed by placement new is initialized from the storage it is placed into}}
}

void copy_from_itself(NonTrivial *Dst) {
  ::new (Dst) NonTrivial(*Dst); // expected-warning{{Object constructed by placement new is initialized from the storage it is placed into}} expected-note{{Object constructed by placement new is initialized from the storage it is placed into}}
}

void move_from_itself(NonTrivial *Dst) {
  ::new (Dst) NonTrivial(static_cast<NonTrivial &&>(*Dst)); // expected-warning{{Object constructed by placement new is initialized from the storage it is placed into}} expected-note{{Object constructed by placement new is initialized from the storage it is placed into}}
}

void copy_through_alias(NonTrivial *Dst) {
  NonTrivial *Alias = Dst; // expected-note{{'Alias' initialized here}}
  ::new (Dst) NonTrivial(*Alias); // expected-warning{{Object constructed by placement new is initialized from the storage it is placed into}} expected-note{{Object constructed by placement new is initialized from the storage it is placed into}}
}

void copy_from_local(const NonTrivial &Src) {
  NonTrivial Obj(Src); // expected-note{{'Obj' initialized here}}
  ::new (&Obj) NonTrivial(Obj); // expected-warning{{Object constructed by placement new is initialized from the storage it is placed into}} expected-note{{Object constructed by placement new is initialized from the storage it is placed into}}
}

struct Outer {
  Trivial Inner;
};

void copy_from_enclosing_object(Outer *O) {
  ::new (&O->Inner) Trivial(O->Inner); // expected-warning{{Object constructed by placement new is initialized from the storage it is placed into}} expected-note{{Object constructed by placement new is initialized from the storage it is placed into}}
}

void copy_from_other(NonTrivial *Dst, NonTrivial *Src) {
  ::new (Dst) NonTrivial(*Src); // no-warning
}

struct Pair {
  Trivial A;
  Trivial B;
};

void copy_from_sibling_field(Pair *P) {
  ::new (&P->A) Trivial(P->B); // no-warning
}

void copy_from_preceding_field(Pair *P) {
  ::new (&P->B) Trivial(P->A); // no-warning
}

void placed_before_the_source(Trivial *P) {
  ::new (P - 1) Trivial(*P); // no-warning
}

void placed_after_the_source(NonTrivial *P) {
  ::new (P + 1) NonTrivial(*P); // no-warning
}

void copy_to_partially_overlapping_bytes(Trivial *P) {
  ::new ((char *)P + 2) Trivial(*P); // expected-warning{{Object constructed by placement new is initialized from the storage it is placed into}} expected-note{{Object constructed by placement new is initialized from the storage it is placed into}}
}

struct WritesOther {
  int X;
  explicit WritesOther(int &Other) {
    Other = 1;
    X = Other;
  }
};

void source_beyond_the_object(void *Buf) {
  ::new (Buf) WritesOther(*(int *)((char *)Buf + 64)); // no-warning
}

void source_aliases_the_object(void *Buf) {
  ::new (Buf) WritesOther(*(int *)Buf); // expected-warning{{Object constructed by placement new is initialized from the storage it is placed into}} expected-note{{Object constructed by placement new is initialized from the storage it is placed into}}
}

struct Node {
  Node *Next;
  explicit Node(Node *N) : Next(N) {}
};

void self_referential_pointer(Node *Storage) {
  ::new (Storage) Node(Storage); // no-warning
}

struct Pool;
struct Item {
  int V;
  explicit Item(Pool &P);
};

struct Pool {
  alignas(Item) char Buf[sizeof(Item) * 4];
  int Count;
};

Item::Item(Pool &P) : V(P.Count) {}

Item *construct_in_pool(Pool &P) {
  return ::new (P.Buf) Item(P); // no-warning
}

void pool_element_with_unknown_index(Pool &P, int I) {
  Trivial *Items = reinterpret_cast<Trivial *>(P.Buf);
  ::new (P.Buf) Trivial(Items[I]); // no-warning
}

void regular_new(NonTrivial *Src) {
  NonTrivial *P = new NonTrivial(*Src); // no-warning
  (void)P;
}

// Every copy or move from the storage is reported, however it copies.

struct Swapped {
  int X, Y;
  Swapped(const Swapped &O) : X(O.Y), Y(O.X) {}
};

void swapped_copy(Swapped *Dst) {
  ::new (Dst) Swapped(*Dst); // expected-warning{{Object constructed by placement new is initialized from the storage it is placed into}} expected-note{{Object constructed by placement new is initialized from the storage it is placed into}}
}

struct Memberwise {
  int X, Y;
  Memberwise(const Memberwise &O) : X(O.X), Y(O.Y) {}
};

void memberwise_copy(Memberwise *Dst) {
  ::new (Dst) Memberwise(*Dst); // expected-warning{{Object constructed by placement new is initialized from the storage it is placed into}} expected-note{{Object constructed by placement new is initialized from the storage it is placed into}}
}

struct IgnoresSource {
  int Field;
  IgnoresSource(IgnoresSource &) { Field = 0; }
};

void ignores_source(IgnoresSource *Dst) {
  ::new (Dst) IgnoresSource(*Dst); // expected-warning{{Object constructed by placement new is initialized from the storage it is placed into}} expected-note{{Object constructed by placement new is initialized from the storage it is placed into}}
}

struct WithString {
  int V;
  std::string S;
};

void string_member(WithString *Dst) {
  ::new (Dst) WithString(*Dst); // expected-warning{{Object constructed by placement new is initialized from the storage it is placed into}} expected-note{{Object constructed by placement new is initialized from the storage it is placed into}}
}

struct Handle {
  int *P;
  Handle(Handle &&O) noexcept : P(O.P) { O.P = nullptr; }
  void reset() {
    ::new (this) Handle(std::move(*this)); // expected-warning{{Object constructed by placement new is initialized from the storage it is placed into}} expected-note{{Object constructed by placement new is initialized from the storage it is placed into}}
  }
};

struct Reset {
  int X;
  void reset() {
    ::new (this) Reset(*this); // expected-warning{{Object constructed by placement new is initialized from the storage it is placed into}} expected-note{{Object constructed by placement new is initialized from the storage it is placed into}}
  }
};

// Any constructor that gets a reference into what it constructs is reported.

struct FromInt {
  int Field;
  explicit FromInt(int &V) : Field(V + 1) {}
};

void reads_before_writing(FromInt *Dst) {
  ::new (Dst) FromInt(Dst->Field); // expected-warning{{Object constructed by placement new is initialized from the storage it is placed into}} expected-note{{Object constructed by placement new is initialized from the storage it is placed into}}
}

struct TwoArgs {
  int X;
  TwoArgs(const int &A, const int &B) : X(A + B) {} // expected-note{{Value assigned to field 'X'}}
};

void second_argument_into_storage(TwoArgs *Dst, const int &Other) {
  ::new (Dst) TwoArgs(Other, Dst->X); // expected-warning{{Object constructed by placement new is initialized from the storage it is placed into}} expected-note{{Object constructed by placement new is initialized from the storage it is placed into}}
}

struct KeepsAddress {
  int Slot;
  int *Ptr;
  explicit KeepsAddress(int &S) : Slot(0), Ptr(&S) {}
};

void reference_only_stored(KeepsAddress *Dst) {
  ::new (Dst) KeepsAddress(Dst->Slot); // expected-warning{{Object constructed by placement new is initialized from the storage it is placed into}} expected-note{{Object constructed by placement new is initialized from the storage it is placed into}}
}

struct Wrap {
  Trivial T;
  int K;
  explicit Wrap(const Trivial &Part) : T(Part), K(0) {}
};

void member_copied_from_itself(Wrap *Dst) {
  ::new (Dst) Wrap(Dst->T); // expected-warning{{Object constructed by placement new is initialized from the storage it is placed into}} expected-note{{Object constructed by placement new is initialized from the storage it is placed into}}
}

void member_copied_from_other(Wrap *Dst, const Wrap &Other) {
  ::new (Dst) Wrap(Other.T); // no-warning
}

void member_at_unknown_index(Wrap *Dst, int I) {
  ::new (&Dst[I]) Wrap(Dst[I].T); // expected-warning{{Object constructed by placement new is initialized from the storage it is placed into}} expected-note{{Object constructed by placement new is initialized from the storage it is placed into}}
}

struct Base {
  int B;
};

struct FromBase : Base {
  int D;
  explicit FromBase(const Base &Part) : Base(Part), D(0) {}
};

void base_copied_from_itself(FromBase *Dst) {
  ::new (Dst) FromBase(static_cast<const Base &>(*Dst)); // expected-warning{{Object constructed by placement new is initialized from the storage it is placed into}} expected-note{{Object constructed by placement new is initialized from the storage it is placed into}}
}

// Reads of the old object before the constructor runs are not reported.

struct Coordinates {
  int X, Y;
  Coordinates(int A, int B) : X(A), Y(B) {}
};

void constructor_arguments_from_old_object(Coordinates *Dst) {
  ::new (Dst) Coordinates(Dst->Y, Dst->X); // no-warning
}

struct TakesCopy {
  int X;
  TakesCopy(const TakesCopy &) = default;
  TakesCopy(TakesCopy Source, int) : X(Source.X) {}
};

void old_object_passed_by_value(TakesCopy *Dst) {
  ::new (Dst) TakesCopy(*Dst, 0); // no-warning
}

// Templates.

template <typename Derived> struct ReinitMixin {
  void reinit(const Derived &Source) {
    ::new (static_cast<Derived *>(this)) Derived(Source); // expected-warning{{Object constructed by placement new is initialized from the storage it is placed into}} expected-note{{Object constructed by placement new is initialized from the storage it is placed into}}
  }
};

struct Reinitialized : ReinitMixin<Reinitialized> {
  int Value;
  std::string Name;
};

void crtp_reinit_from_itself(Reinitialized &Obj) {
  Obj.reinit(Obj); // expected-note{{Calling 'ReinitMixin::reinit'}} expected-note{{Passing value via 1st parameter 'Source'}}
}

void crtp_reinit_from_other(Reinitialized &Obj, const Reinitialized &Other) {
  Obj.reinit(Other); // no-warning
}

template <typename T> void reconstruct(T *Dst, const T &Src) {
  ::new (Dst) T(Src); // expected-warning{{Object constructed by placement new is initialized from the storage it is placed into}} expected-note{{Object constructed by placement new is initialized from the storage it is placed into}}
}

void template_from_itself(Swapped *Dst) {
  reconstruct(Dst, *Dst); // expected-note{{Calling 'reconstruct<Swapped>'}} expected-note{{Passing value via 2nd parameter 'Src'}}
}

void template_from_other(Swapped *Dst, const Swapped &Src) {
  reconstruct(Dst, Src); // no-warning
}

// Self copies in system headers are reported at the call from user code.

void construct_at_trivial(Trivial *Dst) {
  std::construct_at(Dst, *Dst); // expected-warning{{Object constructed by placement new is initialized from the storage it is placed into}} expected-note{{Object constructed by placement new is initialized from the storage it is placed into}}
}

void construct_at_swapped(Swapped *Dst) {
  std::construct_at(Dst, *Dst); // expected-warning{{Object constructed by placement new is initialized from the storage it is placed into}} expected-note{{Object constructed by placement new is initialized from the storage it is placed into}}
}

void construct_at_through_alias(NonTrivial *Dst) {
  NonTrivial *Alias = Dst; // expected-note{{'Alias' initialized here}}
  std::construct_at(Dst, *Alias); // expected-warning{{Object constructed by placement new is initialized from the storage it is placed into}} expected-note{{Object constructed by placement new is initialized from the storage it is placed into}}
}

void construct_at_other(Trivial *Dst, Trivial *Src) {
  std::construct_at(Dst, *Src); // no-warning
}

void construct_at_second_argument(TwoArgs *Dst, const int &Other) {
  const int &Alias = Dst->X; // expected-note{{'Alias' initialized here}}
  std::construct_at(Dst, Other, Alias); // expected-warning{{Object constructed by placement new is initialized from the storage it is placed into}} expected-note{{Object constructed by placement new is initialized from the storage it is placed into}}
  // expected-note@-1{{Calling 'construct_at<TwoArgs, const int &, const int &>'}}
  // expected-note@-2{{Returning from 'construct_at<TwoArgs, const int &, const int &>'}}
  // expected-note@Inputs/system-header-simulator-cxx.h:* {{Calling constructor for 'TwoArgs'}}
  // expected-note@Inputs/system-header-simulator-cxx.h:* {{Returning from constructor for 'TwoArgs'}}
}

// Arrays and initializer lists.

void array_trivial(Trivial *Dst) {
  ::new (Dst) Trivial[1]{*Dst}; // expected-warning{{Object constructed by placement new is initialized from the storage it is placed into}} expected-note{{Object constructed by placement new is initialized from the storage it is placed into}}
}

void array_second_element(Trivial *Dst) {
  ::new (Dst) Trivial[2]{Dst[1], Dst[0]}; // expected-warning{{Placement new reads a part of its storage that it has already overwritten}} expected-note{{Placement new reads a part of its storage that it has already overwritten}}
}

void array_other(Trivial *Dst, Trivial *Src) {
  ::new (Dst) Trivial[1]{*Src}; // no-warning
}

struct Agg {
  int X;
  int Y;
};

void aggregate_swapped(Agg *Dst) {
  ::new (Dst) Agg{Dst->Y, Dst->X}; // expected-warning{{Placement new reads a part of its storage that it has already overwritten}} expected-note{{Placement new reads a part of its storage that it has already overwritten}}
}

void paren_aggregate_swapped(Agg *Dst) {
  ::new (Dst) Agg(Dst->Y, Dst->X); // expected-warning{{Placement new reads a part of its storage that it has already overwritten}} expected-note{{Placement new reads a part of its storage that it has already overwritten}}
}

void aggregate_same_order(Agg *Dst) {
  ::new (Dst) Agg{Dst->X, Dst->Y}; // no-warning
}

struct Nested {
  Agg Inner;
  int Z;
};

struct AfterField {
  int Before;
  Agg Inner;
};

void reads_field_before_the_storage(AfterField *Dst) {
  ::new (&Dst->Inner) Agg{0, Dst->Before}; // no-warning
}

void nested_aggregate(Nested *Dst) {
  ::new (Dst) Nested{{Dst->Z, Dst->Inner.X}, 0}; // expected-warning{{Placement new reads a part of its storage that it has already overwritten}} expected-note{{Placement new reads a part of its storage that it has already overwritten}}
}

void aggregate_copy(Agg *Dst) {
  ::new (Dst) Agg{*Dst}; // expected-warning{{Object constructed by placement new is initialized from the storage it is placed into}} expected-note{{Object constructed by placement new is initialized from the storage it is placed into}}
}

struct Triple {
  int X, Y, Z;
};

void aggregate_reported_once(Triple *Dst) {
  ::new (Dst) Triple{Dst->Y, Dst->X, Dst->X}; // expected-warning{{Placement new reads a part of its storage that it has already overwritten}} expected-note{{Placement new reads a part of its storage that it has already overwritten}}
}

void array_reported_once(Trivial *Dst) {
  ::new (Dst) Trivial[2]{*Dst, Dst[0]}; // expected-warning{{Object constructed by placement new is initialized from the storage it is placed into}} expected-note{{Object constructed by placement new is initialized from the storage it is placed into}}
}

struct Padded {
  int A;
  int : 4;
  int B;
  int C;
};

void unnamed_bit_field_skipped(Padded *Dst) {
  ::new (Dst) Padded{0, 0, Dst->B}; // expected-warning{{Placement new reads a part of its storage that it has already overwritten}} expected-note{{Placement new reads a part of its storage that it has already overwritten}}
}

union Variant {
  int A;
  struct {
    int X, Y;
  } S;
};

// FIXME: Fields of unions have symbolic offsets in CSA, so they are not
// compared.
void union_member_list(Variant *Dst) {
  ::new (Dst) Variant{.S = {0, Dst->S.X}}; // no-warning
}

// Only the elements initialized before count, not what precedes the storage.

struct Chars {
  char A, B;
};

struct BitsBeforeStorage {
  unsigned Bits : 4;
  Chars Inner;
};

void bit_field_before_the_storage(BitsBeforeStorage *Dst) {
  ::new (&Dst->Inner) Chars{0, static_cast<char>(Dst->Bits)}; // no-warning
}

struct PaddedBase {
  PaddedBase() = default;
  PaddedBase(const PaddedBase &) = default;
  ~PaddedBase() {}
  int I;
  char C;
};

struct FromPaddedBase {
  char V;
  FromPaddedBase(const PaddedBase &B) : V(B.C) {}
};

struct TailElements {
  char A;
  FromPaddedBase F;
};

struct InTailPadding : PaddedBase {
  TailElements T;
};

void base_before_the_storage(InTailPadding *Dst) {
  ::new (&Dst->T) TailElements{0, static_cast<const PaddedBase &>(*Dst)}; // no-warning
}

struct Bits {
  unsigned A : 4;
  unsigned B : 4;
};

void bit_fields_same_order(Bits *Dst) {
  ::new (Dst) Bits{Dst->A, Dst->B}; // no-warning
}

void bit_fields_swapped(Bits *Dst) {
  ::new (Dst) Bits{Dst->B, Dst->A}; // expected-warning{{Placement new reads a part of its storage that it has already overwritten}} expected-note{{Placement new reads a part of its storage that it has already overwritten}}
}

// The same placement new in another call is a separate target.

void place(Trivial *Dst, const Trivial &Src) { ::new (Dst) Trivial(Src); }

void same_new_expression_in_two_calls(Trivial *A, Trivial *B) {
  place(A, *B); // no-warning
  place(B, *A); // no-warning
}

// Analysis goes on after a report.

void analysis_goes_on_after_report(Trivial *Dst) {
  ::new (Dst) Trivial(*Dst); // expected-warning{{Object constructed by placement new is initialized from the storage it is placed into}} expected-note{{Object constructed by placement new is initialized from the storage it is placed into}}
  int *P = nullptr; // expected-note{{'P' initialized to a null pointer value}}
  *P = 1; // expected-warning{{Dereference of null pointer (loaded from variable 'P')}} expected-note{{Dereference of null pointer (loaded from variable 'P')}}
}

#endif
