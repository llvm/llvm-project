// RUN: %check_clang_tidy -std=c++20-or-later %s safecxx-panicking-call %t
// RUN: %check_clang_tidy -std=c++20-or-later -check-suffixes=,MEMORY %s safecxx-panicking-call %t -- \
// RUN:   -config='{CheckOptions: {safecxx-panicking-call.AllocationFailure: true}}'

#feature on safety

// What the check needs of std2: it knows the functions by their names.
namespace std2 {

template<class T>
struct optional {
  T or_panic(self) safe;
  bool is_some(const self^) safe;
};

template<class T>
struct vector {
  vector() safe;
  vector(const vector^ rhs) safe;
  const T^ operator[](const self^, unsigned long i) safe;
  const T^ front(const self^) safe;
  optional<const T^> get(const self^, unsigned long i) safe;
  void push_back(self^, T t) safe;
  void insert(self^, unsigned long i, T t) safe;
  bool try_push_back(self^, T t) safe;
};

template<class T>
struct box {
  explicit box(T t) safe;
};

template<class T>
struct rc {
  explicit rc(T t) safe;
  rc(const rc^ rhs) safe;
};

namespace chrono {
struct duration {
  duration operator+(self, duration rhs) safe;
  optional<duration> checked_add(self, duration rhs) safe;
};
} // namespace chrono

int subslice(int begin, int end) safe;
[[noreturn]] void panic(const char *message) safe;

namespace detail {
// Not a function the check knows, though it is in std2.
int helper(int x) safe;
} // namespace detail

} // namespace std2

using namespace std2;

// A function of the program's own with a std2 name is not reported.
namespace mine {
int subslice(int x) safe { return x; }
struct vector {
  int front(const self^) safe { return 0; }
};
} // namespace mine

int positions(vector<int>^ v, optional<int> o, chrono::duration d) safe {
  int a = v[0];
  // CHECK-MESSAGES: :[[@LINE-1]]:11: warning: 'vector::operator[]' panics if the position is out of bounds; 'get' or 'get_mut' reports it instead [safecxx-panicking-call]
  int b = *v.front();
  // CHECK-MESSAGES: :[[@LINE-1]]:12: warning: 'vector::front' panics if the container is empty; 'first' or 'first_mut' reports it instead
  int c = o.or_panic();
  // CHECK-MESSAGES: :[[@LINE-1]]:11: warning: 'optional::or_panic' panics if there is no value; 'match' or 'unwrap_or' reports it instead
  chrono::duration twice = d + d;
  // CHECK-MESSAGES: :[[@LINE-1]]:30: warning: 'duration::operator+' panics if the result is out of range; 'checked_add' reports it instead
  int e = subslice(0, 1);
  // CHECK-MESSAGES: :[[@LINE-1]]:11: warning: 'subslice' panics if the position is out of bounds; 'checked_subslice' reports it instead
  if (a == 0) panic("zero");
  // CHECK-MESSAGES: :[[@LINE-1]]:15: warning: 'panic' panics always; std2 has no form of it that doesn't

  // The forms that report it are not flagged, nor a function the check
  // doesn't know, nor the program's own.
  bool some = v.get(0).is_some();
  optional<chrono::duration> sum = d.checked_add(d);
  int other = detail::helper(1) + mine::subslice(1) + mine::vector().front();
  return a + b + c + e + some + other;
}

void memory(vector<int>^ v) safe {
  // A function that panics only when memory runs out is reported only with
  // the option AllocationFailure.
  v.push_back(1);
  // CHECK-MESSAGES-MEMORY: :[[@LINE-1]]:3: warning: 'vector::push_back' panics if memory runs out; 'try_push_back' reports it instead
  box<int> boxed(1);
  // CHECK-MESSAGES-MEMORY: :[[@LINE-1]]:12: warning: 'box::box' panics if memory runs out; 'try_new' or 'try_clone' reports it instead
  vector<int> copy = cpy *v;
  // CHECK-MESSAGES-MEMORY: :[[@LINE-1]]:22: warning: 'vector::vector' panics if memory runs out; 'try_clone' reports it instead
  rc<int> counted(1);
  // CHECK-MESSAGES-MEMORY: :[[@LINE-1]]:11: warning: 'rc::rc' panics if memory runs out; 'try_new' reports it instead

  // One that panics for another reason as well is always reported, and the
  // option adds the second reason.
  v.insert(0, 1);
  // CHECK-MESSAGES: :[[@LINE-1]]:3: warning: 'vector::insert' panics if the position is out of bounds{{(, or if memory runs out)?}}; 'try_insert' reports it instead

  // Never reported: an empty container allocates nothing, a relocation
  // copies nothing, and another owner of an rc shares its allocation.
  vector<int> empty;
  vector<int> moved = rel copy;
  rc<int> shared = cpy counted;
  bool pushed = v.try_push_back(2);
}
