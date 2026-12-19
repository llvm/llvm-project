// RUN: %clang_cc1 --std=c++20 -fsyntax-only -verify -Wdangling -Wreturn-stack-address %s
// RUN: %clang_cc1 --std=c++20 -fsyntax-only -Wno-dangling -Wno-return-stack-address -verify=cfg -Wlifetime-safety %s

#include "Inputs/lifetime-analysis.h"

// ****************************************************************************
// Capture an integer
// ****************************************************************************
namespace capture_int {
struct X {} x;
void captureInt(const int &i [[clang::lifetime_capture_by(x)]], X &x);
void captureRValInt(int &&i [[clang::lifetime_capture_by(x)]], X &x);
void noCaptureInt(int i [[clang::lifetime_capture_by(x)]], X &x);

void temporary_int_capture() {
  captureInt(1,x); // expected-warning {{object whose reference is captured by 'x' will be destroyed at the end of the full-expression}} \
                   // cfg-warning {{temporary object does not live long enough}} \
                   // cfg-note {{destroyed here}}
  use(x);          // cfg-note {{later used here}}
  captureRValInt(1, x); // expected-warning {{object whose reference is captured by 'x' will be destroyed at the end of the full-expression}} \
                        // cfg-warning {{temporary object does not live long enough}} \
                        // cfg-note {{destroyed here}}
use(x);                 // cfg-note {{later used here}}
}

void local_int_capture() {
  {
    int local;
    captureInt(local, x); // cfg-warning {{local variable 'local' does not live long enough}}
  }                       // cfg-note {{destroyed here}}
  use(x);                 // cfg-note {{later used here}}
}

void safe_int_captures() {
  noCaptureInt(1, x);
  int local;
  noCaptureInt(local, x);
}
} // namespace capture_int

// ****************************************************************************
// Capture std::string (gsl owner types)
// ****************************************************************************
namespace capture_string {
struct X {} x;
void captureString(const std::string &s [[clang::lifetime_capture_by(x)]], X &x);
void captureRValString(std::string &&s [[clang::lifetime_capture_by(x)]], X &x);
void noCaptureString(std::string s [[clang::lifetime_capture_by(x)]], X &x);

void temporary_string_capture() {
  captureString(std::string(), x); // expected-warning {{object whose reference is captured by 'x' will be destroyed at the end of the full-expression}} \
                                   // cfg-warning {{temporary object does not live long enough}} \
                                   // cfg-note {{destroyed here}}
  use(x);                          // cfg-note {{later used here}}
  captureRValString(std::string(), x); // expected-warning {{object whose reference is captured by 'x' will be destroyed at the end of the full-expression}} \
                                       // cfg-warning {{temporary object does not live long enough}} \
                                       // cfg-note {{destroyed here}}
  use(x);                              // cfg-note {{later used here}}
}

void local_string_capture() {
  {
    std::string local_string1, local_string2;
    captureString(local_string1, x);                // cfg-warning {{local variable 'local_string1' does not live long enough}}
    captureRValString(std::move(local_string2), x); // cfg-warning {{local variable 'local_string2' does not live long enough}} \
                                                    // cfg-note {{result of call to 'move<std::basic_string<char> &>' aliases the storage of local variable 'local_string2'}}
  }                                                 // cfg-note 2 {{destroyed here}}                                 
  use(x);                                           // cfg-note 2 {{later used here}}
}

void safe_string_captures() {
  noCaptureString(std::string(), x);
  std::string local;
  noCaptureString(local, x);
}
} // namespace capture_string

// ****************************************************************************
// Capture std::string_view (gsl pointer types)
// ****************************************************************************
namespace capture_string_view {
struct X {} x;
void captureStringView(std::string_view s [[clang::lifetime_capture_by(x)]], X &x);
void captureRValStringView(std::string_view &&sv [[clang::lifetime_capture_by(x)]], X &x);
void noCaptureStringView(std::string_view sv, X &x);

std::string_view getLifetimeBoundView(const std::string& s [[clang::lifetimebound]]);
std::string_view getNotLifetimeBoundView(const std::string& s);
const std::string& getLifetimeBoundString(const std::string &s [[clang::lifetimebound]]);
const std::string& getLifetimeBoundString(std::string_view sv [[clang::lifetimebound]]);

void temporary_string_capture() {
  captureStringView(std::string(), x); // expected-warning {{object whose reference is captured by 'x' will be destroyed at the end of the full-expression}} \
                                       // cfg-warning {{temporary object does not live long enough}} \
                                       // cfg-note {{destroyed here}}
  use(x);                              // cfg-note {{later used here}}
  captureRValStringView(std::string(), x); // expected-warning {{object whose reference is captured by 'x' will be destroyed at the end of the full-expression}} \
                                           // cfg-warning {{temporary object does not live long enough}} \
                                           // cfg-note {{destroyed here}}
  use(x);                                  // cfg-note {{later used here}}
}

void local_string_capture() {
  {
    std::string local_string;
    captureStringView(getLifetimeBoundView(local_string), x);  // cfg-warning {{local variable 'local_string' does not live long enough}} \
                                                               // cfg-note {{result of call to 'getLifetimeBoundView' aliases the storage of local variable 'local_string'}}
  }                                                            // cfg-note {{destroyed here}}
  use(x);       // cfg-note {{later used here}}
}

// Lifetimebound captures
void temporary_string_view_lifetimebound_capture() {
  captureStringView(getLifetimeBoundView( // cfg-note {{result of call to 'getLifetimeBoundView' aliases the storage of temporary object}}
  std::string()), x);                     // expected-warning {{object whose reference is captured by 'x' will be destroyed at the end of the full-expression}} \
                                          // cfg-warning {{temporary object does not live long enough}} \
                                          // cfg-note {{destroyed here}}
  use(x);                                 // cfg-note {{later used here}}
  captureStringView(getLifetimeBoundString(std::string()), x);   // expected-warning {{object whose reference is captured by 'x' will be destroyed at the end of the full-expression}} \
                                                                 // cfg-warning {{temporary object does not live long enough}} \
                                                                 // cfg-note {{destroyed here}} \
                                                                 // cfg-note {{result of call to 'getLifetimeBoundString' aliases the storage of temporary object}}
  use(x);                                                        // cfg-note {{later used here}}
  captureRValStringView(getLifetimeBoundView(std::string()), x); // expected-warning {{object whose reference is captured by 'x' will be destroyed at the end of the full-expression}} \
                                                                 // cfg-warning {{temporary object does not live long enough}} \
                                                                 // cfg-note {{result of call to 'getLifetimeBoundView' aliases the storage of temporary object}} \
                                                                 // cfg-note {{destroyed here}}
  use(x);                                                        // cfg-note {{later used here}}
}

void local_string_lifetimebound_capture() {
 {
    std::string local_string;
    captureRValStringView(getLifetimeBoundView(local_string), x); // cfg-warning {{local variable 'local_string' does not live long enough}} \
                                                                  // cfg-note {{result of call to 'getLifetimeBoundView' aliases the storage of local variable 'local_string'}}                                                                                                                        
 }                                                                // cfg-note {{destroyed here}}
 use(x);                                                          // cfg-note {{later used here}}
}

void temporary_nested_lifetimebound_capture() {
  captureStringView(getLifetimeBoundString(getLifetimeBoundView(std::string())), x); // expected-warning {{object whose reference is captured by 'x' will be destroyed at the end of the full-expression}} \
                                                                                     // cfg-warning {{temporary object does not live long enough}} \
                                                                                     // cfg-note {{destroyed here}} \
                                                                                     // cfg-note {{result of call to 'getLifetimeBoundView' aliases the storage of temporary object}} \
                                                                                     // cfg-note {{result of call to 'getLifetimeBoundString' aliases the storage of temporary object}}
  use(x);                                                                            // cfg-note {{later used here}}
  captureStringView(getLifetimeBoundString(getLifetimeBoundString(                   // cfg-note 2 {{result of call to 'getLifetimeBoundString' aliases the storage of temporary object}}
    std::string())), x);  // expected-warning {{object whose reference is captured by 'x' will be destroyed at the end of the full-expression}} \
                          // cfg-warning {{temporary object does not live long enough}} \
                          // cfg-note {{destroyed here}}
  use(x);                 // cfg-note {{later used here}}
}

void safe_captures() {
  std::string_view local_string_view;
  captureStringView(local_string_view, x);
  captureRValStringView(std::move(local_string_view), x);
  captureRValStringView(std::string_view{"abcd"}, x);    
  captureStringView(getNotLifetimeBoundView(std::string()), x);
  captureRValStringView(getNotLifetimeBoundView(std::string()), x);
  noCaptureStringView(local_string_view, x);
  noCaptureStringView(std::string(), x);
  noCaptureStringView(getLifetimeBoundView(std::string()), x);
}
} // namespace capture_string_view

namespace multiple_capture_by_attrs {
struct X {} x1;               // cfg-note {{this global dangles}}
void capture(std::string_view s [[clang::lifetime_capture_by(x1),
                                  clang::lifetime_capture_by_global]],
             X &x1);

void test() {
  capture(std::string(), x1); // expected-warning {{object whose reference is captured by 'x1' will be destroyed at the end of the full-expression}} \
                              // expected-warning {{object whose reference is captured will be destroyed at the end of the full-expression}} \
                              // cfg-warning {{stack memory associated with temporary object escapes to the global variable 'x1' which will dangle}}          
}
} // namespace multiple_capture_by_attrs

// ****************************************************************************
// Capture pointer (eg: std::string*)
// ****************************************************************************
const std::string* getLifetimeBoundPointer(const std::string &s [[clang::lifetimebound]]);
const std::string* getNotLifetimeBoundPointer(const std::string &s);

namespace capture_pointer {
struct X {} x;   // cfg-note {{this global dangles}}
void capturePointer(const std::string* sp [[clang::lifetime_capture_by(x)]], X &x);

void temporary_pointer_lifetimebound_capture() {
  capturePointer(getLifetimeBoundPointer(std::string()), x); // expected-warning {{object whose reference is captured by 'x' will be destroyed at the end of the full-expression}} \
                                                             // cfg-warning {{temporary object does not live long enough}} \
                                                             // cfg-note {{destroyed here}} \
                                                             // cfg-note {{result of call to 'getLifetimeBoundPointer' aliases the storage of temporary object}}
  use(x);                                                    // cfg-note {{later used here}}
}

void temporary_nested_lifetimebound_capture() {
  capturePointer(getLifetimeBoundPointer(*getLifetimeBoundPointer( // cfg-note 2 {{result of call to 'getLifetimeBoundPointer' aliases the storage of temporary object because parameter 's' is marked as lifetimebound}}
    std::string())), x);  // expected-warning {{object whose reference is captured by 'x' will be destroyed at the end of the full-expression}} \
                          // cfg-warning {{stack memory associated with temporary object escapes to the global variable 'x' which will dangle}}
}

void safe_capture() {
  capturePointer(getNotLifetimeBoundPointer(std::string()), x);
}
} // namespace capture_pointer

// ****************************************************************************
// Arrays and initializer lists.
// ****************************************************************************
namespace init_lists {
struct X {} x;    // cfg-note {{this global dangles}}
void captureVector(const std::vector<int> &a [[clang::lifetime_capture_by(x)]], X &x);
void captureArray(int array [[clang::lifetime_capture_by(x)]] [2], X &x);
void captureInitList(std::initializer_list<int> abc [[clang::lifetime_capture_by(x)]], X &x);

std::initializer_list<int> getLifetimeBoundInitList(std::initializer_list<int> abc [[clang::lifetimebound]]);

void temporary_vector_capture() {
  captureVector({1, 2, 3}, x); // expected-warning {{object whose reference is captured by 'x' will be destroyed at the end of the full-expression}} \
                               // cfg-warning {{temporary object does not live long enough}} \
                               // cfg-note {{destroyed here}}
  use(x);                      // cfg-note {{later used here}}
  captureVector(std::vector<int>{}, x); // expected-warning {{object whose reference is captured by 'x' will be destroyed at the end of the full-expression}} \
                                        // cfg-warning {{temporary object does not live long enough}} \
                                        // cfg-note {{destroyed here}}
  use(x);                               // cfg-note {{later used here}}
}

void local_vector_capture() {
  {
    std::vector<int> local_vector;
    captureVector(local_vector, x);    // cfg-warning {{local variable 'local_vector' does not live long enough}}
  }                                    // cfg-note {{destroyed here}}
  use(x);                              // cfg-note {{later used here}}
}

void local_array_capture() {
  int local_array[2]; 
  captureArray(local_array, x);      // cfg-warning {{stack memory associated with local variable 'local_array' escapes to the global variable 'x' which will dangle}}
}

// FIXME: Add support for initializer lists in -Wlifetime-safety
void initializer_list_capture() {
  captureInitList({1, 2}, x); // expected-warning {{object whose reference is captured by 'x' will be destroyed at the end of the full-expression}}
  captureInitList(getLifetimeBoundInitList({1, 2}), x); // expected-warning {{object whose reference is captured by 'x' will be destroyed at the end of the full-expression}}                                
}
} // namespace init_lists

// ****************************************************************************
// Implicit object param 'this' is captured
// ****************************************************************************
namespace this_is_captured {
struct X {} x;    // cfg-note {{this global dangles}}
struct S {
  void gets_captured_by(X &x) [[clang::lifetime_capture_by(x)]];
};

void test() {
  S{}.gets_captured_by(x); // expected-warning {{object whose reference is captured by 'x' will be destroyed at the end of the full-expression}} \
                  // cfg-warning {{temporary object does not live long enough}} \
                  // cfg-note {{temporary object is destroyed here}}
  use(x);        // cfg-note {{later used here}}
  S s;            
  s.gets_captured_by(x);   // cfg-warning {{stack memory associated with local variable 's' escapes to the global variable 'x' which will dangle}}
}
} // namespace this_is_captured

namespace method_decl_capture {
struct Container {
  const void* stored = nullptr;
  void add(const void* s) { stored = s; }
};
struct Obj {
  void register_into(Container& c) const [[clang::lifetime_capture_by(c)]] {
    c.add(this);
  }
};
void test() {
  Container c;
  {
    Obj local_obj;
    local_obj.register_into(c);   // cfg-warning {{local variable 'local_obj' does not live long enough}}
  }                               // cfg-note {{local variable 'local_obj' is destroyed here}}
  use(c);                // cfg-note {{later used here}}
}
} // namespace method_decl_capture

namespace method_redecl_capture {
struct X {} x;
struct S {
  void gets_captured_by(X &x) [[clang::lifetime_capture_by(x)]];
};

void S::gets_captured_by(X &x) {
  return;
}

void test() {
  {
    S s;
    s.gets_captured_by(x);   // cfg-warning {{local variable 's' does not live long enough}}
  }                          // cfg-note {{local variable 's' is destroyed here}}
  
  use(x);                   // cfg-note {{later used here}}
}
} // namespace method_redecl_capture

namespace template_method_redecl_capture {
struct X {} x;

template<typename T>
struct S {
  void gets_captured_by(X &x);
};

template<typename T>
void S<T>::gets_captured_by(X &x)  [[clang::lifetime_capture_by(x)]] {
}

void test() {
  {
    S<int> s;
    s.gets_captured_by(x);    // cfg-warning {{local variable 's' does not live long enough}}
  }                           // cfg-note {{local variable 's' is destroyed here}}
  
  use(x);                    // cfg-note {{later used here}}
}

} // template_method_redecl_capture

namespace temporary_capturing_object {
struct S {
  void add(const int& x [[clang::lifetime_capture_by_this]]);
};

void test() {
  // We still give an warning even the capturing object is a temoprary.
  // It is possible that the capturing object uses the captured object in its
  // destructor.
  S().add(1); // expected-warning {{object whose reference is captured}}
  S{}.add(1); // expected-warning {{object whose reference is captured}}
}
} // namespace ignore_temporary_class_object

// ****************************************************************************
// Capture by Global and Unknown.
// ****************************************************************************
namespace capture_by_global_unknown {
void captureByGlobal(std::string_view s [[clang::lifetime_capture_by_global]]);
void captureByUnknown(std::string_view s [[clang::lifetime_capture_by_unknown]]);

std::string_view getLifetimeBoundView(const std::string& s [[clang::lifetimebound]]);

// FIXME: Add support for capture by global and unknown in -Wlifetime-safety
void test() {
  std::string_view local_string_view;
  std::string local_string;
  // capture by global.
  captureByGlobal(std::string()); // expected-warning {{object whose reference is captured will be destroyed at the end of the full-expression}}
  captureByGlobal(getLifetimeBoundView(std::string())); // expected-warning {{object whose reference is captured will be destroyed at the end of the full-expression}}
  captureByGlobal(local_string);
  captureByGlobal(local_string_view);

  // capture by unknown.
  captureByUnknown(std::string()); // expected-warning {{object whose reference is captured will be destroyed at the end of the full-expression}}
  captureByUnknown(getLifetimeBoundView(std::string())); // expected-warning {{object whose reference is captured will be destroyed at the end of the full-expression}}
  captureByUnknown(local_string);
  captureByUnknown(local_string_view);
}
} // namespace capture_by_global_unknown

// ****************************************************************************
// Member functions: Capture by 'this'
// ****************************************************************************
namespace capture_by_this {
struct S {
  void captureInt(const int& x [[clang::lifetime_capture_by_this]]);
  void captureView(std::string_view sv [[clang::lifetime_capture_by_this]]);
};
std::string_view getLifetimeBoundView(const std::string& s [[clang::lifetimebound]]);
std::string_view getNotLifetimeBoundView(const std::string& s);
const std::string& getLifetimeBoundString(const std::string &s [[clang::lifetimebound]]);

void temporary_capture_by_this() {
  S s;
  s.captureInt(1); // expected-warning {{object whose reference is captured by 's' will be destroyed at the end of the full-expression}} \
                   // cfg-warning {{temporary object does not live long enough}} \
                   // cfg-note {{destroyed here}}
  use(s);          // cfg-note {{later used here}}
  s.captureView(std::string()); // expected-warning {{object whose reference is captured by 's' will be destroyed at the end of the full-expression}} \
                                // cfg-warning {{temporary object does not live long enough}} \
                                // cfg-note {{destroyed here}}
  use(s);                       // cfg-note {{later used here}}
}

void lifetimebound_capture_by_this() {
  S s;
  s.captureView(getLifetimeBoundView(std::string()));    // expected-warning {{object whose reference is captured by 's' will be destroyed at the end of the full-expression}} \
                                                         // cfg-warning {{temporary object does not live long enough}} \
                                                         // cfg-note {{destroyed here}} \
                                                         // cfg-note {{esult of call to 'getLifetimeBoundView' aliases the storage of temporary object}}
  use(s);                                                // cfg-note {{later used here}}
  s.captureView(getLifetimeBoundString(std::string()));  // expected-warning {{object whose reference is captured by 's' will be destroyed at the end of the full-expression}} \
                                                         // cfg-warning {{temporary object does not live long enough}} \
                                                         // cfg-note {{destroyed here}} \
                                                         // cfg-note {{result of call to 'getLifetimeBoundString' aliases the storage of temporary object}}
  use(s);                                                // cfg-note {{later used here}}
  s.captureView(getNotLifetimeBoundView(std::string()));
}  
} // namespace capture_by_this

// ****************************************************************************
// Struct with field as a reference
// ****************************************************************************
namespace reference_field {
struct X {} x;
struct Foo {
  const int& b;
};
void captureField(Foo param [[clang::lifetime_capture_by(x)]], X &x);
void test() {
  captureField(Foo{
    1 // expected-warning {{object whose reference is captured by 'x' will be destroyed at the end of the full-expression}}
  }, x);
  int local;
  captureField(Foo{local}, x);
}
} // namespace reference_field

// ****************************************************************************
// Capture default argument.
// ****************************************************************************
namespace default_arg {
struct X {} x;
void captureDefaultArg(X &x, std::string_view s [[clang::lifetime_capture_by(x)]] = std::string());

std::string_view getLifetimeBoundView(const std::string& s [[clang::lifetimebound]]);

void useCaptureDefaultArg() {
  X x;
  captureDefaultArg(x); // FIXME: Diagnose temporary default arg.
  captureDefaultArg(x, std::string("temp")); // expected-warning {{object whose reference is captured by 'x' will be destroyed at the end of the full-expression}}
  captureDefaultArg(x, getLifetimeBoundView(std::string())); // expected-warning {{object whose reference is captured by 'x' will be destroyed at the end of the full-expression}}
  std::string local;
  captureDefaultArg(x, local);
}
} // namespace default_arg 

// ****************************************************************************
// Container: *No* distinction between pointer-like and other element type
// ****************************************************************************
namespace containers_no_distinction {
template<class T>
struct MySet {
  void insert(T&& t [[clang::lifetime_capture_by_this]]);
  void insert(const T& t [[clang::lifetime_capture_by_this]]);
};
void user_defined_containers() {
  MySet<int> set_of_int;
  set_of_int.insert(1); // expected-warning {{object whose reference is captured by 'set_of_int' will be destroyed at the end of the full-expression}} \
                        // cfg-warning {{temporary object does not live long enough}} \
                        // cfg-note {{destroyed here}}
  use(set_of_int);      // cfg-note {{later used here}}
  MySet<std::string_view> set_of_sv;
  set_of_sv.insert(std::string());       // expected-warning {{object whose reference is captured by 'set_of_sv' will be destroyed at the end of the full-expression}} \
                                         // cfg-warning {{temporary object does not live long enough}} \
                                         // cfg-note {{destroyed here}}
  use(set_of_sv);                        // cfg-note {{later used here}}
  set_of_sv.insert(std::string_view());
  use(set_of_sv);
                                    
}
} // namespace containers_no_distinction

// ****************************************************************************
// Container: Different for pointer-like and other element type.
// ****************************************************************************
namespace conatiners_with_different {
template<typename T> struct IsPointerLikeTypeImpl : std::false_type {};
template<> struct IsPointerLikeTypeImpl<std::string_view> : std::true_type {};
template<typename T> concept IsPointerLikeType = std::is_pointer<T>::value || IsPointerLikeTypeImpl<T>::value;

template<class T> struct MyVector {
  void push_back(T&& t [[clang::lifetime_capture_by_this]]) requires IsPointerLikeType<T>;
  void push_back(const T& t [[clang::lifetime_capture_by_this]]) requires IsPointerLikeType<T>;

  void push_back(T&& t) requires (!IsPointerLikeType<T>);
  void push_back(const T& t) requires (!IsPointerLikeType<T>);
};

std::string_view getLifetimeBoundView(const std::string& s [[clang::lifetimebound]]);

void use_container() {
  std::string local;

  MyVector<std::string> vector_of_string;
  vector_of_string.push_back(std::string()); // Ok.
  
  MyVector<std::string_view> vector_of_view;
  vector_of_view.push_back(std::string()); // expected-warning {{object whose reference is captured by 'vector_of_view' will be destroyed at the end of the full-expression}} \
                                           // cfg-warning {{temporary object does not live long enough}} \
                                           // cfg-note {{destroyed here}}
  use(vector_of_view);                     // cfg-note {{later used here}}
  vector_of_view.push_back(getLifetimeBoundView(std::string())); // expected-warning {{object whose reference is captured by 'vector_of_view' will be destroyed at the end of the full-expression}} \
                                                                 // cfg-warning {{temporary object does not live long enough}} \
                                                                 // cfg-note {{destroyed here}} \
                                                                 // cfg-note {{result of call to 'getLifetimeBoundView' aliases the storage of temporary object}}
  use(vector_of_view);                                           // cfg-note {{later used here}}

  MyVector<const std::string*> vector_of_pointer;
  vector_of_pointer.push_back(getLifetimeBoundPointer(std::string())); // expected-warning {{object whose reference is captured by 'vector_of_pointer' will be destroyed at the end of the full-expression}} \
                                                                       // cfg-warning {{temporary object does not live long enough}} \
                                                                       // cfg-note {{destroyed here}} \
                                                                       // cfg-note {{result of call to 'getLifetimeBoundPointer' aliases the storage of temporary object}}
  use(vector_of_pointer);                                              // cfg-note {{later used here}}
  vector_of_pointer.push_back(getLifetimeBoundPointer(*getLifetimeBoundPointer(std::string()))); // expected-warning {{object whose reference is captured by 'vector_of_pointer' will be destroyed at the end of the full-expression}} \
                                                                                                 // cfg-warning {{temporary object does not live long enough}} \
                                                                                                 // cfg-note {{destroyed here}} \
                                                                                                 // cfg-note 2 {{result of call to 'getLifetimeBoundPointer' aliases the storage of temporary object}}
  use(vector_of_pointer);                                                                        // cfg-note {{later used here}}
  vector_of_pointer.push_back(getLifetimeBoundPointer(local));
  vector_of_pointer.push_back(getNotLifetimeBoundPointer(std::string()));
  use(vector_of_pointer);
}

// ****************************************************************************
// Container: For user defined view types
// ****************************************************************************
struct [[gsl::Pointer()]] MyStringView : public std::string_view {
  MyStringView();
  MyStringView(std::string_view&&);
  MyStringView(const MyStringView&);
  MyStringView(const std::string&);
};
template<> struct IsPointerLikeTypeImpl<MyStringView> : std::true_type {};

std::optional<std::string_view> getOptionalSV();
std::optional<std::string> getOptionalS();
std::optional<MyStringView> getOptionalMySV();
MyStringView getMySV();

class MyStringViewNotPointer : public std::string_view {};
std::optional<MyStringViewNotPointer> getOptionalMySVNotP();
MyStringViewNotPointer getMySVNotP();

std::string_view getLifetimeBoundView(const std::string& s [[clang::lifetimebound]]);
std::string_view getNotLifetimeBoundView(const std::string& s);
const std::string& getLifetimeBoundString(const std::string &s [[clang::lifetimebound]]);
const std::string& getLifetimeBoundString(std::string_view sv [[clang::lifetimebound]]);

void use_my_view() {
  std::string local;
  MyVector<MyStringView> vector_of_my_view;
  vector_of_my_view.push_back(getMySV());
  use(vector_of_my_view);
  vector_of_my_view.push_back(MyStringView{});
  use(vector_of_my_view);
  vector_of_my_view.push_back(std::string_view{});
  use(vector_of_my_view);
  vector_of_my_view.push_back(std::string{});       // expected-warning {{object whose reference is captured by 'vector_of_my_view' will be destroyed at the end of the full-expression}} \
                                                    // cfg-warning {{temporary object does not live long enough}} \
                                                    // cfg-note {{destroyed here}}
  use(vector_of_my_view);                           // cfg-note {{later used here}}
  vector_of_my_view.push_back(getLifetimeBoundView(std::string{})); // expected-warning {{object whose reference is captured by 'vector_of_my_view' will be destroyed at the end of the full-expression}} \
                                                    // cfg-warning {{temporary object does not live long enough}} \
                                                    // cfg-note {{destroyed here}} \
                                                    // cfg-note {{result of call to 'getLifetimeBoundView' aliases the storage of temporary object}}
  use(vector_of_my_view);                           // cfg-note {{later used here}}
  vector_of_my_view.push_back(getLifetimeBoundString(getLifetimeBoundView(std::string{}))); // expected-warning {{object whose reference is captured by 'vector_of_my_view' will be destroyed at the end of the full-expression}} \
                                                    // cfg-warning {{temporary object does not live long enough}} \
                                                    // cfg-note {{destroyed here}} \
                                                    // cfg-note {{esult of call to 'getLifetimeBoundView' aliases the storage of temporary object}} \
                                                    // cfg-note {{result of call to 'getLifetimeBoundString' aliases the storage of temporary object}}
  use(vector_of_my_view);                           // cfg-note {{later used here}}
  vector_of_my_view.push_back(getNotLifetimeBoundView(getLifetimeBoundString(getLifetimeBoundView(std::string{}))));
  use(vector_of_my_view);
  
  // Use with container of other view types.
  MyVector<std::string_view> vector_of_view;
  vector_of_view.push_back(getMySV());
  use(vector_of_view);
  vector_of_view.push_back(getMySVNotP());
  use(vector_of_view);
}

// ****************************************************************************
// Container: Use with std::optional<view> (owner<pointer> types)
// ****************************************************************************
void use_with_optional_view() {
  MyVector<std::string_view> vector_of_view;

  std::optional<std::string_view> optional_of_view;
  vector_of_view.push_back(optional_of_view.value());
  vector_of_view.push_back(getOptionalS().value());      // expected-warning {{object whose reference is captured by 'vector_of_view' will be destroyed at the end of the full-expression}} \
                                                         // cfg-warning {{temporary object does not live long enough}} \
                                                         // cfg-note {{destroyed here}} \
                                                         // cfg-note {{result of call to 'value' aliases the storage of temporary object}}                                                         
  use(vector_of_view);                                   // cfg-note {{later used here}}
  vector_of_view.push_back(getOptionalSV().value());
  use(vector_of_view);
  vector_of_view.push_back(getOptionalMySV().value());
  use(vector_of_view);
  vector_of_view.push_back(getOptionalMySVNotP().value());
}
} // namespace conatiners_with_different

// ****************************************************************************
// Capture 'temporary' views
// ****************************************************************************
namespace temporary_views {
void capture1(std::string_view s [[clang::lifetime_capture_by(x)]], std::vector<std::string_view>& x);

// Intended to capture the "string_view" itself
void capture2(const std::string_view& s [[clang::lifetime_capture_by(x)]], std::vector<std::string_view*>& x);
// Intended to capture the pointee of the "string_view"
void capture3(const std::string_view& s [[clang::lifetime_capture_by(x)]], std::vector<std::string_view>& x);

void test() {
  std::vector<std::string_view> x1;
  capture1(std::string(), x1); // expected-warning {{object whose reference is captured by 'x1' will be destroyed at the end of the full-expression}} \
                               // cfg-warning {{temporary object does not live long enough}} \
                               // cfg-note {{destroyed here}}
  use(x1);                     // cfg-note {{later used here}}
  capture1(std::string_view(), x1);

  std::vector<std::string_view*> x2;
  // Clang considers 'const std::string_view&' to refer to the owner
  // 'std::string' and not 'std::string_view'. Therefore no diagnostic here.
  capture2(std::string_view(), x2);
  use(x2);
  capture2(std::string(), x2);       // expected-warning {{object whose reference is captured by 'x2' will be destroyed at the end of the full-expression}} \
                                     // cfg-warning {{temporary object does not live long enough}} \
                                     // cfg-note {{destroyed here}}
  use(x2);                           // cfg-note {{later used here}}
  
  std::vector<std::string_view> x3;
  capture3(std::string_view(), x3);
  use(x3);
  capture3(std::string(), x3);       // expected-warning {{object whose reference is captured by 'x3' will be destroyed at the end of the full-expression}} \
                                     // cfg-warning {{temporary object does not live long enough}}  \
                                     // cfg-note {{destroyed here}}
  use(x3);                           // cfg-note {{later used here}}
}
} // namespace temporary_views

// ****************************************************************************
// Inferring annotation for STL containers
// ****************************************************************************
namespace inferred_capture_by {
const std::string* getLifetimeBoundPointer(const std::string &s [[clang::lifetimebound]]);
const std::string* getNotLifetimeBoundPointer(const std::string &s);

std::string_view getLifetimeBoundView(const std::string& s [[clang::lifetimebound]]);
std::string_view getNotLifetimeBoundView(const std::string& s);
void test() {
  std::vector<std::string_view> views;
  views.push_back(std::string()); // expected-warning {{object whose reference is captured by 'views' will be destroyed at the end of the full-expression}} \
                                  // cfg-warning {{temporary object does not live long enough}} \
                                  // cfg-note {{destroyed here}}
  use(views);                     // cfg-note {{later used here}}
  views.insert(views.begin(), 
            std::string());       // expected-warning {{object whose reference is captured by 'views' will be destroyed at the end of the full-expression}} \
                                  // cfg-warning {{temporary object does not live long enough}} \
                                  // cfg-note {{destroyed here}}
  use(views);                     // cfg-note {{later used here}}
  views.push_back(getLifetimeBoundView(std::string()));    // expected-warning {{object whose reference is captured by 'views' will be destroyed at the end of the full-expression}} \
                                                           // cfg-warning {{temporary object does not live long enough}} \
                                                           // cfg-note {{destroyed here}} \
                                                           // cfg-note {{result of call to 'getLifetimeBoundView' aliases the storage of temporary object}}
  use(views);                                              // cfg-note {{later used here}}
  views.push_back(getNotLifetimeBoundView(std::string()));
  use(views);
  {
      std::string local1, local2;
      views.push_back(local1);    // cfg-warning {{local variable 'local1' does not live long enough}}
      use(views);
      views.insert(views.end(), local2);  // cfg-warning {{local variable 'local2' does not live long enough}}
  }                                       // cfg-note 2 {{destroyed here}}                                       
  use(views);                             // cfg-note 2 {{later used here}}

  std::vector<std::string> strings;
  strings.push_back(std::string());
  use(views);
  strings.insert(strings.begin(), std::string());

  std::vector<const std::string*> pointers;
  pointers.push_back(getLifetimeBoundPointer(std::string()));
  use(views);
  std::string local;
  pointers.push_back(&local);
  use(views);
}

namespace with_span {
// Templated view types.
template<typename T>
struct [[gsl::Pointer]] Span {
  Span(const std::vector<T> &V);
};

void test() {
  std::vector<Span<int>> spans;
  spans.push_back(std::vector<int>{1, 2, 3}); // expected-warning {{object whose reference is captured by 'spans' will be destroyed at the end of the full-expression}} \
                                              // cfg-warning {{temporary object does not live long enough}} \
                                              // cfg-note {{destroyed here}}
  use(spans);                                 // cfg-note {{later used here}}
  {
    std::vector<int> local;
    spans.push_back(local);    // cfg-warning {{local variable 'local' does not live long enough}}         
  }                            // cfg-note {{destroyed here}}                        
  use(spans);                  // cfg-note {{later used here}}
}
} // namespace with_span

namespace emplace {
template<typename T>
struct [[gsl::Pointer]] Span {
  Span(const std::vector<T> &V);
};

void vector_and_optional(std::string_view outer_sv,
                         const std::string &outer_str) {
  std::vector<std::string_view> views;
  views.emplace_back(std::string()); // expected-warning {{object whose reference is captured by 'views' will be destroyed at the end of the full-expression}} \
                                     // cfg-warning {{temporary object does not live long enough}} \
                                     // cfg-note {{destroyed here}}
  use(views);                        // cfg-note {{later used here}}

  views.emplace(views.cbegin(),
                std::string());      // expected-warning {{object whose reference is captured by 'views' will be destroyed at the end of the full-expression}} \
                                     // cfg-warning {{temporary object does not live long enough}} \
                                     // cfg-note {{destroyed here}}
  use(views);                        // cfg-note {{later used here}}

  views.emplace_back(getLifetimeBoundView(std::string())); // expected-warning {{object whose reference is captured by 'views' will be destroyed at the end of the full-expression}} \
                                                           // cfg-warning {{temporary object does not live long enough}} \
                                                           // cfg-note {{destroyed here}} \
                                                           // cfg-note {{result of call to 'getLifetimeBoundView' aliases the storage of temporary object}}
  use(views);                                              // cfg-note {{later used here}}

  views.emplace_back(getNotLifetimeBoundView(std::string()));
  views.emplace_back(outer_sv);
  views.emplace_back(outer_str);
  views.emplace(views.cbegin(), outer_sv);
  {
    std::string_view local_sv = outer_sv;
    views.emplace_back(local_sv);
    views.emplace_back(std::move(local_sv));
    views.emplace_back(std::string_view("lit"));
  }
  use(views);

  {
    std::string local1, local2;
    views.emplace_back(local1);              // cfg-warning {{local variable 'local1' does not live long enough}}
    views.emplace(views.cbegin(), local2);   // cfg-warning {{local variable 'local2' does not live long enough}}
  }                                          // cfg-note 2 {{destroyed here}}
  use(views);                                // cfg-note 2 {{later used here}}

  std::vector<Span<int>> spans;
  spans.emplace_back(std::vector<int>{1, 2, 3}); // expected-warning {{object whose reference is captured by 'spans' will be destroyed at the end of the full-expression}} \
                                                 // cfg-warning {{temporary object does not live long enough}} \
                                                 // cfg-note {{destroyed here}}
  use(spans);                                    // cfg-note {{later used here}}
  {
    std::vector<int> local;
    spans.emplace_back(local); // cfg-warning {{local variable 'local' does not live long enough}}
  }                            // cfg-note {{destroyed here}}
  use(spans);                  // cfg-note {{later used here}}

  std::optional<std::string_view> opt;
  opt.emplace(std::string()); // expected-warning {{object whose reference is captured by 'opt' will be destroyed at the end of the full-expression}} \
                              // cfg-warning {{temporary object does not live long enough}} \
                              // cfg-note {{destroyed here}}
  use(opt);                   // cfg-note {{later used here}}
  {
    std::string local;
    opt.emplace(local); // cfg-warning {{local variable 'local' does not live long enough}}
  }                     // cfg-note {{destroyed here}}
  use(opt);             // cfg-note {{later used here}}

  std::set<std::string_view> s;
  s.emplace(std::string()); // expected-warning {{object whose reference is captured by 's' will be destroyed at the end of the full-expression}} \
                            // cfg-warning {{temporary object does not live long enough}} \
                            // cfg-note {{destroyed here}}
  use(s);                   // cfg-note {{later used here}}
  s.insert(std::string());  // expected-warning {{object whose reference is captured by 's' will be destroyed at the end of the full-expression}} \
                            // cfg-warning {{temporary object does not live long enough}} \
                            // cfg-note {{destroyed here}}
  use(s);                   // cfg-note {{later used here}}

  std::deque<std::string_view> d;
  d.emplace_front(std::string()); // expected-warning {{object whose reference is captured by 'd' will be destroyed at the end of the full-expression}} \
                                  // cfg-warning {{temporary object does not live long enough}} \
                                  // cfg-note {{destroyed here}}
  use(d);                         // cfg-note {{later used here}}

  std::forward_list<std::string_view> fl;
  fl.emplace_after(fl.cbefore_begin(),
                   std::string()); // expected-warning {{object whose reference is captured by 'fl' will be destroyed at the end of the full-expression}} \
                                   // cfg-warning {{temporary object does not live long enough}} \
                                   // cfg-note {{destroyed here}}
  use(fl);                         // cfg-note {{later used here}}

  std::stack<std::string_view> st;
  st.emplace(std::string()); // expected-warning {{object whose reference is captured by 'st' will be destroyed at the end of the full-expression}} \
                             // cfg-warning {{temporary object does not live long enough}} \
                             // cfg-note {{destroyed here}}
  use(st);                   // cfg-note {{later used here}}

  std::queue<std::string_view> q;
  q.emplace(std::string()); // expected-warning {{object whose reference is captured by 'q' will be destroyed at the end of the full-expression}} \
                            // cfg-warning {{temporary object does not live long enough}} \
                            // cfg-note {{destroyed here}}
  use(q);                   // cfg-note {{later used here}}
}

void maps(std::string_view outer_sv) {
  std::map<std::string, std::string_view> m;
  m.emplace("k", std::string());     // expected-warning {{object whose reference is captured by 'm' will be destroyed at the end of the full-expression}} \
                                     // cfg-warning {{temporary object does not live long enough}} \
                                     // cfg-note {{destroyed here}}
  use(m);                            // cfg-note {{later used here}}
  m.try_emplace("k", std::string()); // expected-warning {{object whose reference is captured by 'm' will be destroyed at the end of the full-expression}} \
                                     // cfg-warning {{temporary object does not live long enough}} \
                                     // cfg-note {{destroyed here}}
  use(m);                            // cfg-note {{later used here}}
  m.emplace_hint(m.end(), "k",
                 std::string());     // expected-warning {{object whose reference is captured by 'm' will be destroyed at the end of the full-expression}} \
                                     // cfg-warning {{temporary object does not live long enough}} \
                                     // cfg-note {{destroyed here}}
  use(m);                            // cfg-note {{later used here}}

  // Owning key in map<string, string_view> must not warn.
  {
    std::string local_key;
    m.emplace(std::string_view(local_key), outer_sv);
    m.emplace(std::string(), outer_sv);
    m.try_emplace(local_key, outer_sv);
    m.try_emplace(std::string(), outer_sv);
    m.emplace(std::piecewise_construct, local_key, outer_sv); // 3 args: skipped
  }
  use(m);

  // Both key and mapped type are gsl::Pointer.
  std::map<std::string_view, std::string_view> m_sv;
  m_sv.try_emplace(outer_sv);
  m_sv.try_emplace(std::string());                    // expected-warning {{object whose reference is captured by 'm_sv' will be destroyed at the end of the full-expression}} \
                                                      // cfg-warning {{temporary object does not live long enough}} \
                                                      // cfg-note {{destroyed here}}
  use(m_sv);                                          // cfg-note {{later used here}}
  m_sv.try_emplace(outer_sv, std::string());          // expected-warning {{object whose reference is captured by 'm_sv' will be destroyed at the end of the full-expression}} \
                                                      // cfg-warning {{temporary object does not live long enough}} \
                                                      // cfg-note {{destroyed here}}
  use(m_sv);                                          // cfg-note {{later used here}}
  m_sv.try_emplace(std::string(), outer_sv);          // expected-warning {{object whose reference is captured by 'm_sv' will be destroyed at the end of the full-expression}} \
                                                      // cfg-warning {{temporary object does not live long enough}} \
                                                      // cfg-note {{destroyed here}}
  use(m_sv);                                          // cfg-note {{later used here}}
  m_sv.try_emplace(m_sv.end(), outer_sv,
                   std::string());                    // expected-warning {{object whose reference is captured by 'm_sv' will be destroyed at the end of the full-expression}} \
                                                      // cfg-warning {{temporary object does not live long enough}} \
                                                      // cfg-note {{destroyed here}}
  use(m_sv);                                          // cfg-note {{later used here}}
  {
    std::string local1, local2;
    m_sv.try_emplace(outer_sv, local1); // cfg-warning {{local variable 'local1' does not live long enough}}
    m_sv.try_emplace(local2, outer_sv); // cfg-warning {{local variable 'local2' does not live long enough}}
  }                                     // cfg-note 2 {{destroyed here}}
  use(m_sv);                            // cfg-note 2 {{later used here}}

  // insert_or_assign: owning mapped_type must not warn even when passed a view
  // to a temporary, regardless of whether key_type is owning or gsl::Pointer.
  std::map<std::string, std::string> m_str_str;
  m_str_str.insert_or_assign("k", std::string_view(std::string()));
  use(m_str_str);

  std::map<std::string_view, std::string> m_sv_str;
  m_sv_str.insert_or_assign(outer_sv, std::string_view(std::string()));
  m_sv_str.insert_or_assign(std::string(), std::string()); // expected-warning {{object whose reference is captured by 'm_sv_str' will be destroyed at the end of the full-expression}} \
                                                           // cfg-warning {{temporary object does not live long enough}} \
                                                           // cfg-note {{destroyed here}}
  use(m_sv_str);                                           // cfg-note {{later used here}}

  m.insert_or_assign("k", std::string()); // expected-warning {{object whose reference is captured by 'm' will be destroyed at the end of the full-expression}} \
                                          // cfg-warning {{temporary object does not live long enough}} \
                                          // cfg-note {{destroyed here}}
  use(m);                                 // cfg-note {{later used here}}
  m_sv.insert_or_assign(m_sv.end(), outer_sv,
                        std::string());   // expected-warning {{object whose reference is captured by 'm_sv' will be destroyed at the end of the full-expression}} \
                                          // cfg-warning {{temporary object does not live long enough}} \
                                          // cfg-note {{destroyed here}}
  use(m_sv);                              // cfg-note {{later used here}}

  std::unordered_map<std::string_view, int> um;
  um.emplace(std::string(), 1); // expected-warning {{object whose reference is captured by 'um' will be destroyed at the end of the full-expression}} \
                                // cfg-warning {{temporary object does not live long enough}} \
                                // cfg-note {{destroyed here}}
  use(um);                      // cfg-note {{later used here}}
}

void owning_and_raw_pointer_containers() {
  std::vector<std::string> strings;
  strings.emplace_back(std::string_view(std::string()));
  {
    std::string local;
    strings.emplace_back(std::string_view(local));
    strings.emplace(strings.cbegin(), std::string_view(local));
  }
  use(strings);

  std::optional<std::string> opt_str;
  opt_str.emplace(std::string_view(std::string()));
  {
    std::string local;
    opt_str.emplace(std::string_view(local));
  }
  use(opt_str);

  // Heterogeneous insert / operator[] into owning containers must not warn.
  std::set<std::string> str_set;
  str_set.insert(std::string_view(std::string()));
  {
    std::string local;
    str_set.insert(std::string_view(local));
  }
  use(str_set);

  std::map<std::string, int> str_map;
  str_map[std::string_view(std::string())] = 1;
  {
    std::string local;
    str_map[std::string_view(local)] = 2;
  }
  use(str_map);

  std::vector<const std::string*> pointers;
  pointers.emplace_back(getLifetimeBoundPointer(std::string()));
  {
    std::string local;
    pointers.emplace_back(&local);
  }
  use(pointers);
}
} // namespace emplace

namespace stl_wrapper_ctors {
struct [[gsl::Pointer]] MyView {
  operator std::string_view() const;
};

struct [[gsl::Pointer]] Handle {};
Handle borrow(const std::string& s [[clang::lifetimebound]]);

void temp_ctors() {
  std::optional<std::string_view> o1(std::string("tmp")); // expected-warning {{object backing the pointer will be destroyed}} \
                                                          // cfg-warning {{temporary object does not live long enough}} \
                                                          // cfg-note {{destroyed here}}
  std::optional<std::string_view> o2(std::in_place, std::string("tmp")); // expected-warning {{object backing the pointer will be destroyed}} \
                                                                         // cfg-warning {{temporary object does not live long enough}} \
                                                                         // cfg-note {{destroyed here}}
  std::optional<Handle> o3(borrow(std::string("tmp"))); // expected-warning {{object backing the pointer will be destroyed}} \
                                                        // cfg-warning {{temporary object does not live long enough}} \
                                                        // cfg-note {{result of call to 'borrow' aliases the storage of temporary object because parameter 's' is marked as lifetimebound}} \
                                                        // cfg-note {{destroyed here}}
  std::optional<std::string_view> o4(std::optional<std::string>(std::string("tmp"))); // expected-warning {{object backing the pointer will be destroyed}} \
                                                                                      // cfg-warning {{temporary object does not live long enough}} \
                                                                                      // cfg-note {{destroyed here}}
  std::pair<int, std::string_view> p1(1, std::string("tmp")); // expected-warning {{object backing the pointer will be destroyed}} \
                                                              // cfg-warning {{temporary object does not live long enough}} \
                                                              // cfg-note {{destroyed here}}
  std::pair<int, Handle> p2(1, borrow(std::string("tmp"))); // expected-warning {{object backing the pointer will be destroyed}} \
                                                            // cfg-warning {{temporary object does not live long enough}} \
                                                            // cfg-note {{result of call to 'borrow' aliases the storage of temporary object because parameter 's' is marked as lifetimebound}} \
                                                            // cfg-note {{destroyed here}}
  std::tuple<int, std::string_view> t1(1, std::string("tmp")); // expected-warning {{object backing the pointer will be destroyed}} \
                                                               // cfg-warning {{temporary object does not live long enough}} \
                                                               // cfg-note {{destroyed here}}
  std::tuple<int, Handle> t2(1, borrow(std::string("tmp"))); // expected-warning {{object backing the pointer will be destroyed}} \
                                                             // cfg-warning {{temporary object does not live long enough}} \
                                                             // cfg-note {{result of call to 'borrow' aliases the storage of temporary object because parameter 's' is marked as lifetimebound}} \
                                                             // cfg-note {{destroyed here}}
  std::optional<std::pair<int, std::string_view>> op(std::in_place, 1, std::string("tmp")); // expected-warning {{object backing the pointer will be destroyed}} \
                                                                                            // cfg-warning {{temporary object does not live long enough}} \
                                                                                            // cfg-note {{destroyed here}}
  use(o1, o2, o3, o4, p1, p2, t1, t2, op); // cfg-note 9 {{later used here}}
}

void local_ctors() {
  std::optional<std::string_view> o;
  std::pair<int, Handle> p;
  std::tuple<int, Handle> t;
  {
    std::string local("hi");
    o = std::optional<std::string_view>(local); // cfg-warning {{local variable 'local' does not live long enough}}
    p = std::pair<int, Handle>(1, borrow(local)); // cfg-warning {{local variable 'local' does not live long enough}} \
                                                  // cfg-note {{result of call to 'borrow' aliases the storage of local variable 'local' because parameter 's' is marked as lifetimebound}}
    t = std::tuple<int, Handle>(1, borrow(local)); // cfg-warning {{local variable 'local' does not live long enough}} \
                                                   // cfg-note {{result of call to 'borrow' aliases the storage of local variable 'local' because parameter 's' is marked as lifetimebound}}
  } // cfg-note 3 {{destroyed here}}
  use(o, p, t); // cfg-note 3 {{later used here}}
}

std::optional<std::string_view> return_local_optional() {
  std::string local;
  return std::optional<std::string_view>(local); // expected-warning {{address of stack memory associated with local variable 'local' returned}} \
                                                 // cfg-warning {{stack memory associated with local variable 'local' is returned}} \
                                                 // cfg-note {{returned here}}
}

std::pair<int, std::string_view> return_local_pair() {
  std::string local;
  return std::pair<int, std::string_view>(1, local); // expected-warning {{address of stack memory associated with local variable 'local' returned}} \
                                                     // cfg-warning {{stack memory associated with local variable 'local' is returned}} \
                                                     // cfg-note {{returned here}}
}

void nested_emplace_temp() {
  std::vector<std::pair<int, std::string_view>> vp;
  vp.emplace_back(1, std::string("tmp")); // expected-warning {{object whose reference is captured by 'vp' will be destroyed}} \
                                          // cfg-warning {{temporary object does not live long enough}} \
                                          // cfg-note {{destroyed here}}
  std::vector<std::pair<int, Handle>> vph;
  vph.emplace_back(1, borrow(std::string("tmp"))); // expected-warning {{object whose reference is captured by 'vph' will be destroyed}} \
                                                   // cfg-warning {{temporary object does not live long enough}} \
                                                   // cfg-note {{result of call to 'borrow' aliases the storage of temporary object because parameter 's' is marked as lifetimebound}} \
                                                   // cfg-note {{destroyed here}}
  std::vector<std::tuple<int, std::string_view>> vt;
  vt.emplace_back(1, std::string("tmp")); // expected-warning {{object whose reference is captured by 'vt' will be destroyed}} \
                                          // cfg-warning {{temporary object does not live long enough}} \
                                          // cfg-note {{destroyed here}}
  std::vector<std::optional<std::string_view>> vo;
  vo.emplace_back(std::string("tmp")); // expected-warning {{object whose reference is captured by 'vo' will be destroyed}} \
                                       // cfg-warning {{temporary object does not live long enough}} \
                                       // cfg-note {{destroyed here}}
  std::vector<std::pair<int, std::optional<std::string_view>>> vpo;
  vpo.emplace_back(1, std::string("tmp")); // expected-warning {{object whose reference is captured by 'vpo' will be destroyed}} \
                                           // cfg-warning {{temporary object does not live long enough}} \
                                           // cfg-note {{destroyed here}}
  std::map<int, std::pair<int, std::string_view>> mp;
  int k = 1;
  mp.try_emplace(k, 1, std::string("tmp")); // expected-warning {{object whose reference is captured by 'mp' will be destroyed}} \
                                            // cfg-warning {{temporary object does not live long enough}} \
                                            // cfg-note {{destroyed here}}
  use(vp, vph, vt, vo, vpo, mp); // cfg-note 6 {{later used here}}
}

void nested_emplace_local() {
  std::vector<std::pair<int, Handle>> vp;
  std::vector<std::tuple<int, std::string_view>> vt;
  {
    std::string local;
    vp.emplace_back(1, borrow(local)); // cfg-warning {{local variable 'local' does not live long enough}} \
                                       // cfg-note {{result of call to 'borrow' aliases the storage of local variable 'local' because parameter 's' is marked as lifetimebound}}
    vt.emplace_back(1, local); // cfg-warning {{local variable 'local' does not live long enough}}
  } // cfg-note 2 {{destroyed here}}
  use(vp, vt); // cfg-note 2 {{later used here}}
}

void safe_cases() {
  std::string_view lit = "lit";
  std::optional<std::string_view> o1(std::string_view{});
  std::optional<std::string_view> o2(std::string_view("lit"));
  std::optional<std::string_view> o3(lit);
  std::optional<Handle> o4(Handle{});
  std::optional<std::string_view> o5(std::optional<MyView>{});

  std::pair<int, std::string_view> p1(1, std::string_view("lit"));
  std::pair<int, std::string_view> p2(1, lit);
  std::pair<int, std::string_view> p3(std::pair<int, MyView>{});
  std::pair<int, std::string_view> p4(std::piecewise_construct, std::tuple<int>(1), std::tuple<std::string_view>(lit));

  std::tuple<int, std::string_view> t1(1, std::string_view("lit"));
  std::tuple<int, std::string_view> t2(1, lit);
  std::tuple<std::string_view> t3(std::tuple<MyView>{});

  // Owning stored elements copy from view arguments.
  std::optional<std::string> os(std::string_view(std::string("tmp")));
  std::pair<std::string, int> ps(std::string_view(std::string("tmp")), 1);
  std::pair<std::string, std::string_view> mixed(std::string_view(std::string("copy")), lit);
  std::tuple<std::string, int> ts(std::string_view(std::string("tmp")), 1);

  std::vector<std::pair<int, std::string>> vps;
  vps.emplace_back(1, std::string_view(std::string("tmp")));

  std::vector<std::pair<int, std::string_view>> vp;
  vp.push_back(std::pair<int, std::string_view>{});
  vp.push_back(std::pair<int, std::string_view>(1, "lit"));
  vp.emplace_back(std::pair<int, std::string_view>(1, "lit"));

  std::vector<std::optional<std::string_view>> vo;
  vo.emplace_back(std::string_view("lit"));

  use(o1, o2, o3, o4, o5, p1, p2, p3, p4, t1, t2, t3, os, ps, mixed, ts, vps, vp, vo);
}

template <typename T>
struct [[gsl::Owner]] OwnerWrapper {
  T val{};
  const T& value() const [[clang::lifetimebound]] { return val; }
  operator const T&() const [[clang::lifetimebound]] { return val; }
};

template <typename T>
struct [[gsl::Pointer]] ViewRange {
  ViewRange(const std::vector<T>&);
};

void owner_of_pointer_cases() {
  // Custom Owner<P> converting to P copies the inner pointer rather than
  // borrowing the wrapper itself.
  std::optional<std::string_view> o1 = OwnerWrapper<std::string_view>{};
  std::optional<std::string_view> o2(std::optional<OwnerWrapper<std::string_view>>{}); // expected-warning {{object backing the pointer will be destroyed}}
  std::optional<std::string_view> o3 = OwnerWrapper<std::string_view>{}.value();
  std::pair<int, std::string_view> p1(1, OwnerWrapper<std::string_view>{});
  std::pair<int, std::string_view> p2(std::pair<int, OwnerWrapper<std::string_view>>{});
  std::vector<std::string_view> v1;
  v1.emplace_back(OwnerWrapper<std::string_view>{});

  // A range view over Owner<P> borrows the container's buffer (inner P != ViewRange<P>).
  std::optional<ViewRange<std::string_view>> bad = std::vector<std::string_view>{}; // expected-warning {{object backing the pointer will be destroyed}} \
                                                                                    // cfg-warning {{temporary object does not live long enough}} \
                                                                                    // cfg-note {{destroyed here}}
  use(o1, o2, o3, p1, p2, v1, bad); // cfg-note {{later used here}}
}

std::optional<std::string_view>
return_view_param_ok(std::string_view sv [[clang::lifetimebound]]) {
  return sv;
}
} // namespace stl_wrapper_ctors
} // namespace inferred_capture_by

namespace on_constructor {
struct T {
  T(const int& t [[clang::lifetime_capture_by_this]]);
};
struct T2 {
  T2(const int& t [[clang::lifetime_capture_by(x)]], int& x);
};
struct T3 {
  T3(const T& t [[clang::lifetime_capture_by_this]]);
};

int foo(const T& t);
int bar(const T& t[[clang::lifetimebound]]);

void test() {
  auto x = foo(T(1)); // OK. no diagnosic
  T(1); // OK. no diagnostic
  T t(1); // expected-warning {{temporary whose address is used}}
  auto y = bar(T(1)); // expected-warning {{temporary whose address is used}}
  T3 t3(T(1)); // expected-warning {{temporary whose address is used}}
    
  int a;
  T2(1, a); // expected-warning {{object whose reference is captured by}}
}

// The attribute is inherited by a redeclaration, even with renamed parameters.
struct T4 {
  T4(const int& t [[clang::lifetime_capture_by_this]]);
};
T4::T4(const int& renamed) {}

void sink(const int& x [[clang::lifetime_capture_by(c)]], std::vector<const int*>& c);
void sink(const int& y, std::vector<const int*>& other);

void redeclared() {
  T4 t4(1); // expected-warning {{temporary whose address is used}} \
            // cfg-warning {{temporary object does not live long enough}} cfg-note {{destroyed here}}
  use(t4);  // cfg-note {{later used here}}
  std::vector<const int*> v;
  sink(1, v); // expected-warning {{object whose reference is captured by 'v'}} \
              // cfg-warning {{temporary object does not live long enough}} cfg-note {{destroyed here}}
  use(v);     // cfg-note {{later used here}}
}
} // namespace on_constructor

namespace GH121391 {

struct Foo {};

template <typename T>
struct Container {
  const T& tt() [[clang::lifetimebound]];
};
template<typename T>
struct StatusOr {
   T* get() [[clang::lifetimebound]];
};
StatusOr<Container<const Foo*>> getContainer();

void test() {
  std::vector<const Foo*> vv;
  vv.push_back(getContainer().get()->tt()); // OK
}

} // namespace GH121391

namespace lifetime_extended_reference {
struct X {};
void captureInt(const int &i [[clang::lifetime_capture_by(x)]], X &x);
const std::string &id(const std::string &s [[clang::lifetimebound]]);

void safe() {
  const int &r = 1;
  X x;
  captureInt(r, x);
  use(x);

  const std::string &s = std::string();
  const std::pair<std::string, int> &p = std::pair<std::string, int>();
  std::vector<std::string_view> v;
  v.emplace_back(s);
  v.push_back(s);
  v.emplace_back(id(s));
  v.emplace_back(p.first);
  use(v);
}

void scope_order() {
  std::vector<std::string_view> v;
  {
    const std::string &s = std::string(); // cfg-warning {{temporary object does not live long enough}}
    v.emplace_back(s);
  }                                       // cfg-note {{destroyed here}}
  use(v);                                 // cfg-note {{later used here}}
}

void still_dangling() {
  std::vector<std::string_view> v;
  v.emplace_back(std::pair<std::string, int>().first); // expected-warning {{object whose reference is captured by 'v' will be destroyed at the end of the full-expression}} \
                                                       // cfg-warning {{temporary object does not live long enough}} \
                                                       // cfg-note {{destroyed here}}
  use(v);                                              // cfg-note {{later used here}}

  const std::string &bad = id(std::string()); // expected-warning {{temporary bound to local reference 'bad' will be destroyed at the end of the full-expression}} \
                                              // cfg-warning {{temporary object does not live long enough}} \
                                              // cfg-note {{destroyed here}} \
                                              // cfg-note {{result of call to 'id' aliases the storage of temporary object}}
  v.emplace_back(bad);                        // cfg-note {{later used here}}
  use(v);
}
} // namespace lifetime_extended_reference
