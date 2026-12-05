// RUN: %clang_cc1 -fsyntax-only -Wlifetime-safety -Wlifetime-safety-experimental-destructor-use -Wlifetime-safety-annotation-placement -Wno-dangling -verify=expected,function %s
// RUN: %clang_cc1 -fsyntax-only -flifetime-safety-inference -fexperimental-lifetime-safety-tu-analysis -Wlifetime-safety -Wlifetime-safety-experimental-destructor-use -Wno-dangling -verify=expected,tu %s
// RUN: %clang_cc1 -fsyntax-only -Wlifetime-safety -Wlifetime-safety-experimental-destructor-use -Wno-dangling -fcxx-exceptions -verify=expected,function %s
// RUN: %clang_cc1 -fsyntax-only -fexperimental-lifetime-safety-indirect-stores -Wlifetime-safety -Wlifetime-safety-experimental-destructor-use -Wlifetime-safety-annotation-placement -Wno-dangling -verify=expected,function,indirect %s

#include "Inputs/lifetime-analysis.h"

struct View;

struct [[gsl::Owner]] MyObj {
  int id;
  MyObj();
  MyObj(int);
  MyObj(const MyObj&);
  MyObj(MyObj&&);
  MyObj& operator=(MyObj&&);
  ~MyObj() {}  // Non-trivial destructor
  MyObj operator+(MyObj);
  
  View getView() const [[clang::lifetimebound]];
  const int* getData() const [[clang::lifetimebound]];
};

struct [[gsl::Owner]] MyTrivialObj {
  int id;
};

struct [[gsl::Pointer()]] View {
  View(const MyObj&); // Borrows from MyObj
  View(const MyTrivialObj &); // Borrows from MyTrivialObj
  View();
  void use() const;

  const MyObj* data() const;
  const MyObj& operator*() const;
  const MyObj* operator->() const;
};

class TriviallyDestructedClass {
  View a, b;
};

MyObj non_trivially_destructed_temporary();
MyTrivialObj trivially_destructed_temporary();
View construct_view(const MyObj &obj [[clang::lifetimebound]]) {
  return View(obj);
}

//===----------------------------------------------------------------------===//
// Basic Use-After-Free
//===----------------------------------------------------------------------===//

void simple_case() {
  MyObj* p;
  {
    MyObj s;
    p = &s;     // expected-warning {{local variable 's' does not live long enough}}
  }             // expected-note {{local variable 's' is destroyed here}}
  use(*p);      // expected-note {{later used here}}
}

void simple_case_gsl() {
  View v;
  {
    MyObj s;
    v = s;      // expected-warning {{local variable 's' does not live long enough}}
  }             // expected-note {{local variable 's' is destroyed here}}
  v.use();      // expected-note {{later used here}}
}

void explicit_operator_assign_call() {
  View v;
  {
    MyObj s;
    v.operator=(s); // expected-warning {{local variable 's' does not live long enough}}
  }                 // expected-note {{local variable 's' is destroyed here}}
  v.use();          // expected-note {{later used here}}
}

void explicit_operator_assign_call_string_view() {
  std::string_view v;
  {
    std::string s;
    v.operator=(s); // expected-warning {{local variable 's' does not live long enough}}
  }                 // expected-note {{local variable 's' is destroyed here}}
  (void)v.size();   // expected-note {{later used here}}
}

void explicit_operator_assign_call_kills_old_loan() {
  MyObj outer;
  View v;
  {
    MyObj s;
    v = s;
  }
  v.operator=(outer);
  v.use(); // no-warning
}

View explicit_operator_assign_call_result_returned() {
  MyObj s;
  View v;
  return v.operator=(s); // expected-warning {{stack memory associated with local variable 's' is returned}} \
                         // expected-note {{result of call to 'operator=' aliases the storage of local variable 's'}} \
                         // expected-note {{returned here}}
}

void explicit_operator_assign_call_through_arrow() {
  View v;
  View *pv = &v;
  {
    MyObj s;
    // FIXME: Model the store through the pointer.
    pv->operator=(s);
  }
  pv->use();
}

void no_use_no_error() {
  MyObj* p;
  {
    MyObj s;
    p = &s;
  }
  // 'p' is dangling here, but since it is never used, no warning is issued.
}

void no_use_no_error_gsl() {
  View v;
  {
    MyObj s;
    v = s;
  }
  // 'v' is dangling here, but since it is never used, no warning is issued.
}

void pointer_chain() {
  MyObj* p;
  MyObj* q;
  {
    MyObj s;
    p = &s;     // expected-warning {{does not live long enough}}
    q = p;      // expected-note {{local variable 'p' aliases the storage of local variable 's'}}
  }             // expected-note {{local variable 's' is destroyed here}}
  use(*q);      // expected-note {{later used here}}
}

void propagation_gsl() {
  View v1, v2;
  {
    MyObj s;
    v1 = s;     // expected-warning {{local variable 's' does not live long enough}}
    v2 = v1;    // expected-note {{local variable 'v1' aliases the storage of local variable 's'}}
  }             // expected-note {{local variable 's' is destroyed here}}
  v2.use();     // expected-note {{later used here}}
}

void assign_to_temporary_copy_of_dangling_view() {
  View v;
  {
    MyObj s;
    v = s;
  }
  // Writes to the temporary's storage, not to 's'.
  View{v} = View();
}

void multiple_uses_one_warning() {
  MyObj* p;
  {
    MyObj s;
    p = &s;     // expected-warning {{does not live long enough}}
  }             // expected-note {{local variable 's' is destroyed here}}
  use(*p);      // expected-note {{later used here}}
  // No second warning for the same loan.
  p->id = 1;
  MyObj* q = p;
  use(*q);
}

void multiple_pointers() {
  MyObj *p, *q, *r;
  {
    MyObj s;
    p = &s;     // expected-warning {{does not live long enough}}
    q = &s;     // expected-warning {{does not live long enough}}
    r = &s;     // expected-warning {{does not live long enough}}
  }             // expected-note 3 {{local variable 's' is destroyed here}}
  use(*p);      // expected-note {{later used here}}
  use(*q);      // expected-note {{later used here}}
  use(*r);      // expected-note {{later used here}}
}

void multiple_pointers_chained() {
  MyObj *p;
  {
    MyObj s;
    MyObj* obj1, *obj2;
    p = obj1 = obj2 = &s; // expected-warning {{does not live long enough}}
  }                       // expected-note {{local variable 's' is destroyed here}}
  use(*p);                // expected-note {{later used here}}
}

void multiple_pointers_chained_safe() {
  MyObj *p;
  MyObj s;
  {
    MyObj* obj1, *obj2;
    p = obj1 = obj2 = &s;
  }
  use(*p);
}

void single_pointer_multiple_loans(bool cond) {
  MyObj *p;
  if (cond){
    MyObj s;
    p = &s;     // expected-warning {{does not live long enough}}
  }             // expected-note {{local variable 's' is destroyed here}}
  else {
    MyObj t;
    p = &t;     // expected-warning {{does not live long enough}}
  }             // expected-note {{local variable 't' is destroyed here}}
  use(*p);      // expected-note 2  {{later used here}}
}

void single_pointer_multiple_loans_gsl(bool cond) {
  View v;
  if (cond){
    MyObj s;
    v = s;      // expected-warning {{local variable 's' does not live long enough}}
  }             // expected-note {{local variable 's' is destroyed here}}
  else {
    MyObj t;
    v = t;      // expected-warning {{local variable 't' does not live long enough}}
  }             // expected-note {{local variable 't' is destroyed here}}
  v.use();      // expected-note 2 {{later used here}}
}

void if_branch(bool cond) {
  MyObj safe;
  MyObj* p = &safe;
  if (cond) {
    MyObj temp;
    p = &temp;  // expected-warning {{local variable 'temp' does not live long enough}}
  }             // expected-note {{local variable 'temp' is destroyed here}}
  use(*p);      // expected-note {{later used here}}
}

void if_branch_potential(bool cond) {
  MyObj safe;
  MyObj* p = &safe;
  if (cond) {
    MyObj temp;
    p = &temp;  // expected-warning {{local variable 'temp' does not live long enough}}
  }             // expected-note {{local variable 'temp' is destroyed here}}
  if (!cond)
    use(*p);    // expected-note {{later used here}}
  else
    p = &safe;
}

void if_branch_gsl(bool cond) {
  MyObj safe;
  View v = safe;
  if (cond) {
    MyObj temp;
    v = temp;   // expected-warning {{local variable 'temp' does not live long enough}}
  }             // expected-note {{local variable 'temp' is destroyed here}}
  v.use();      // expected-note {{later used here}}
}

void potential_together(bool cond) {
  MyObj safe;
  MyObj* p_maybe = &safe;
  MyObj* p_definite = nullptr;

  {
    MyObj s;
    if (cond)
      p_definite = &s;  // expected-warning {{does not live long enough}}
    if (cond)
      p_maybe = &s;     // expected-warning {{does not live long enough}}         
  }                     // expected-note 2 {{local variable 's' is destroyed here}}
  use(*p_definite);     // expected-note {{later used here}}
  if (!cond)
    use(*p_maybe);      // expected-note {{later used here}}
}

void overrides_potential(bool cond) {
  MyObj safe;
  MyObj* p;
  MyObj* q;
  {
    MyObj s;
    q = &s;       // expected-warning {{does not live long enough}}
    p = q;        // expected-note {{local variable 'q' aliases the storage of local variable 's'}}
  }               // expected-note {{local variable 's' is destroyed here}}

  if (cond) {
    // 'q' is conditionally "rescued". 'p' is not.
    q = &safe;
  }

  // The use of 'p' dominates expiry of 's' error because it was never rescued.
  use(*q);
  use(*p);        // expected-note {{later used here}}
  use(*q);
}

void due_to_conditional_killing(bool cond) {
  MyObj safe;
  MyObj* q;
  {
    MyObj s;
    q = &s;       // expected-warning {{does not live long enough}}
  }               // expected-note {{local variable 's' is destroyed here}}
  if (cond) {
    // 'q' is conditionally "rescued". 'p' is not.
    q = &safe;
  }
  use(*q);        // expected-note {{later used here}}
}

void for_loop_use_after_loop_body(MyObj safe) {
  MyObj* p = &safe;
  for (int i = 0; i < 1; ++i) {
    MyObj s;
    p = &s;     // expected-warning {{does not live long enough}}
  }             // expected-note {{local variable 's' is destroyed here}}
  use(*p);      // expected-note {{later used here}}
}

void safe_for_loop_gsl() {
  MyObj safe;
  View v = safe;
  for (int i = 0; i < 1; ++i) {
    MyObj s;
    v = s;
    v.use();
  }
}

void for_loop_gsl() {
  MyObj safe;
  View v = safe;
  for (int i = 0; i < 1; ++i) {
    MyObj s;
    v = s;      // expected-warning {{local variable 's' does not live long enough}}
  }             // expected-note {{local variable 's' is destroyed here}}
  v.use();      // expected-note {{later used here}}
}

void for_loop_use_before_loop_body(MyObj safe) {
  MyObj* p = &safe;
  // Prefer the earlier use for diagnsotics.
  for (int i = 0; i < 1; ++i) {
    use(*p);    // expected-note {{later used here}}
    MyObj s;
    p = &s;     // expected-warning {{does not live long enough}}
  }             // expected-note {{local variable 's' is destroyed here}}
  use(*p);
}

void loop_with_break(bool cond) {
  MyObj safe;
  MyObj* p = &safe;
  for (int i = 0; i < 10; ++i) {
    if (cond) {
      MyObj temp;
      p = &temp; // expected-warning {{does not live long enough}}
      break;     // expected-note {{local variable 'temp' is destroyed here}}
    }           
  } 
  use(*p);      // expected-note {{later used here}}
}

void loop_with_break_gsl(bool cond) {
  MyObj safe;
  View v = safe;
  for (int i = 0; i < 10; ++i) {
    if (cond) {
      MyObj temp;
      v = temp;   // expected-warning {{local variable 'temp' does not live long enough}}
      break;      // expected-note {{local variable 'temp' is destroyed here}}
    }
  }
  v.use();      // expected-note {{later used here}}
}

void infinite_for_loop() {
  MyObj safe;
  MyObj* p = &safe;
  {
    MyObj s;
    p = &s;     // expected-warning {{local variable 's' does not live long enough}}
  }             // expected-note {{local variable 's' is destroyed here}}
  for (;;)
    use(*p);    // expected-note {{later used here}}
}

// GH222273
void infinite_while_loop(bool cond) {
  while (true) {
    MyObj* p;
    if (cond) {
      MyObj s;
      p = &s;   // expected-warning {{local variable 's' does not live long enough}}
    }           // expected-note {{local variable 's' is destroyed here}}
    use(*p);    // expected-note {{later used here}}
  }
}

void infinite_goto_loop() {
  View v;
  {
    MyObj s;
    v = s;      // expected-warning {{local variable 's' does not live long enough}}
  }             // expected-note {{local variable 's' is destroyed here}}
again:
  v.use();      // expected-note {{later used here}}
  goto again;
}

void infinite_loop_on_one_branch(bool cond) {
  MyObj safe;
  MyObj* p = &safe;
  {
    MyObj s;
    p = &s;     // expected-warning {{local variable 's' does not live long enough}}
  }             // expected-note {{local variable 's' is destroyed here}}
  if (cond)
    for (;;)
      use(*p);  // expected-note {{later used here}}
}

void infinite_loops_on_both_branches(bool cond) {
  MyObj safe;
  MyObj* p = &safe;
  MyObj* q = &safe;
  {
    MyObj s, t;
    p = &s;     // expected-warning {{local variable 's' does not live long enough}}
    q = &t;     // expected-warning {{local variable 't' does not live long enough}}
  }             // expected-note {{local variable 's' is destroyed here}} \
                // expected-note {{local variable 't' is destroyed here}}
  if (cond) {
    for (;;)
      use(*p);  // expected-note {{later used here}}
  } else {
    for (;;)
      use(*q);  // expected-note {{later used here}}
  }
}

void safe_infinite_loop() {
  MyObj safe;
  MyObj* p = &safe;
  for (;;)
    use(*p);
}

void multiple_expiry_of_same_loan(bool cond) {
  // Choose the last expiry location for the loan (e.g., through scope-ends and break statements).
  MyObj safe;
  MyObj* p = &safe;
  for (int i = 0; i < 10; ++i) {
    MyObj unsafe;
    if (cond) {
      p = &unsafe; // expected-warning {{does not live long enough}}
      break;       // expected-note {{local variable 'unsafe' is destroyed here}}
    }
  }
  use(*p);        // expected-note {{later used here}}

  p = &safe;
  for (int i = 0; i < 10; ++i) {
    MyObj unsafe;
    if (cond) {
      p = &unsafe;    // expected-warning {{does not live long enough}}
      if (cond)
        break;        // expected-note {{local variable 'unsafe' is destroyed here}}
    }
  }
  use(*p);            // expected-note {{later used here}}

  p = &safe;
  for (int i = 0; i < 10; ++i) {
    if (cond) {
      MyObj unsafe2;
      p = &unsafe2;   // expected-warning {{does not live long enough}}
      break;          // expected-note {{local variable 'unsafe2' is destroyed here}}
    }
  }
  use(*p);            // expected-note {{later used here}}

  p = &safe;
  for (int i = 0; i < 10; ++i) {
    MyObj unsafe;
    if (cond)
      p = &unsafe;    // expected-warning {{does not live long enough}}
    if (cond)
      break;          // expected-note {{local variable 'unsafe' is destroyed here}}
  }
  use(*p);            // expected-note {{later used here}}
}

void switch_potential(int mode) {
  MyObj safe;
  MyObj* p = &safe;
  switch (mode) {
  case 1: {
    MyObj temp;
    p = &temp;  // expected-warning {{local variable 'temp' does not live long enough}}
    break;      // expected-note {{local variable 'temp' is destroyed here}}
  }
  case 2: {
    p = &safe;  // This path is okay.
    break;
  }
  }
  if (mode == 2)
    use(*p);      // expected-note {{later used here}}
}

void switch_uaf(int mode) {
  MyObj safe;
  MyObj* p = &safe;
  // A use domintates all the loan expires --> all definite error.
  switch (mode) {
  case 1: {
    MyObj temp1;
    p = &temp1; // expected-warning {{does not live long enough}}
    break;      // expected-note {{local variable 'temp1' is destroyed here}}
  }
  case 2: {
    MyObj temp2;
    p = &temp2; // expected-warning {{does not live long enough}}
    break;      // expected-note {{local variable 'temp2' is destroyed here}}
  }
  default: {
    MyObj temp2;
    p = &temp2; // expected-warning {{does not live long enough}}
    break;      // expected-note {{local variable 'temp2' is destroyed here}}
  }
  }
  use(*p);      // expected-note 3 {{later used here}}
}

void switch_gsl(int mode) {
  View v;
  switch (mode) {
  case 1: {
    MyObj temp1;
    v = temp1;  // expected-warning {{local variable 'temp1' does not live long enough}}
    break;      // expected-note {{local variable 'temp1' is destroyed here}}
  }
  case 2: {
    MyObj temp2;
    v = temp2;  // expected-warning {{local variable 'temp2' does not live long enough}}
    break;      // expected-note {{local variable 'temp2' is destroyed here}}
  }
  default: {
    MyObj temp3;
    v = temp3;  // expected-warning {{local variable 'temp3' does not live long enough}}
    break;      // expected-note {{local variable 'temp3' is destroyed here}}
  }
  }
  v.use();      // expected-note 3 {{later used here}}
}

void loan_from_previous_iteration(MyObj safe, bool condition) {
  MyObj* p = &safe;
  MyObj* q = &safe;

  while (condition) {
    MyObj x;
    p = &x;     // expected-warning {{does not live long enough}}

    if (condition)
      q = p;    // expected-note {{local variable 'p' aliases the storage of local variable 'x'}}
    use(*p);
    use(*q);    // expected-note {{later used here}}
  }             // expected-note {{local variable 'x' is destroyed here}}
}

void trivial_int_uaf() {
  int * a;
  {
      int b = 1;
      a = &b;  // expected-warning {{local variable 'b' does not live long enough}}
  }            // expected-note {{local variable 'b' is destroyed here}}
  use(*a);     // expected-note {{later used here}}
}

void trivial_class_uaf() {
  TriviallyDestructedClass* ptr;
  {
      TriviallyDestructedClass s;
      ptr = &s; // expected-warning {{local variable 's' does not live long enough}}
  }             // expected-note {{local variable 's' is destroyed here}}
  use(ptr);     // expected-note {{later used here}}
}

void small_scope_reference_var_no_error() {
  MyObj safe;
  View view;
  {
    const MyObj& ref = safe;
    view = ref;
  }
  view.use();
}

//===----------------------------------------------------------------------===//
// Basic Use-After-Return (Return-Stack-Address)
//===----------------------------------------------------------------------===//

MyObj* simple_return_stack_address() {
  MyObj s;      
  MyObj* p = &s; // expected-warning {{stack memory associated with local variable 's' is returned}}
  return p;      // expected-note {{returned here}}
}

MyObj* direct_return() {
  MyObj s;      
  return &s;     // expected-warning {{stack memory associated with local variable 's' is returned}}
                 // expected-note@-1 {{returned here}}
}

const MyObj& return_reference_to_param_no_error(const MyObj& in) {
  return in;
}

const MyObj& return_reference_to_param_via_ref_no_error(const MyObj& in) {
  const MyObj& ref = in;
  return ref;
}

const MyObj* getPointer();
const MyObj& return_reference_to_param_via_pointer_no_error() {
  const MyObj& ref = *getPointer();
  return ref;
}

const MyObj* conditional_assign_unconditional_return(const MyObj& safe, bool c) {
  MyObj s; 
  const MyObj* p = &safe;
  if (c) {
    p = &s;       // expected-warning {{stack memory associated with local variable 's' is returned}}
  }     
  return p;      // expected-note {{returned here}}
}

View conditional_assign_both_branches(const MyObj& safe, bool c) {
  MyObj s;
  View p;
  if (c) {
    p = s;      // expected-warning {{stack memory associated with local variable 's' is returned}}
  } 
  else {
    p = safe;
  }
  return p;     // expected-note {{returned here}}

}

View reassign_safe_to_local(const MyObj& safe) {
  MyObj local;
  View p = safe;
  p = local;    // expected-warning {{stack memory associated with local variable 'local' is returned}}
  return p;     // expected-note {{returned here}}
}

View pointer_chain_to_local() {
  MyObj local;
  View p1 = local;     // expected-warning {{stack memory associated with local variable 'local' is returned}}
  View p2 = p1; // expected-note {{local variable 'p1' aliases the storage of local variable 'local'}}
  return p2;          // expected-note {{returned here}}
}

View multiple_assign_multiple_return(const MyObj& safe, bool c1, bool c2) {
  MyObj local1;
  MyObj local2;
  View p;
  if (c1) {
    p = local1;       // expected-warning {{stack memory associated with local variable 'local1' is returned}}
    return p;         // expected-note {{returned here}}
  }
  else if (c2) {
    p = local2;       // expected-warning {{stack memory associated with local variable 'local2' is returned}}
    return p;         // expected-note {{returned here}}
  }
  p = safe;
  return p;
}

View multiple_assign_single_return(const MyObj& safe, bool c1, bool c2) {
  MyObj local1;
  MyObj local2;
  View p;
  if (c1) {
    p = local1;      // expected-warning {{stack memory associated with local variable 'local1' is returned}}
  }
  else if (c2) {
    p = local2;      // expected-warning {{stack memory associated with local variable 'local2' is returned}}
  }
  else {
    p = safe;
  }
  return p;         // expected-note 2 {{returned here}}
}

View direct_return_of_local() {
  MyObj stack;      
  return stack;     // expected-warning {{stack memory associated with local variable 'stack' is returned}}
                    // expected-note@-1 {{returned here}}
}

MyObj& reference_return_of_local() {
  MyObj stack;      
  return stack;     // expected-warning {{stack memory associated with local variable 'stack' is returned}}
                    // expected-note@-1 {{returned here}}
}

int* trivial_int_uar() {
  int *a;
  int b = 1;
  a = &b;          // expected-warning {{stack memory associated with local variable 'b' is returned}}
  return a;        // expected-note {{returned here}}
}

TriviallyDestructedClass* trivial_class_uar () {
  TriviallyDestructedClass *ptr;
  TriviallyDestructedClass s;
  ptr = &s;       // expected-warning {{stack memory associated with local variable 's' is returned}}
  return ptr;     // expected-note {{returned here}}
}

const int& return_parameter(int a) { 
  return a; // expected-warning {{stack memory associated with parameter 'a' is returned}}
            // expected-note@-1 {{returned here}}
}

int* return_pointer_to_parameter(int a) {
    return &a;  // expected-warning {{stack memory associated with parameter 'a' is returned}}
                // expected-note@-1 {{returned here}}
}

const int& return_reference_to_parameter(int a) {
    const int &b = a;   // expected-warning {{stack memory associated with parameter 'a' is returned}}
    return b;           // expected-note {{returned here}}
}
int return_reference_to_parameter_no_error(int a) {
    const int &b = a;
    return b;
}

MyObj*& return_ref_to_local_ptr_pointing_to_local() {
  MyObj local;
  MyObj* p = &local; // expected-warning {{stack memory associated with local variable 'local' is returned}}
  return p;          // expected-note {{returned here}} \
                     // expected-warning {{stack memory associated with local variable 'p' is returned}} \
                     // expected-note {{returned here}}
}

const int& reference_via_conditional(int a, int b, bool cond) {
    const int &c = (cond ? ((a)) : (b));  // expected-warning {{stack memory associated with parameter 'b' is returned}} expected-warning {{stack memory associated with parameter 'a' is returned}}
    return c;                             // expected-note 2 {{returned here}}
}
const int* return_pointer_to_parameter_via_reference(int a, int b, bool cond) {
    const int &c = cond ? a : b;  // expected-warning {{stack memory associated with parameter 'b' is returned}} expected-warning {{stack memory associated with parameter 'a' is returned}}
    const int* d = &c;
    return d;                     // expected-note 2 {{returned here}}
}

const int& return_pointer_to_parameter_via_reference_1(int a) {
    const int* d = &a; // expected-warning {{stack memory associated with parameter 'a' is returned}}
    return *d;         // expected-note {{returned here}}
}

const int& get_ref_to_local() {
    int a = 42;
    return a;         // expected-warning {{stack memory associated with local variable 'a' is returned}}
                      // expected-note@-1 {{returned here}}
}

void test_view_pointer() {
  View* vp;
  {
    View v;
    vp = &v;     // expected-warning {{local variable 'v' does not live long enough}}
  }              // expected-note {{local variable 'v' is destroyed here}}
  vp->use();     // expected-note {{later used here}}
}

void test_view_double_pointer() {
  View** vpp;
  {
    View* vp = nullptr;
    vpp = &vp;   // expected-warning {{local variable 'vp' does not live long enough}}
  }              // expected-note {{local variable 'vp' is destroyed here}}
  (**vpp).use(); // expected-note {{later used here}}
}

struct PtrHolder {
  int* ptr;
  int* const& getRef() const [[clang::lifetimebound]] { return ptr; }
};

int* const& test_ref_to_ptr() {
  PtrHolder a;
  int *const &ref = a.getRef();  // expected-warning {{stack memory associated with local variable 'a' is returned}} \
                                 // expected-note {{result of call to 'getRef' aliases the storage of local variable 'a' because the implicit object parameter is marked as lifetimebound}}
  return ref;  // expected-note {{returned here}}
}
int* const test_ref_to_ptr_no_error() {
  PtrHolder a;
  int *const &ref = a.getRef();
  return ref;
}

int** return_inner_ptr_addr(int*** ppp [[clang::lifetimebound]]);
void test_lifetimebound_multi_level() {
  int** result;
  {
    int* p = nullptr;
    int** pp = &p;  
    int*** ppp = &pp; // expected-warning {{local variable 'pp' does not live long enough}}
    result = return_inner_ptr_addr(ppp); // expected-note {{local variable 'ppp' aliases the storage of local variable 'pp'}} \
                                         // expected-note {{result of call to 'return_inner_ptr_addr' aliases the storage of local variable 'pp' because parameter 'ppp' is marked as lifetimebound}}
  }                   // expected-note {{local variable 'pp' is destroyed here}}
  use(**result);      // expected-note {{used here}}
}

// FIXME: With -fexperimental-lifetime-safety-indirect-stores, the store through
// `*pp` reaches `p`, but not the copy of `p`'s value that `pp` holds, which is
// what `**pp` reads.
void test_assign_through_double_ptr() {
  int a = 1, b = 2;
  int* p = &a;
  int** pp = &p;
  {
    int c = 3;
    *pp = &c;
  }
  use(**pp);
}

void test_assign_through_double_ptr_use_target() {
  int a = 1;
  int* p = &a;
  int** pp = &p;
  {
    int c = 3;
    *pp = &c;   // indirect-warning {{local variable 'c' does not live long enough}}
  }             // indirect-note {{local variable 'c' is destroyed here}}
  use(*p);      // indirect-note {{later used here}}
}

void test_assign_through_conditional_double_ptr(bool cond) {
  int a = 1, b = 2;
  int* p = &a;
  int* q = &b;
  int** pp = &p;
  int** qq = &q;
  {
    int c = 3;
    *(cond ? pp : qq) = &c; // indirect-warning {{local variable 'c' does not live long enough}}
  }                         // indirect-note {{local variable 'c' is destroyed here}}
  use(*q);                  // indirect-note {{later used here}}
}

void test_assign_to_conditional_lvalue(bool cond) {
  int a = 1, b = 2;
  int* p = &a;
  int* q = &b;
  {
    int c = 3;
    (cond ? p : q) = &c; // indirect-warning {{local variable 'c' does not live long enough}}
  }                      // indirect-note {{local variable 'c' is destroyed here}}
  use(*p);               // indirect-note {{later used here}}
}

void test_assign_to_binary_conditional_lvalue() {
  int a = 1, b = 2;
  int* p = &a;
  int* q = &b;
  {
    int c = 3;
    (p ?: q) = &c; // indirect-warning {{local variable 'c' does not live long enough}}
  }                // indirect-note {{local variable 'c' is destroyed here}}
  use(*p);         // indirect-note {{later used here}}
}

void test_assign_to_comma_lvalue(bool cond) {
  int a = 1;
  int* p = &a;
  {
    int c = 3;
    ((void)cond, p) = &c; // indirect-warning {{local variable 'c' does not live long enough}}
  }                       // indirect-note {{local variable 'c' is destroyed here}}
  use(*p);                // indirect-note {{later used here}}
}

void test_assign_through_ptr_after_expiry() {
  int a = 1;
  int* p = &a;
  int** pp = &p;
  int* tmp;
  {
    int c = 3;
    tmp = &c;   // indirect-warning {{local variable 'c' does not live long enough}}
  }             // indirect-note {{local variable 'c' is destroyed here}}
  *pp = tmp;    // indirect-note {{local variable 'tmp' aliases the storage of local variable 'c'}}
  use(*p);      // indirect-note {{later used here}}
}

void test_assign_through_ptr_result() {
  int a = 1;
  int* p = &a;
  int* r;
  int** pp = &p;
  {
    int c = 3;
    r = (*pp = &c); // indirect-warning {{local variable 'c' does not live long enough}}
  }                 // indirect-note {{local variable 'c' is destroyed here}}
  use(*r);          // indirect-note {{later used here}}
}

void test_assign_through_ptr_in_other_block(bool cond) {
  int a = 1;
  int* p;
  int** pp;
  while (cond) {
    pp = &p;
    use(*p);    // indirect-note {{later used here}}
    p = &a;
    if (cond) {
      int c = 3;
      *pp = &c; // indirect-warning {{local variable 'c' does not live long enough}}
    }           // indirect-note {{local variable 'c' is destroyed here}}
  }
}

// FIXME: The second store surely overwrites `p`, so `c` should not remain.
void test_assign_through_ptr_overwritten() {
  int a = 1;
  int* p = &a;
  int** pp = &p;
  {
    int c = 3;
    *pp = &c;   // indirect-warning {{local variable 'c' does not live long enough}}
    *pp = &a;
  }             // indirect-note {{local variable 'c' is destroyed here}}
  use(*p);      // indirect-note {{later used here}}
}

int** unknown_slot();

// The store must not hide the warning, as it may write the storage
// `unknown_slot()` returns instead of `p`. Guards a future strong update.
void test_assign_through_maybe_untracked_ptr(bool cond) {
  int a = 1;
  int* p;
  {
    int c = 3;
    p = &c;     // expected-warning {{local variable 'c' does not live long enough}}
  }             // expected-note {{local variable 'c' is destroyed here}}
  int** pp = cond ? &p : unknown_slot();
  *pp = &a;
  use(*p);      // expected-note {{later used here}}
}

void test_assign_through_maybe_param_ptr(bool cond, int** out) {
  int a = 1;
  int* p;
  {
    int c = 3;
    p = &c;               // expected-warning {{local variable 'c' does not live long enough}}
  }                       // expected-note {{local variable 'c' is destroyed here}}
  *(cond ? &p : out) = &a;
  use(*p);                // expected-note {{later used here}}
}

// `q` is only set by a store, and `p` only by a store through `q`.
void test_assign_through_stored_ptr(int n) {
  int* p;
  int** q;
  int*** r = &q;
  while (n--) {
    use(*p);    // indirect-note {{later used here}}
    *r = &p;
    if (n) {
      int c = 3;
      *q = &c;  // indirect-warning {{local variable 'c' does not live long enough}}
    }           // indirect-note {{local variable 'c' is destroyed here}}
  }
}

struct [[gsl::Pointer(MyObj)]] ByValueAssignView {
  ByValueAssignView();
  ByValueAssignView(const MyObj &o [[clang::lifetimebound]]);
  ByValueAssignView operator=(ByValueAssignView);
};

// The by-value result of the store holds the stored value.
ByValueAssignView test_assign_through_ptr_by_value_result() {
  ByValueAssignView v;
  ByValueAssignView *pv = &v;
  MyObj local;
  return (*pv = local); // indirect-warning {{stack memory associated with local variable 'local' is returned}} \
                        // indirect-note {{returned here}}
}

struct [[gsl::Pointer(MyObj)]] PtrMemberView {
  PtrMemberView(const MyObj &);
  int *p;
  void use() const;
};

// `&v.p` holds a loan of all of `v`, but the store only writes its member.
void test_assign_through_ptr_to_member() {
  MyObj obj;
  PtrMemberView v(obj);
  int **pp = &v.p;
  {
    int c = 3;
    *pp = &c;
  }
  v.use();
}

void test_assign_view_through_ptr() {
  std::string_view v;
  std::string_view *pv = &v;
  {
    std::string s = "a";
    *pv = s;    // indirect-warning {{local variable 's' does not live long enough}}
  }             // indirect-note {{local variable 's' is destroyed here}}
  (void)v.data(); // indirect-note {{later used here}}
}

void test_assign_view_through_ptr_arrow() {
  std::string_view v;
  std::string_view *pv = &v;
  {
    std::string s = "a";
    pv->operator=(s); // indirect-warning {{local variable 's' does not live long enough}}
  }                   // indirect-note {{local variable 's' is destroyed here}}
  (void)v.data();     // indirect-note {{later used here}}
}

void test_assign_through_triple_ptr() {
  int a = 1;
  int* p = &a;
  int** pp = &p;
  int*** ppp = &pp;
  {
    int c = 3;
    **ppp = &c; // indirect-warning {{local variable 'c' does not live long enough}}
  }             // indirect-note {{local variable 'c' is destroyed here}}
  use(*p);      // indirect-note {{later used here}}
}

void set_view(std::string_view *res,
              const std::string &s [[clang::lifetime_capture_by(res)]]);

void test_capture_into_view_through_ptr() {
  std::string_view v;
  {
    std::string s = "a";
    set_view(&v, s); // indirect-warning {{local variable 's' does not live long enough}}
  }                  // indirect-note {{local variable 's' is destroyed here}}
  (void)v.data();    // indirect-note {{later used here}}
}

void set_ptr(int ***res, int **in [[clang::lifetime_capture_by(res)]]);

// The capture stores every level of the captured value.
void test_capture_double_ptr_through_ptr() {
  int **pp = nullptr;
  int *p = nullptr;
  {
    int c = 3;
    p = &c;          // indirect-warning {{local variable 'c' does not live long enough}}
    set_ptr(&pp, &p);
  }                  // indirect-note {{local variable 'c' is destroyed here}}
  use(**pp);         // indirect-note {{later used here}}
}

int** test_ternary_double_ptr(bool cond) {
  int a = 1, b = 2;
  int* pa = &a;  // expected-warning {{stack memory associated with local variable 'a' is returned}}
  int* pb = &b;  // expected-warning {{stack memory associated with local variable 'b' is returned}}
  int** result = cond ? &pa : &pb;  // expected-warning {{stack memory associated with local variable 'pb' is returned}} expected-warning {{stack memory associated with local variable 'pa' is returned}}
  return result; // expected-note 4 {{returned here}}
}
//===----------------------------------------------------------------------===//
// Use-After-Scope & Use-After-Return (Return-Stack-Address) Combined
// These are cases where the diagnostic kind is determined by location
//===----------------------------------------------------------------------===//

// Returning the dangling pointer is not a use of it, so this is reported as a
// return of stack memory rather than a use-after-scope.
MyObj* uaf_before_uar() {
  MyObj* p;
  {
    MyObj local_obj; 
    p = &local_obj;  // expected-warning {{stack memory associated with local variable 'local_obj' is returned}}
  }
  return p;          // expected-note {{returned here}}
}

View uar_before_uaf(const MyObj& safe, bool c) {
  View p;
  {
    MyObj local_obj; 
    p = local_obj;  // expected-warning {{stack memory associated with local variable 'local_obj' is returned}}
    if (c) {
      return p;     // expected-note {{returned here}}
    }
  }
  p.use();
  p = safe;
  return p;
}

//===----------------------------------------------------------------------===//
// No-Error Cases
//===----------------------------------------------------------------------===//
void no_error_if_dangle_then_rescue() {
  MyObj safe;
  MyObj* p;
  {
    MyObj temp;
    p = &temp;  // p is temporarily dangling.
  }
  p = &safe;    // p is "rescued" before use.
  use(*p);      // This is safe.
}

void no_error_if_dangle_then_rescue_gsl() {
  MyObj safe;
  View v;
  {
    MyObj temp;
    v = temp;  // 'v' is temporarily dangling.
  }
  v = safe;    // 'v' is "rescued" before use by reassigning to a valid object.
  v.use();     // This is safe.
}

void no_error_if_dangle_then_rescue_via_ref() {
  MyObj safe;
  MyObj* p;
  MyObj*& ref = p;
  {
    MyObj temp;
    ref = &temp;  // p temporarily points to temp via ref.
  }
  ref = &safe;    // p is "rescued" via ref before use.
  use(*ref);      // This is safe.
}

void no_error_loan_from_current_iteration(bool cond) {
  // See https://github.com/llvm/llvm-project/issues/156959.
  MyObj b;
  while (cond) {
    MyObj a;
    View p = b;
    if (cond) {
      p = a;
    }
    use(p);
  }
}

View safe_return(const MyObj& safe) {
  MyObj local;
  View p = local;
  p = safe;     // p has been reassigned
  return p;     // This is safe
}

//===----------------------------------------------------------------------===//
// Lifetimebound Attribute Tests
//===----------------------------------------------------------------------===//

View Identity(View v [[clang::lifetimebound]]);
View Unnamed(View __attribute__((lifetimebound)));
const MyObj& IdentityRef(const MyObj& obj [[clang::lifetimebound]]);
MyObj* Identity(MyObj* v [[clang::lifetimebound]]);
View Choose(bool cond, View a [[clang::lifetimebound]], View b [[clang::lifetimebound]]);
MyObj* GetPointer(const MyObj& obj [[clang::lifetimebound]]);

void lifetimebound_simple_function() {
  View v;
  {
    MyObj obj;
    v = Identity(obj); // expected-warning {{local variable 'obj' does not live long enough}} \
                       // expected-note {{result of call to 'Identity' aliases the storage of local variable 'obj' because parameter 'v' is marked as lifetimebound}}
  }                    // expected-note {{local variable 'obj' is destroyed here}}
  v.use();             // expected-note {{later used here}}
}

void lifetimebound_unnamed_param() {
  View v;
  {
    MyObj obj;
    v = Unnamed(obj); // expected-warning {{local variable 'obj' does not live long enough}} \
                      // expected-note {{result of call to 'Unnamed' aliases the storage of local variable 'obj' because parameter '<unnamed>' is marked as lifetimebound}}
  }                   // expected-note {{local variable 'obj' is destroyed here}}
  v.use();            // expected-note {{later used here}}
}

void lifetimebound_multiple_args_definite() {
  View v;
  {
    MyObj obj1, obj2;
    v = Choose(true,  // expected-note {{result of call to 'Choose' aliases the storage of local variable 'obj1' because parameter 'a' is marked as lifetimebound}} \
                      // expected-note {{result of call to 'Choose' aliases the storage of local variable 'obj2' because parameter 'b' is marked as lifetimebound}}
               obj1,  // expected-warning {{local variable 'obj1' does not live long enough}}
               obj2); // expected-warning {{local variable 'obj2' does not live long enough}}
  }                              // expected-note {{local variable 'obj1' is destroyed here}} \
                                 // expected-note {{local variable 'obj2' is destroyed here}}
  v.use();                       // expected-note 2 {{later used here}}
}

void lifetimebound_multiple_args_potential(bool cond) {
  MyObj safe;
  View v = safe;
  {
    MyObj obj1;
    if (cond) {
      MyObj obj2;
      v = Choose(true,             // expected-note {{result of call to 'Choose' aliases the storage of local variable 'obj1' because parameter 'a' is marked as lifetimebound}} \
                                   // expected-note {{result of call to 'Choose' aliases the storage of local variable 'obj2' because parameter 'b' is marked as lifetimebound}}
                 obj1,             // expected-warning {{local variable 'obj1' does not live long enough}}
                 obj2);            // expected-warning {{local variable 'obj2' does not live long enough}}
    }                              // expected-note {{local variable 'obj2' is destroyed here}}
  }                                // expected-note {{local variable 'obj1' is destroyed here}}
  v.use();                         // expected-note 2 {{later used here}}
}

// FIXME: Detect this.
void func_pointer() {
  View p;
  View (*func_ptr)(View v [[clang::lifetimebound]]);
  {
   MyObj s;
   View a = Identity(s);
   p = func_ptr(a);
  }
  p.use();
}

View SelectFirst(View a [[clang::lifetimebound]], View b);
void lifetimebound_mixed_args() {
  View v;
  {
    MyObj obj1, obj2;
    v = SelectFirst(obj1,        // expected-warning {{local variable 'obj1' does not live long enough}} \
                                 // expected-note {{result of call to 'SelectFirst' aliases the storage of local variable 'obj1' because parameter 'a' is marked as lifetimebound}}
                    obj2);
  }                              // expected-note {{local variable 'obj1' is destroyed here}}
  v.use();                       // expected-note {{later used here}}
}

struct LifetimeBoundMember {
  LifetimeBoundMember();
  View get() const [[clang::lifetimebound]];
  operator View() const [[clang::lifetimebound]];
};

void lifetimebound_member_function() {
  View v;
  {
    MyObj obj;
    v  = obj.getView(); // expected-warning {{local variable 'obj' does not live long enough}} \
                        // expected-note {{result of call to 'getView' aliases the storage of local variable 'obj' because the implicit object parameter is marked as lifetimebound}}
  }                     // expected-note {{local variable 'obj' is destroyed here}}
  v.use();              // expected-note {{later used here}}
}

struct LifetimeBoundConversionView {
  LifetimeBoundConversionView();
  ~LifetimeBoundConversionView();
  operator View() const [[clang::lifetimebound]];
};

void lifetimebound_conversion_operator() {
  View v;
  {
    LifetimeBoundConversionView obj;
    v = obj;  // expected-warning {{local variable 'obj' does not live long enough}}
  }           // expected-note {{local variable 'obj' is destroyed here}}
  v.use();    // expected-note {{later used here}}
}

void lifetimebound_chained_calls() {
  View v;
  {
    MyObj obj;
    v = Identity(Identity(Identity(obj))); // expected-warning {{local variable 'obj' does not live long enough}} \
                                           // expected-note 3 {{result of call to 'Identity' aliases the storage of local variable 'obj' because parameter 'v' is marked as lifetimebound}}
  }                                        // expected-note {{local variable 'obj' is destroyed here}}
  v.use();                                 // expected-note {{later used here}}
}

void lifetimebound_with_pointers() {
  MyObj* ptr;
  {
    MyObj obj;
    ptr = GetPointer(obj); // expected-warning {{local variable 'obj' does not live long enough}} \
                           // expected-note {{result of call to 'GetPointer' aliases the storage of local variable 'obj' because parameter 'obj' is marked as lifetimebound}}
  }                        // expected-note {{local variable 'obj' is destroyed here}}
  use(*ptr);               // expected-note {{later used here}}
}

void chained_assignment_lifetimebound_call() {
  MyObj *p, *obj;
  {
    MyObj s;
    p = Identity(obj = &s); // expected-warning {{does not live long enough}} \
                            // expected-note {{result of call to 'Identity' aliases the storage of local variable 's' because parameter 'v' is marked as lifetimebound}}
  }                         // expected-note {{local variable 's' is destroyed here}}
  use(*p);                  // expected-note {{later used here}}
}

void lifetimebound_no_error_safe_usage() {
  MyObj obj;
  View v1 = Identity(obj);      // No warning - obj lives long enough
  View v2 = Choose(true, v1, Identity(obj)); // No warning - all args are safe
  v2.use();                     // Safe usage
}

void lifetimebound_partial_safety(bool cond) {
  MyObj safe_obj;
  View v = safe_obj;
  
  if (cond) {
    MyObj temp_obj;
    v = Choose(true,      // expected-note {{result of call to 'Choose' aliases the storage of local variable 'temp_obj' because parameter 'b' is marked as lifetimebound}}
               safe_obj,
               temp_obj); // expected-warning {{local variable 'temp_obj' does not live long enough}}
  }                       // expected-note {{local variable 'temp_obj' is destroyed here}}
  v.use();                // expected-note {{later used here}}
}

const MyObj& GetObject(View v [[clang::lifetimebound]]);
void lifetimebound_return_reference() {
  View v;
  const MyObj* ptr;
  {
    MyObj obj;
    View temp_v = obj;  // expected-warning {{local variable 'obj' does not live long enough}}
    const MyObj& ref = GetObject(temp_v); // expected-note {{local variable 'temp_v' aliases the storage of local variable 'obj'}} \
                                          // expected-note {{result of call to 'GetObject' aliases the storage of local variable 'obj' because parameter 'v' is marked as lifetimebound}}
    ptr = &ref;
  }                       // expected-note {{local variable 'obj' is destroyed here}}
  use(*ptr);              // expected-note {{later used here}}
}

struct LifetimeBoundCtor {
  LifetimeBoundCtor();
  LifetimeBoundCtor(const MyObj& obj [[clang::lifetimebound]]);
  LifetimeBoundCtor(const MyObj& obj, int); // not lifetimebound ctor.
  LifetimeBoundCtor(int* p [[clang::lifetimebound]]);
  LifetimeBoundCtor(std::string_view sv [[clang::lifetimebound]]);
};

void lifetimebound_ctor() {
  LifetimeBoundCtor v;
  {
    MyObj obj;
    v = obj; // expected-warning {{local variable 'obj' does not live long enough}}
  }          // expected-note {{local variable 'obj' is destroyed here}}
  use(v);    // expected-note {{later used here}}
}

void lifetimebound_ctor_functional_cast() {
  LifetimeBoundCtor v;
  {
    MyObj obj;
    v = LifetimeBoundCtor(obj); // expected-warning {{local variable 'obj' does not live long enough}}
  }                             // expected-note {{local variable 'obj' is destroyed here}}
  use(v);                       // expected-note {{later used here}}
}

void lifetimebound_ctor_c_style_cast() {
  LifetimeBoundCtor v;
  {
    MyObj obj;
    v = (LifetimeBoundCtor)(obj); // expected-warning {{local variable 'obj' does not live long enough}}
  }                               // expected-note {{local variable 'obj' is destroyed here}}
  use(v);                         // expected-note {{later used here}}
}

void lifetimebound_ctor_static_cast() {
  LifetimeBoundCtor v;
  {
    MyObj obj;
    v = static_cast<LifetimeBoundCtor>(obj); // expected-warning {{local variable 'obj' does not live long enough}}
  }                                          // expected-note {{local variable 'obj' is destroyed here}}
  use(v);                                    // expected-note {{later used here}}
}

void lifetimebound_make_unique() {
  std::unique_ptr<LifetimeBoundCtor> ptr;
  {
    MyObj obj;
    ptr = std::make_unique<LifetimeBoundCtor>(obj); // tu-warning {{local variable 'obj' does not live long enough}} \
                                                    // tu-note {{result of call to 'make_unique<LifetimeBoundCtor, MyObj &>' aliases the storage of local variable 'obj' because parameter 'args' is inferred as lifetimebound}}
  }                                                 // tu-note {{local variable 'obj' is destroyed here}}
  use(ptr);                                         // tu-note {{later used here}}
}

void non_lifetimebound_make_unique() {
  std::unique_ptr<LifetimeBoundCtor> ptr;
  {
    MyObj obj;
    // No error as the ctor is not lifetimebound.
    ptr = std::make_unique<LifetimeBoundCtor>(obj, 0);
  }
  use(ptr);
}

void lifetimebound_make_unique_temp() {
  std::unique_ptr<LifetimeBoundCtor> ptr = std::make_unique<LifetimeBoundCtor>(MyObj()); // tu-warning {{temporary object does not live long enough}} \
                                                                                         // tu-note {{temporary object is destroyed here}} \
                                                                                         // tu-note {{result of call to 'make_unique<LifetimeBoundCtor, MyObj>' aliases the storage of temporary object because parameter 'args' is inferred as lifetimebound}}
  use(ptr);  // tu-note {{later used here}}
}

// FIXME: make_unique annotation cannot be inferred for pointer param in constructor
void lifetimebound_make_unique_raw_ptr() {
  std::unique_ptr<LifetimeBoundCtor> ptr;
  int x = 0;
  {
    int* p = &x;
    ptr = std::make_unique<LifetimeBoundCtor>(p);
  }
  use(ptr);
}

// FIXME: make_unique annotation cannot be inferred for view-type param in constructor
void lifetimebound_make_unique_string_view_local() {
  std::unique_ptr<LifetimeBoundCtor> ptr;
  {
    std::string s;
    std::string_view sv(s);
    ptr = std::make_unique<LifetimeBoundCtor>(sv);
  }
  use(ptr);
}

struct MultiLifetimeBoundCtor {
  MultiLifetimeBoundCtor(const MyObj& obj1 [[clang::lifetimebound]], const MyObj& obj2);
  MultiLifetimeBoundCtor(const MyObj& obj1, const MyObj& obj2 [[clang::lifetimebound]], int);
  MultiLifetimeBoundCtor(const MyObj& obj1 [[clang::lifetimebound]], const MyObj& obj2 [[clang::lifetimebound]], double);
};

void lifetimebound_make_unique_multi_params() {
  std::unique_ptr<MultiLifetimeBoundCtor> ptr;
  MyObj obj_long;
  {
    MyObj obj_short;
    ptr = std::make_unique<MultiLifetimeBoundCtor>(obj_short, obj_long); // tu-warning {{local variable 'obj_short' does not live long enough}} \
                                                                         // tu-note {{result of call to 'make_unique<MultiLifetimeBoundCtor, MyObj &, MyObj &>' aliases the storage of local variable 'obj_short' because parameter 'args' is inferred as lifetimebound}}
  } // tu-note {{local variable 'obj_short' is destroyed here}}
  use(ptr);  // tu-note {{later used here}}
}

void lifetimebound_make_unique_multi_params2() {
  std::unique_ptr<MultiLifetimeBoundCtor> ptr;
  MyObj obj_long;
  {
    MyObj obj_short;
    ptr = std::make_unique<MultiLifetimeBoundCtor>(obj_long, obj_short, 1); // tu-warning {{local variable 'obj_short' does not live long enough}} \
                                                                            // tu-note {{result of call to 'make_unique<MultiLifetimeBoundCtor, MyObj &, MyObj &, int>' aliases the storage of local variable 'obj_short' because parameter 'args' is inferred as lifetimebound}}
  } // tu-note {{local variable 'obj_short' is destroyed here}}
  use(ptr);  // tu-note {{later used here}}
}

void lifetimebound_make_unique_multi_params2_no_error_case() {
  std::unique_ptr<MultiLifetimeBoundCtor> ptr;
  MyObj obj_long;
  {
    MyObj obj_short;
    ptr = std::make_unique<MultiLifetimeBoundCtor>(obj_short, obj_long, 1);
  }
  use(ptr);
}

void lifetimebound_make_unique_multi_params3_1() {
  std::unique_ptr<MultiLifetimeBoundCtor> ptr;
  MyObj obj_long;
  {
    MyObj obj_short;
    ptr = std::make_unique<MultiLifetimeBoundCtor>(obj_short, obj_long, 1.0); // tu-warning {{local variable 'obj_short' does not live long enough}} \
                                                                              // tu-note {{result of call to 'make_unique<MultiLifetimeBoundCtor, MyObj &, MyObj &, double>' aliases the storage of local variable 'obj_short' because parameter 'args' is inferred as lifetimebound}}
  } // tu-note {{local variable 'obj_short' is destroyed here}}
  use(ptr);  // tu-note {{later used here}}
}

void lifetimebound_make_unique_multi_params3_2() {
  std::unique_ptr<MultiLifetimeBoundCtor> ptr;
  MyObj obj_long;
  {
    MyObj obj_short;
    ptr = std::make_unique<MultiLifetimeBoundCtor>(obj_long, obj_short, 1.0); // tu-warning {{local variable 'obj_short' does not live long enough}} \
                                                                              // tu-note {{result of call to 'make_unique<MultiLifetimeBoundCtor, MyObj &, MyObj &, double>' aliases the storage of local variable 'obj_short' because parameter 'args' is inferred as lifetimebound}}
  } // tu-note {{local variable 'obj_short' is destroyed here}}
  use(ptr);  // tu-note {{later used here}}
}

View lifetimebound_return_of_local() {
  MyObj stack;
  return Identity(stack); // expected-warning {{stack memory associated with local variable 'stack' is returned}}
                          // expected-note@-1 {{returned here}}
}

const MyObj& lifetimebound_return_ref_to_local() {
  MyObj stack;
  return IdentityRef(stack); // expected-warning {{stack memory associated with local variable 'stack' is returned}}
                             // expected-note@-1 {{returned here}}
}

View lifetimebound_return_by_value_param(MyObj stack_param) {
  return Identity(stack_param); // expected-warning {{stack memory associated with parameter 'stack_param' is returned}}
                                // expected-note@-1 {{returned here}}
}

View lifetimebound_return_by_value_multiple_param(int cond, MyObj a, MyObj b, MyObj c) {
  if (cond == 1) 
    return Identity(a); // expected-warning {{stack memory associated with parameter 'a' is returned}}
                        // expected-note@-1 {{returned here}}
  if (cond == 2) 
    return Identity(b); // expected-warning {{stack memory associated with parameter 'b' is returned}}
                        // expected-note@-1 {{returned here}}
  return Identity(c); // expected-warning {{stack memory associated with parameter 'c' is returned}}
                      // expected-note@-1 {{returned here}}
}

template<class T>
View lifetimebound_return_by_value_param_template(T t) {
  return Identity(t); // expected-warning {{stack memory associated with parameter 't' is returned}}
                      // expected-note@-1 {{returned here}}
}
void use_lifetimebound_return_by_value_param_template() { 
  lifetimebound_return_by_value_param_template(MyObj{}); // function-note {{in instantiation of}}
}

void lambda_uar_param() {
  auto lambda = [](MyObj stack_param) {
    return Identity(stack_param); // expected-warning {{stack memory associated with parameter 'stack_param' is returned}}
                                  // expected-note@-1 {{returned here}}
  };
  lambda(MyObj{});
}

// FIXME: This should be detected. We see correct destructors but origin flow breaks somewhere.
namespace VariadicTemplatedParamsUAR {

template<typename... Args>
View Max(Args... args [[clang::lifetimebound]]);

template<typename... Args>
View lifetimebound_return_of_variadic_param(Args... args) {
  return Max(args...);
}
void test_variadic() {
  lifetimebound_return_of_variadic_param(MyObj{1}, MyObj{2}, MyObj{3});
}
} // namespace VariadicTemplatedParamsUAR

// FIXME: Fails to diagnose UAF when a reference to a by-value param escapes via an out-param.
void uaf_from_by_value_param_failing(MyObj param, View* out_p) {
  *out_p = Identity(param);
}

// Conditional operator.
void conditional_operator_one_unsafe_branch(bool cond) {
  MyObj safe;
  MyObj* p = &safe;
  {
    MyObj temp;
    p = cond ? &temp  // expected-warning {{local variable 'temp' does not live long enough}}
             : &safe;
  }  // expected-note {{local variable 'temp' is destroyed here}}

  // This is not a use-after-free for any value of `cond` but the analysis
  // cannot reason this and marks the above as a false positive. This 
  // ensures safety regardless of cond's value.
  if (cond) 
    p = &safe;
  use(*p);   // expected-note {{later used here}}
}

void conditional_operator_two_unsafe_branches(bool cond) {
  MyObj* p;
  {
    MyObj a, b;
    p = cond ? &a   // expected-warning {{local variable 'a' does not live long enough}}
             : &b;  // expected-warning {{local variable 'b' does not live long enough}}
  }  // expected-note {{local variable 'b' is destroyed here}} expected-note {{local variable 'a' is destroyed here}}
  use(*p);   // expected-note 2 {{later used here}}
}

void conditional_operator_nested(bool cond) {
  MyObj* p;
  {
    MyObj a, b, c, d;
    p = cond ? cond ? &a    // expected-warning {{local variable 'a' does not live long enough}}.
                    : &b    // expected-warning {{local variable 'b' does not live long enough}}.
             : cond ? &c    // expected-warning {{local variable 'c' does not live long enough}}.
                    : &d;   // expected-warning {{local variable 'd' does not live long enough}}.
  }  // expected-note {{local variable 'a' is destroyed here}} expected-note {{local variable 'd' is destroyed here}} expected-note {{local variable 'b' is destroyed here}} expected-note {{local variable 'c' is destroyed here}}
  use(*p);   // expected-note 4 {{later used here}}
}

void conditional_operator_lifetimebound(bool cond) {
  MyObj* p;
  {
    MyObj a, b;
    p = Identity(cond ? &a    // expected-warning {{local variable 'a' does not live long enough}} \
                              // expected-note {{result of call to 'Identity' aliases the storage of local variable 'a' because parameter 'v' is marked as lifetimebound}} \
                              // expected-note {{result of call to 'Identity' aliases the storage of local variable 'b' because parameter 'v' is marked as lifetimebound}}
                      : &b);  // expected-warning {{local variable 'b' does not live long enough}}
  }  // expected-note {{local variable 'b' is destroyed here}} expected-note {{local variable 'a' is destroyed here}}
  use(*p);   // expected-note 2 {{later used here}}
}

void conditional_operator_lifetimebound_nested(bool cond) {
  MyObj* p;
  {
    MyObj a, b;
    p = Identity(cond ? Identity(&a)    // expected-warning {{local variable 'a' does not live long enough}} \
                                        // expected-note 2 {{result of call to 'Identity' aliases the storage of local variable 'a' because parameter 'v' is marked as lifetimebound}} \
                                        // expected-note {{result of call to 'Identity' aliases the storage of local variable 'b' because parameter 'v' is marked as lifetimebound}}
                      : Identity(&b));  // expected-warning {{local variable 'b' does not live long enough}} \
                                        // expected-note {{result of call to 'Identity' aliases the storage of local variable 'b' because parameter 'v' is marked as lifetimebound}}
  }  // expected-note {{local variable 'b' is destroyed here}} expected-note {{local variable 'a' is destroyed here}}
  use(*p);   // expected-note 2 {{later used here}}
}

void conditional_operator_lifetimebound_nested_deep(bool cond) {
  MyObj* p;
  {
    MyObj a, b, c, d;
    p = Identity(cond ? Identity(cond ? &a     // expected-warning {{local variable 'a' does not live long enough}} \
                                               // expected-note 2 {{result of call to 'Identity' aliases the storage of local variable 'a' because parameter 'v' is marked as lifetimebound}} \
                                               // expected-note 2 {{result of call to 'Identity' aliases the storage of local variable 'b' because parameter 'v' is marked as lifetimebound}} \
                                               // expected-note {{result of call to 'Identity' aliases the storage of local variable 'c' because parameter 'v' is marked as lifetimebound}} \
                                               // expected-note {{result of call to 'Identity' aliases the storage of local variable 'd' because parameter 'v' is marked as lifetimebound}}
                                      : &b)    // expected-warning {{local variable 'b' does not live long enough}}
                      : Identity(cond ? &c     // expected-warning {{local variable 'c' does not live long enough}} \
                                               // expected-note {{result of call to 'Identity' aliases the storage of local variable 'c' because parameter 'v' is marked as lifetimebound}} \
                                               // expected-note {{result of call to 'Identity' aliases the storage of local variable 'd' because parameter 'v' is marked as lifetimebound}}
                                      : &d));  // expected-warning {{local variable 'd' does not live long enough}}
  }  // expected-note {{local variable 'a' is destroyed here}} expected-note {{local variable 'd' is destroyed here}} expected-note {{local variable 'b' is destroyed here}} expected-note {{local variable 'c' is destroyed here}}
  use(*p);   // expected-note 4 {{later used here}}
}

// Comma operator.
int side();
void comma_use_after_scope() {
  MyObj* p;
  {
    MyObj temp;
    p = (side(), &temp);  // expected-warning {{local variable 'temp' does not live long enough}}
  }                       // expected-note {{local variable 'temp' is destroyed here}}
  use(*p);                // expected-note {{later used here}}
}

void comma_nested() {
  MyObj* p;
  {
    MyObj temp;
    p = (side(), (side(), &temp));  // expected-warning {{local variable 'temp' does not live long enough}}
  }                                 // expected-note {{local variable 'temp' is destroyed here}}
  use(*p);                          // expected-note {{later used here}}
}

void comma_masked_by_conditional(bool cond) {
  MyObj safe;
  MyObj* keep = &safe;
  MyObj* p;
  {
    MyObj temp;
    p = cond ? keep : (side(), &temp);  // expected-warning {{local variable 'temp' does not live long enough}}
  }                                     // expected-note {{local variable 'temp' is destroyed here}}
  use(*p);                              // expected-note {{later used here}}
}

void comma_safe() {
  MyObj safe;
  MyObj* p = (side(), &safe);
  use(*p);   // no-warning
}

// GNU binary conditional operator `a ?: b`.
void binary_conditional_false_unsafe(MyObj* in) {
  MyObj* p;
  {
    MyObj temp;
    p = in ?: &temp;  // expected-warning {{local variable 'temp' does not live long enough}}
  }                   // expected-note {{local variable 'temp' is destroyed here}}
  use(*p);            // expected-note {{later used here}}
}

void binary_conditional_common_unsafe(MyObj* fallback) {
  MyObj* p;
  {
    MyObj temp;
    MyObj* t = &temp;   // expected-warning {{local variable 'temp' does not live long enough}}
    p = t ?: fallback;
  }                     // expected-note {{local variable 'temp' is destroyed here}}
  use(*p);              // expected-note {{later used here}}
}

void binary_conditional_safe(MyObj* in) {
  MyObj fallback;
  MyObj* p = in ?: &fallback;
  use(*p);   // no-warning
}

void binary_conditional_nested(MyObj* a, MyObj* b) {
  MyObj* p;
  {
    MyObj temp;
    p = a ?: b ?: &temp;  // expected-warning {{local variable 'temp' does not live long enough}}
  }                       // expected-note {{local variable 'temp' is destroyed here}}
  use(*p);                // expected-note {{later used here}}
}

void binary_conditional_masked_by_conditional(bool cond, MyObj* in) {
  MyObj safe;
  MyObj* keep = &safe;
  MyObj* p;
  {
    MyObj temp;
    p = cond ? keep : (in ?: &temp);  // expected-warning {{local variable 'temp' does not live long enough}}
  }                                   // expected-note {{local variable 'temp' is destroyed here}}
  use(*p);                            // expected-note {{later used here}}
}

void binary_conditional_use_after_free(int* in) {
  int* h = new int;  // expected-warning {{allocated object does not live long enough}}
  int* p = in ?: h;
  delete h;          // expected-note {{allocated object is freed here}}
  use(*p);           // expected-note {{later used here}}
}

int** binary_conditional_double_ptr(int** in) {
  int* local = nullptr;
  int** p = in ?: &local;  // expected-warning {{stack memory associated with local variable 'local' is returned}}
  return p;                // expected-note {{returned here}}
}

// A constexpr operator bool folds the condition and prunes an arm; the surviving
// value must still flow without tripping the origin shape invariant.
struct [[gsl::Pointer]] TrueView {
  const int *p;
  constexpr TrueView(const int &x [[clang::lifetimebound]]) : p(&x) {}
  constexpr explicit operator bool() const { return true; }
};
struct [[gsl::Pointer]] FalseView {
  const int *p;
  constexpr FalseView(const int &x [[clang::lifetimebound]]) : p(&x) {}
  constexpr explicit operator bool() const { return false; }
};

TrueView binary_conditional_folded_true(TrueView fb) {
  int local = 0;
  return TrueView(local) ?: fb;  // expected-warning {{stack memory associated with local variable 'local' is returned}} expected-note {{returned here}}
}

FalseView binary_conditional_folded_false(FalseView fb) {
  int local = 0;
  return FalseView(local) ?: fb;  // no-warning (result is always fb)
}

// Unary plus on a pointer is the identity, so the result carries the operand's
// loans.
namespace unary_plus {

void borrow_of_local() {
  int *p;
  {
    int local = 0;
    p = +&local; // expected-warning {{local variable 'local' does not live long enough}}
  }              // expected-note {{local variable 'local' is destroyed here}}
  use(p);        // expected-note {{later used here}}
}

int *return_borrow_of_local() {
  int local = 0;
  return +&local; // expected-warning {{stack memory associated with local variable 'local' is returned}}
                  // expected-note@-1 {{returned here}}
}

// A pointer glvalue operand forwards its loan too.
void forward_pointer_value() {
  int *p;
  {
    int local = 0;
    int *q = &local; // expected-warning {{local variable 'local' does not live long enough}}
    p = +q;          // expected-note {{local variable 'q' aliases the storage of local variable 'local'}}
  }                  // expected-note {{local variable 'local' is destroyed here}}
  use(p);            // expected-note {{later used here}}
}

// Negative: a long-lived borrow stays silent.
void ok() {
  static int s;
  int *p = +&s;
  use(p); // no-warning
}

// Multi-level: the deeper origin flows through unary plus too.
int **return_multilevel() {
  int a = 1;
  int *b = &a;   // expected-warning {{stack memory associated with local variable 'a' is returned}}
  int **c = +&b; // expected-warning {{stack memory associated with local variable 'b' is returned}}
  return c;      // expected-note 2 {{returned here}}
}
} // namespace unary_plus

void simpleparen() {
  MyObj* p;
  {
    MyObj a;
    MyObj* b = &a;  // expected-warning {{local variable 'a' does not live long enough}}
    p = (((b)));    // expected-note {{local variable 'b' aliases the storage of local variable 'a'}}
  }                 // expected-note {{local variable 'a' is destroyed here}}
  use(*p);          // expected-note {{later used here}}
}

void parentheses(bool cond) {
  MyObj* p;
  {
    MyObj a;
    p = &((((a))));  // expected-warning {{local variable 'a' does not live long enough}}
  }                  // expected-note {{local variable 'a' is destroyed here}}
  use(*p);           // expected-note {{later used here}}

  {
    MyObj a;
    p = ((GetPointer((a))));  // expected-warning {{local variable 'a' does not live long enough}} \
                              // expected-note {{result of call to 'GetPointer' aliases the storage of local variable 'a' because parameter 'obj' is marked as lifetimebound}}
  }                           // expected-note {{local variable 'a' is destroyed here}}
  use(*p);                    // expected-note {{later used here}}

  {
    MyObj a, b, c, d;
    p = &(cond ? (cond ? a     // expected-warning {{local variable 'a' does not live long enough}}.
                       : b)    // expected-warning {{local variable 'b' does not live long enough}}.
               : (cond ? c     // expected-warning {{local variable 'c' does not live long enough}}.
                       : d));  // expected-warning {{local variable 'd' does not live long enough}}.
  }  // expected-note {{local variable 'b' is destroyed here}} expected-note {{local variable 'c' is destroyed here}} expected-note {{local variable 'a' is destroyed here}} expected-note {{local variable 'd' is destroyed here}}
  use(*p);   // expected-note 4 {{later used here}}

  {
    MyObj a, b, c, d;
    p = ((cond ? (((cond ? &a : &b)))   // expected-warning {{local variable 'b' does not live long enough}} expected-warning {{local variable 'a' does not live long enough}}.
              : &(((cond ? c : d)))));  // expected-warning {{local variable 'd' does not live long enough}} expected-warning {{local variable 'c' does not live long enough}}.
  }  // expected-note {{local variable 'd' is destroyed here}} expected-note {{local variable 'b' is destroyed here}} expected-note {{local variable 'c' is destroyed here}} expected-note {{local variable 'a' is destroyed here}}
  use(*p);   // expected-note 4 {{later used here}}

}

void use_temporary_after_destruction() {
  View a;
  a = non_trivially_destructed_temporary(); // expected-warning {{temporary object does not live long enough}} \
                  expected-note {{temporary object is destroyed here}}
  use(a); // expected-note {{later used here}}
}

void passing_temporary_to_lifetime_bound_function() {
  View a = construct_view(non_trivially_destructed_temporary()); // expected-warning {{temporary object does not live long enough}} \
                expected-note {{temporary object is destroyed here}} \
                expected-note {{result of call to 'construct_view' aliases the storage of temporary object because parameter 'obj' is marked as lifetimebound}}
  use(a); // expected-note {{later used here}}
}

void use_trivial_temporary_after_destruction() {
  View a;
  a = trivially_destructed_temporary(); // expected-warning {{temporary object does not live long enough}} \
                expected-note {{temporary object is destroyed here}}
  use(a); // expected-note {{later used here}}
}

namespace cast_modeling {
// A pointer bit-cast (`__builtin_bit_cast`/`std::bit_cast`) preserves the
// value, so a borrow flowed through it is tracked (matching reinterpret_cast).
int *bit_cast_stack() {
  int x = 0;
  return __builtin_bit_cast(int *, &x); // expected-warning {{stack memory associated with local variable 'x' is returned}} expected-note {{returned here}}
}

int *bit_cast_static() {
  static int s = 0;
  return __builtin_bit_cast(int *, &s); // no-warning
}

void bit_cast_use_after_scope() {
  int *p;
  {
    int local = 0;
    p = __builtin_bit_cast(int *, &local); // expected-warning {{local variable 'local' does not live long enough}}
  }                                        // expected-note {{destroyed here}}
  use(*p);                                 // expected-note {{later used here}}
}

int **bit_cast_multilevel() {
  int *p = nullptr;
  return __builtin_bit_cast(int **, &p); // expected-warning {{stack memory associated with local variable 'p' is returned}} expected-note {{returned here}}
}
} // namespace cast_modeling

namespace FullExprCleanupLoc {
void var_initializer() {
  View v = non_trivially_destructed_temporary() // expected-warning {{temporary object does not live long enough}} \
                                                // expected-note {{result of call to 'getView' aliases the storage of temporary object because the implicit object parameter is marked as lifetimebound}}
               .getView(); // expected-note {{temporary object is destroyed here}}
  v.use(); // expected-note {{later used here}}
}

void expr_statement() {
  View v;
  v = non_trivially_destructed_temporary() // expected-warning {{temporary object does not live long enough}} \
                                           // expected-note {{result of call to 'getView' aliases the storage of temporary object because the implicit object parameter is marked as lifetimebound}}
          .getView(); // expected-note {{temporary object is destroyed here}}
  v.use(); // expected-note {{later used here}}
}
} // namespace FullExprCleanupLoc

namespace GH162834 {
// https://github.com/llvm/llvm-project/issues/162834
template <class T>
struct StatusOr {
  ~StatusOr() {}
  const T& value() const& [[clang::lifetimebound]] { return data; }

  private:
  T data;
};

StatusOr<View> getViewOr();
StatusOr<MyObj> getStringOr();
StatusOr<MyObj*> getPointerOr();

void foo() {
  View view;
  {
    StatusOr<View> view_or = getViewOr();
    view = view_or.value();
  }
  use(view);
}

void bar() {
  MyObj* pointer;
  {
    StatusOr<MyObj*> pointer_or = getPointerOr();
    pointer = pointer_or.value();
  }
  use(*pointer);
}

void foobar() {
  View view;
  {
    StatusOr<MyObj> string_or = getStringOr();
    view = string_or. // expected-warning {{local variable 'string_or' does not live long enough}} \
                      // expected-note {{result of call to 'value' aliases the storage of local variable 'string_or' because the implicit object parameter is marked as lifetimebound}}
            value();
  }                     // expected-note {{local variable 'string_or' is destroyed here}}
  use(view);            // expected-note {{later used here}}
}
} // namespace GH162834

namespace RangeBasedForLoop {
struct MyObjStorage {
  MyObj objs[1];
  MyObjStorage() {}
  ~MyObjStorage() {}
  const MyObj *begin() const [[clang::lifetimebound]]  { return objs; }
  const MyObj *end() const { return objs + 1; }
};

void range_based_for_use_after_scope() {
  View v;
  {
    MyObjStorage s;
    for (const MyObj &o : s) { // expected-warning {{local variable 's' does not live long enough}} \
                               // expected-note {{local variable '__range2' aliases the storage of local variable 's'}}
      v = o;
    }
  } // expected-note {{local variable 's' is destroyed here}}
  v.use(); // expected-note {{later used here}}
}

View range_based_for_use_after_return() {
  MyObjStorage s;
  for (const MyObj &o : s) { // expected-warning {{stack memory associated with local variable 's' is returned}} \
                             // expected-note {{local variable '__range1' aliases the storage of local variable 's'}}
    return o;                // expected-note {{returned here}}
  }
  return *s.begin();  // expected-warning {{stack memory associated with local variable 's' is returned}} \
                      // expected-note {{result of call to 'begin' aliases the storage of local variable 's' because the implicit object parameter is marked as lifetimebound}} \
                      // expected-note {{returned here}}
}

void range_based_for_not_reference() {
  View v;
  {
    MyObjStorage s;
    for (MyObj o : s) { // expected-note {{local variable 'o' is destroyed here}}
      v = o; // expected-warning {{local variable 'o' does not live long enough}}
    }
  }
  v.use();  // expected-note {{later used here}}
}

void range_based_for_no_error() {
  View v;
  MyObjStorage s;
  for (const MyObj &o : s) {
    v = o;
  }
  v.use();
}

} // namespace RangeBaseForLoop

namespace UserDefinedDereference {
// Test user-defined dereference operators with lifetimebound
template<typename T>
struct SmartPtr {
  T* ptr;
  SmartPtr() {}
  SmartPtr(T* p) : ptr(p) {}
  T& operator*() const [[clang::lifetimebound]] { return *ptr; }
  T* operator->() const [[clang::lifetimebound]] { return ptr; }
};

void test_user_defined_deref_uaf() {
  MyObj* p;
  {
    MyObj obj;
    SmartPtr<MyObj> smart_ptr(&obj);
    p = &(*smart_ptr);  // expected-warning {{local variable 'smart_ptr' does not live long enough}} \
                        // expected-note {{result of call to 'operator*' aliases the storage of local variable 'smart_ptr' because the implicit object parameter is marked as lifetimebound}}
  }                     // expected-note {{local variable 'smart_ptr' is destroyed here}}
  use(*p);              // expected-note {{later used here}}
}

MyObj& test_user_defined_deref_uar() {
  MyObj obj;
  SmartPtr<MyObj> smart_ptr(&obj);
  return *smart_ptr;  // expected-warning {{stack memory associated with local variable 'smart_ptr' is returned}}
                      // expected-note@-1 {{returned here}}
}

void test_user_defined_deref_with_view() {
  View v;
  {
    MyObj obj;
    SmartPtr<MyObj> smart_ptr(&obj);
    v = *smart_ptr;  // expected-warning {{local variable 'smart_ptr' does not live long enough}} \
                     // expected-note {{result of call to 'operator*' aliases the storage of local variable 'smart_ptr' because the implicit object parameter is marked as lifetimebound}}
  }                  // expected-note {{local variable 'smart_ptr' is destroyed here}}
  v.use();           // expected-note {{later used here}}
}

void test_user_defined_deref_arrow() {
  MyObj* p;
  {
    MyObj obj;
    SmartPtr<MyObj> smart_ptr(&obj);
    p = smart_ptr.operator->();  // expected-warning {{local variable 'smart_ptr' does not live long enough}} \
                                 // expected-note {{result of call to 'operator->' aliases the storage of local variable 'smart_ptr' because the implicit object parameter is marked as lifetimebound}}
  }                              // expected-note {{local variable 'smart_ptr' is destroyed here}}
  use(*p);                       // expected-note {{later used here}}
}

void test_user_defined_deref_chained() {
  MyObj* p;
  {
    MyObj obj;
    SmartPtr<SmartPtr<MyObj>> double_ptr;
    p = &(**double_ptr);  // expected-warning {{local variable 'double_ptr' does not live long enough}} \
                          // expected-note 2 {{result of call to 'operator*' aliases the storage of local variable 'double_ptr' because the implicit object parameter is marked as lifetimebound}}
  }                       // expected-note {{local variable 'double_ptr' is destroyed here}}
  use(*p);                // expected-note {{later used here}}
}

} // namespace UserDefinedDereference

namespace structured_binding {
struct Pair {
  MyObj a;
  MyObj b;
  Pair() {}
  ~Pair() {}
};

// FIXME: Detect this.
void structured_binding_use_after_scope() {
  View v;
  {
    Pair p;
    auto &[a_ref, b_ref] = p;
    v = a_ref;
  }
  v.use();
}
}

namespace MaxFnLifetimeBound {

template<class T>
T&& MaxT(T&& a [[clang::lifetimebound]], T&& b [[clang::lifetimebound]]);

const MyObj& call_max_with_obj() {
  MyObj oa, ob;
  return  MaxT(oa,    // expected-warning {{stack memory associated with local variable 'oa' is returned}} \
                      // expected-note {{result of call to 'MaxT<MyObj &>' aliases the storage of local variable 'oa' because parameter 'a' is marked as lifetimebound}} \
                      // expected-note {{result of call to 'MaxT<MyObj &>' aliases the storage of local variable 'ob' because parameter 'b' is marked as lifetimebound}} \
                      // expected-note 2 {{returned here}}
               ob);   // expected-warning {{stack memory associated with local variable 'ob' is returned}}
                    
}

MyObj* call_max_with_obj_error() {
  MyObj oa, ob;
  return  &MaxT(oa,   // expected-warning {{stack memory associated with local variable 'oa' is returned}} \
                      // expected-note {{result of call to 'MaxT<MyObj &>' aliases the storage of local variable 'oa' because parameter 'a' is marked as lifetimebound}} \
                      // expected-note {{result of call to 'MaxT<MyObj &>' aliases the storage of local variable 'ob' because parameter 'b' is marked as lifetimebound}} \
                      // expected-note 2 {{returned here}}
                ob);  // expected-warning {{stack memory associated with local variable 'ob' is returned}}
}

const MyObj* call_max_with_ref_obj_error() {
  MyObj oa, ob;
  const MyObj& refa = oa;     // expected-warning {{stack memory associated with local variable 'oa' is returned}}
  const MyObj& refb = ob;     // expected-warning {{stack memory associated with local variable 'ob' is returned}}
  return  &MaxT(refa, refb);  // expected-note 2 {{returned here}} \
                              // expected-note {{result of call to 'MaxT<const MyObj &>' aliases the storage of local variable 'oa'}} \
                              // expected-note {{result of call to 'MaxT<const MyObj &>' aliases the storage of local variable 'ob'}}
}
const MyObj& call_max_with_ref_obj_return_ref_error() {
  MyObj oa, ob;
  const MyObj& refa = oa;     // expected-warning {{stack memory associated with local variable 'oa' is returned}}
  const MyObj& refb = ob;     // expected-warning {{stack memory associated with local variable 'ob' is returned}}
  return  MaxT(refa, refb);   // expected-note 2 {{returned here}}
}

MyObj call_max_with_obj_no_error() {
  MyObj oa, ob;
  return  MaxT(oa, ob);
}

const MyObj& call_max_with_ref_obj_no_error(const MyObj& a, const MyObj& b) {
  return  MaxT(a, b);
}

const View& call_max_with_view_with_error() {
  View va, vb;
  return MaxT(va,   // expected-warning {{stack memory associated with local variable 'va' is returned}} \
                    // expected-note {{result of call to 'MaxT<View &>' aliases the storage of local variable 'va' because parameter 'a' is marked as lifetimebound}} \
                    // expected-note {{result of call to 'MaxT<View &>' aliases the storage of local variable 'vb' because parameter 'b' is marked as lifetimebound}} \
                    // expected-note 2 {{returned here}}
              vb);  // expected-warning {{stack memory associated with local variable 'vb' is returned}}
}

struct [[gsl::Pointer]] NonTrivialPointer  { ~NonTrivialPointer(); };

const NonTrivialPointer& call_max_with_non_trivial_view_with_error() {
  NonTrivialPointer va, vb;
  return MaxT(va,   // expected-warning {{stack memory associated with local variable 'va' is returned}} \
                    // expected-note {{result of call to 'MaxT<MaxFnLifetimeBound::NonTrivialPointer &>' aliases the storage of local variable 'va' because parameter 'a' is marked as lifetimebound}} \
                    // expected-note {{result of call to 'MaxT<MaxFnLifetimeBound::NonTrivialPointer &>' aliases the storage of local variable 'vb' because parameter 'b' is marked as lifetimebound}} \
                    // expected-note 2 {{returned here}}
              vb);  // expected-warning {{stack memory associated with local variable 'vb' is returned}}
}

namespace MultiPointerTypes {
int** return_2p() {
  int a = 1;
  int* b = &a;  // expected-warning {{stack memory associated with local variable 'a' is returned}}
  int** c = &b; // expected-warning {{stack memory associated with local variable 'b' is returned}}
  return c;     // expected-note 2 {{returned here}}
}

int** return_2p_one_is_safe(int& a) {
  int* b = &a;
  int** c = &b; // expected-warning {{stack memory associated with local variable 'b' is returned}}
  return c;     // expected-note {{returned here}}
}

int*** return_3p() {
  int a = 1;
  int* b = &a;    // expected-warning {{stack memory associated with local variable 'a' is returned}}
  int** c = &b;   // expected-warning {{stack memory associated with local variable 'b' is returned}}
  int*** d = &c;  // expected-warning {{stack memory associated with local variable 'c' is returned}}
  return d;       // expected-note 3 {{returned here}}
}

View** return_view_p() {
  MyObj a;
  View b = a;     // expected-warning {{stack memory associated with local variable 'a' is returned}}
  View* c = &b;   // expected-warning {{stack memory associated with local variable 'b' is returned}}
  View** d = &c;  // expected-warning {{stack memory associated with local variable 'c' is returned}}
  return d;       // expected-note 3 {{returned here}}
}

} // namespace MultiPointerTypes

View call_max_with_view_without_error() {
  View va, vb;
  return MaxT(va, vb);
}

} // namespace StdMaxStyleLifetimeBound

namespace CppCoverage {

int getInt();

void ReferenceParam(unsigned Value, unsigned &Ref) {
  Value = getInt();
  Ref = getInt();
}

inline void normalize(int &exponent, int &mantissa) {
  const int shift = 1;
  exponent -= shift;
  mantissa <<= shift;
}

void add(int c, MyObj* node) {
  MyObj* arr[10];
  arr[4] = node;
}
} // namespace CppCoverage

namespace strict_warn_on_move {
void strict_warn_on_move() {
  MyObj b;
  View v;
  {
    MyObj a;
    v = a;            // expected-warning {{local variable 'a' may not live long enough. This could be a false positive as the storage may have been moved later}}
    b = std::move(a); // expected-note {{potentially moved here}}
  }                   // expected-note {{local variable 'a' is destroyed here}}
  use(v);             // expected-note {{later used here}}
}

void flow_sensitive(bool c) {
  View v;
  {
    MyObj a;
    if (c) {
      MyObj b = std::move(a);
      return;
    }
    v = a;  // expected-warning {{local variable 'a' does not live long enough}}
  }         // expected-note {{local variable 'a' is destroyed here}}
  use(v);   // expected-note {{later used here}}
}

void take(MyObj&&);
void detect_conditional(bool cond) {
  View v;
  {
    MyObj a, b;
    v = cond ? a : b; // expected-warning {{local variable 'a' may not live long enough. This could be a false positive as the storage may have been moved later}} \
                      // expected-warning {{local variable 'b' may not live long enough. This could be a false positive as the storage may have been moved later}}
    take(std::move(cond ? a : b)); // expected-note 2 {{potentially moved here}}
  }         // expected-note {{local variable 'b' is destroyed here}} expected-note {{local variable 'a' is destroyed here}}
  use(v);   // expected-note 2 {{later used here}}
}

void wrong_use_of_move_is_permissive() {
  View v;
  {
    MyObj a;
    v = std::move(a); // expected-warning {{local variable 'a' does not live long enough}} \
                      // expected-note {{result of call to 'move<MyObj &>' aliases the storage of local variable 'a' because parameter 't' is inferred as lifetimebound}}
  }         // expected-note {{local variable 'a' is destroyed here}}
  use(v);   // expected-note {{later used here}}
  const int* p;
  {
    MyObj a;
    p = std::move(a).getData(); // expected-warning {{local variable 'a' does not live long enough}} \
                                // expected-note {{result of call to 'move<MyObj &>' aliases the storage of local variable 'a' because parameter 't' is inferred as lifetimebound}} \
                                // expected-note {{result of call to 'getData' aliases the storage of local variable 'a' because the implicit object parameter is marked as lifetimebound}}
  }         // expected-note {{local variable 'a' is destroyed here}}
  use(p);   // expected-note {{later used here}}
}

void take(int*);
void test_release_no_uaf() {
  int* r;
  // Calling release() marks p as moved from, so its destruction doesn't invalidate r.
  {
    std::unique_ptr<int> p;
    r = p.get();        // expected-warning {{local variable 'p' may not live long enough. This could be a false positive as the storage may have been moved later}} \
                        // expected-note {{result of call to 'get' aliases the storage of local variable 'p' because the implicit object parameter is inferred as lifetimebound}}
    take(p.release());  // expected-note {{potentially moved here}}
  }                     // expected-note {{local variable 'p' is destroyed here}}
  use(*r);              // expected-note {{later used here}}
}
} // namespace strict_warn_on_move

// Implicit this annotations with redecls.
namespace GH172013 {
// https://github.com/llvm/llvm-project/issues/62072
// https://github.com/llvm/llvm-project/issues/172013
struct S {
    View x() const [[clang::lifetimebound]];
    MyObj i;
};

View S::x() const { return i; }

void bar() {
    View x;
    {
        S s;
        x = s.x(); // expected-warning {{local variable 's' does not live long enough}} \
                   // expected-note {{result of call to 'x' aliases the storage of local variable 's' because the implicit object parameter is marked as lifetimebound}}
        View y = S().x(); // expected-warning {{temporary object does not live long enough}} \
                             expected-note {{temporary object is destroyed here}} \
                             expected-note {{result of call to 'x' aliases the storage of temporary object because the implicit object parameter is marked as lifetimebound}}
        use(y);  // expected-note {{used here}}
    } // expected-note {{local variable 's' is destroyed here}}
    use(x);  // expected-note {{used here}}
}
}

namespace DereferenceViews {
const MyObj& testDeref(MyObj obj) {
  View v = obj; // expected-warning {{stack memory associated with parameter 'obj' is returned}}
  return *v;    // expected-note {{returned here}}
}
const MyObj* testDerefAddr(MyObj obj) {
  View v = obj; // expected-warning {{stack memory associated with parameter 'obj' is returned}}
  return &*v;   // expected-note {{returned here}} \
                // expected-note {{result of call to 'operator*' aliases the storage of parameter 'obj'}}
}
const MyObj* testData(MyObj obj) {
  View v = obj;     // expected-warning {{stack memory associated with parameter 'obj' is returned}}
  return v.data();  // expected-note {{returned here}}
}
const int* testLifetimeboundAccessorOfMyObj(MyObj obj) {
  View v = obj;                // expected-warning {{stack memory associated with parameter 'obj' is returned}}
  const MyObj* ptr = v.data(); // expected-note {{local variable 'v' aliases the storage of parameter 'obj'}} \
                               // expected-note {{result of call to 'data' aliases the storage of parameter 'obj' because the implicit object parameter is inferred as lifetimebound}}
  return ptr->getData();  // expected-note {{returned here}}
}
const int* testLifetimeboundAccessorOfMyObjThroughDeref(MyObj obj) {
  View v = obj;         // expected-warning {{stack memory associated with parameter 'obj' is returned}}
  return v->getData();  // expected-note {{returned here}} \
                        // expected-note {{result of call to 'operator->' aliases the storage of parameter 'obj'}}
}
} // namespace DereferenceViews

namespace ViewsBeginEndIterators {
template <typename T>
struct [[gsl::Pointer]] Iterator {
  Iterator operator++();
  T& operator*() const;
  T* operator->() const;
  bool operator!=(const Iterator& other) const;
};

template <typename T>
struct [[gsl::Owner]] Container {
using It = Iterator<T>;
It begin() const [[clang::lifetimebound]];
It end() const [[clang::lifetimebound]];
};

MyObj Global;

const MyObj& ContainerMyObjReturnRef(Container<MyObj> c) {
  for (const MyObj& x : c) {  // expected-warning {{stack memory associated with parameter 'c' is returned}} \
                              // expected-note {{local variable '__range1' aliases the storage of parameter 'c'}}
    return x;                 // expected-note {{returned here}}
  }
  return Global;
}

View ContainerMyObjReturnView(Container<MyObj> c) {
  for (const MyObj& x : c) {  // expected-warning {{stack memory associated with parameter 'c' is returned}} \
                              // expected-note {{local variable '__range1' aliases the storage of parameter 'c'}}
    return x;                 // expected-note {{returned here}}
  }
  for (View x : c) {  // expected-warning {{stack memory associated with parameter 'c' is returned}} \
                      // expected-note {{local variable '__range1' aliases the storage of parameter 'c'}}
    return x;         // expected-note {{returned here}}
  }
  return Global;
}

View ContainerViewsOk(Container<View> c) {
  for (View x : c) {
    return x;
  }
  for (const View& x : c) {
    return x;
  }
  return Global;
}
} // namespace ViewsBeginEndIterators

namespace reference_type_decl_ref_expr {
struct S {
  S();
  ~S();
  const std::string& x() const [[clang::lifetimebound]];
};

const std::string& identity(const std::string& in [[clang::lifetimebound]]);
const S& identity(const S& in [[clang::lifetimebound]]);

void test_temporary() {
  const std::string& x = S().x(); // expected-warning {{temporary object does not live long enough}} expected-note {{temporary object is destroyed here}} \
                                  // expected-note {{result of call to 'x' aliases the storage of temporary object because the implicit object parameter is marked as lifetimebound}}
  use(x);  // expected-note {{later used here}}

  const std::string& y = identity(S().x()); // expected-warning {{temporary object does not live long enough}} expected-note {{temporary object is destroyed here}} \
                                            // expected-note {{result of call to 'x' aliases the storage of temporary object because the implicit object parameter is marked as lifetimebound}} \
                                            // expected-note {{result of call to 'identity' aliases the storage of temporary object because parameter 'in' is marked as lifetimebound}}
  use(y);  // expected-note {{later used here}}

  std::string_view z;
  {
    S s;
    const std::string& zz = s.x(); // expected-warning {{local variable 's' does not live long enough}} \
                                   // expected-note {{result of call to 'x' aliases the storage of local variable 's' because the implicit object parameter is marked as lifetimebound}}
    z = zz;                        // expected-note {{result of call to 'operator basic_string_view' aliases the storage of local variable 's'}}
  } // expected-note {{local variable 's' is destroyed here}}
  use(z);  // expected-note {{later used here}}
}

void test_lifetime_extension_ok() {
  const S& x = S();
  use(x);
  const S& y = identity(S()); // expected-warning {{temporary object does not live long enough}} expected-note {{temporary object is destroyed here}} \
                              // expected-note {{result of call to 'identity' aliases the storage of temporary object because parameter 'in' is marked as lifetimebound}}
  use(y);  // expected-note {{later used here}}
}

const std::string& test_return() {
  const std::string& x = S().x(); // expected-warning {{stack memory associated with temporary object is returned}} \
                                  // expected-note {{result of call to 'x' aliases the storage of temporary object because the implicit object parameter is marked as lifetimebound}}
  return x; // expected-note {{returned here}}
}
} // namespace reference_type_decl_ref_expr

namespace lifetime_extended_temporary {
std::string make();
std::vector<std::string> makeStrings();
struct Pair { std::string first; int second; };
Pair makePair();

void escapes_extending_scope() {
  std::string_view v;
  {
    const std::string &r = make(); // expected-warning {{temporary object does not live long enough}}
    v = r;                         // expected-note {{result of call to 'operator basic_string_view' aliases the storage of temporary object}}
  }                                // expected-note {{temporary object is destroyed here}}
  use(v);                          // expected-note {{later used here}}
}

void escapes_rvalue_ref() {
  std::string_view v;
  {
    std::string &&r = make(); // expected-warning {{temporary object does not live long enough}}
    v = r;                    // expected-note {{local variable 'r' aliases the storage of temporary object}}
  }                           // expected-note {{temporary object is destroyed here}}
  use(v);                     // expected-note {{later used here}}
}

void escapes_through_conditional(bool c) {
  std::string live;
  std::string_view v;
  {
    const auto &r =
        c ? live : static_cast<const std::string &>(make()); // expected-warning {{temporary object does not live long enough}}
    v = r;                                                   // expected-note {{result of call to 'operator basic_string_view' aliases the storage of temporary object}}
  }                                                          // expected-note {{temporary object is destroyed here}}
  use(v);                                                    // expected-note {{later used here}}
}

void escapes_two_extended_temporaries(bool c) {
  std::string_view v;
  {
    const auto &r = c ? static_cast<const std::string &>(make())  // expected-warning {{temporary object does not live long enough}}
                      : static_cast<const std::string &>(make()); // expected-warning {{temporary object does not live long enough}}
    v = r;                                                        // expected-note 2 {{result of call to 'operator basic_string_view' aliases the storage of temporary object}}
  }                                                               // expected-note 2 {{temporary object is destroyed here}}
  use(v);                                                         // expected-note 2 {{later used here}}
}

void escapes_across_iterations() {
  std::string_view v = "init";
  for (int i = 0; i < 3; ++i) {
    use(v);                        // expected-note {{later used here}}
    const std::string &r = make(); // expected-warning {{temporary object does not live long enough}}
    v = r;                         // expected-note {{result of call to 'operator basic_string_view' aliases the storage of temporary object}}
  }                                // expected-note {{temporary object is destroyed here}}
}

void escapes_nested_extension() {
  std::string_view v;
  {
    const Pair &p = Pair{make(), 0}; // expected-warning {{temporary object does not live long enough}}
    v = p.first;                     // expected-note {{result of call to 'operator basic_string_view' aliases the storage of temporary object}}
  }                                  // expected-note {{temporary object is destroyed here}}
  use(v);                            // expected-note {{later used here}}
}

std::string_view returned() {
  const std::string &r = make(); // expected-warning {{stack memory associated with temporary object is returned}}
  return r;                      // expected-note {{result of call to 'operator basic_string_view' aliases the storage of temporary object}} \
                                 // expected-note {{returned here}}
}

std::string_view returned_subobject() {
  const std::string &r = makePair().first; // expected-warning {{stack memory associated with temporary object is returned}}
  return r;                                // expected-note {{result of call to 'operator basic_string_view' aliases the storage of temporary object}} \
                                           // expected-note {{returned here}}
}

const int *returned_scalar() {
  const int &r = 42; // expected-warning {{stack memory associated with temporary object is returned}}
  return &r;         // expected-note {{returned here}}
}

void used_within_extending_scope(bool c) {
  const std::string &r = make();
  use(r);
  for (int i = 0; i < 3; ++i) {
    const std::string &s = c ? make() : make();
    std::string_view v = s;
    use(v);
  }
  const Pair &p = Pair{make(), 0};
  std::string_view first = p.first;
  use(first);
  const auto &[a, b] = makePair();
  std::string_view va = a;
  use(va);
  for (const std::string &s : makeStrings()) {
    std::string_view v = s;
    use(v);
  }
}

std::string_view static_extension() {
  static const std::string &r = make();
  return r;
}

thread_local const std::string &tl = make();
std::string_view thread_local_extension() { return tl; }
} // namespace lifetime_extended_temporary

namespace default_argument_temporary {
struct DerivedObj : MyObj {};
View view(const MyObj &obj [[clang::lifetimebound]] = MyObj());
View view_converted(const MyObj &obj [[clang::lifetimebound]] = 1);
View view_of_base(const MyObj &obj [[clang::lifetimebound]] = DerivedObj());
View view_cast(const MyObj &obj [[clang::lifetimebound]] = static_cast<const MyObj &>(MyObj()));
View view_by_value(View v [[clang::lifetimebound]] = MyObj());
View view_nested(View v [[clang::lifetimebound]] = view());
template <typename T> View view_t(const T &obj [[clang::lifetimebound]] = T());
struct S {
  View get(const MyObj &obj [[clang::lifetimebound]] = MyObj());
};
struct [[gsl::Pointer()]] DefaultedView {
  DefaultedView(const MyObj &obj [[clang::lifetimebound]] = MyObj());
};

void use_after_call() {
  View v;
  v = view(); // expected-warning {{temporary object does not live long enough}} \
              // expected-note {{temporary object is destroyed here}} \
              // expected-note {{result of call to 'view' aliases the storage of temporary object because parameter 'obj' is marked as lifetimebound}}
  use(v);     // expected-note {{later used here}}
}

void implicit_conversion() {
  View v;
  v = view_converted(); // expected-warning {{temporary object does not live long enough}} \
                        // expected-note {{temporary object is destroyed here}} \
                        // expected-note {{result of call to 'view_converted' aliases the storage of temporary object because parameter 'obj' is marked as lifetimebound}}
  use(v);               // expected-note {{later used here}}
}

void derived_to_base() {
  View v;
  v = view_of_base(); // expected-warning {{temporary object does not live long enough}} \
                      // expected-note {{temporary object is destroyed here}} \
                      // expected-note {{result of call to 'view_of_base' aliases the storage of temporary object because parameter 'obj' is marked as lifetimebound}}
  use(v);             // expected-note {{later used here}}
}

void explicit_cast() {
  View v;
  v = view_cast(); // expected-warning {{temporary object does not live long enough}} \
                   // expected-note {{temporary object is destroyed here}} \
                   // expected-note {{result of call to 'view_cast' aliases the storage of temporary object because parameter 'obj' is marked as lifetimebound}}
  use(v);          // expected-note {{later used here}}
}

void each_call_reported() {
  View a, b;
  a = view(); // expected-warning {{temporary object does not live long enough}} \
              // expected-note {{temporary object is destroyed here}} \
              // expected-note {{result of call to 'view' aliases the storage of temporary object because parameter 'obj' is marked as lifetimebound}}
  b = view(); // expected-warning {{temporary object does not live long enough}} \
              // expected-note {{temporary object is destroyed here}} \
              // expected-note {{result of call to 'view' aliases the storage of temporary object because parameter 'obj' is marked as lifetimebound}}
  use(a, b);  // expected-note 2 {{later used here}}
}

void in_loop() {
  View v;
  for (int i = 0; i < 2; ++i) {
    v = view(); // expected-warning {{temporary object does not live long enough}} \
                // expected-note {{temporary object is destroyed here}} \
                // expected-note {{result of call to 'view' aliases the storage of temporary object because parameter 'obj' is marked as lifetimebound}}
    use(v);     // expected-note {{later used here}}
  }
}

void member_call(S &s) {
  View v;
  v = s.get(); // expected-warning {{temporary object does not live long enough}} \
               // expected-note {{temporary object is destroyed here}} \
               // expected-note {{result of call to 'get' aliases the storage of temporary object because parameter 'obj' is marked as lifetimebound}}
  use(v);      // expected-note {{later used here}}
}

void constructor() {
  DefaultedView v; // expected-warning {{temporary object does not live long enough}} \
                   // expected-note {{temporary object is destroyed here}}
  use(v);          // expected-note {{later used here}}
}

void template_default() {
  View v;
  v = view_t<MyObj>(); // expected-warning {{temporary object does not live long enough}} \
                       // expected-note {{temporary object is destroyed here}} \
                       // expected-note {{result of call to 'view_t<MyObj>' aliases the storage of temporary object because parameter 'obj' is marked as lifetimebound}}
  use(v);              // expected-note {{later used here}}
}

View returned() {
  return view(); // expected-warning {{stack memory associated with temporary object is returned}} \
                 // expected-note {{returned here}}
}

void used_within_full_expression() {
  use(view());
  for (int i = 0; i < 2; ++i)
    use(view());
  MyObj obj;
  View v = view(obj);
  use(v);
}

void not_yet_modeled() {
  View v;
  // FIXME: These dangle, but the temporary is nested inside the default argument.
  v = view_by_value();
  use(v);
  v = view_nested();
  use(v);
}
} // namespace default_argument_temporary

namespace field_access {

struct S {
  std::string s;
  std::string_view sv;
};

void uaf() {
  std::string_view view;
  {
    S str;
    S* p = &str;  // expected-warning {{local variable 'str' does not live long enough}}
    view = p->s;  // expected-note {{local variable 'p' aliases the storage of local variable 'str'}} \
                  // expected-note {{result of call to 'operator basic_string_view' aliases the storage of local variable 'str' because the implicit object parameter is inferred as lifetimebound}}
  } // expected-note {{local variable 'str' is destroyed here}}
  use(view);   // expected-note {{later used here}}
}

void not_uaf() {
  std::string_view view;
  {
    S str;
    S* p = &str;
    view = p->sv;
  }
  use(view);
}

union U {
  std::string s;
  std::string_view sv;
  ~U() {}
};

void uaf_union() {
  std::string_view view;
  {
    U u = U{"hello"};
    U* up = &u;   // expected-warning {{local variable 'u' does not live long enough}}
    view = up->s; // expected-note {{local variable 'up' aliases the storage of local variable 'u'}} \
                  // expected-note {{result of call to 'operator basic_string_view' aliases the storage of local variable 'u' because the implicit object parameter is inferred as lifetimebound}}
  } // expected-note {{local variable 'u' is destroyed here}}
  use(view);   // expected-note {{later used here}}
}

struct AnonymousUnion {
union {
  int x;
  float y;
};
};

void uaf_anonymous_union() {
  int* ip;
  {
    AnonymousUnion au;
    AnonymousUnion* up = &au;  // expected-warning {{local variable 'au' does not live long enough}}
    ip = &up->x;               // expected-note {{local variable 'up' aliases the storage of local variable 'au'}}
  } // expected-note {{local variable 'au' is destroyed here}}
  use(ip);   // expected-note {{later used here}}
}

struct RefMember {
  std::string& str_ref;
  std::string* str_ptr;
  std::string str;
  std::string_view view;
  std::string_view& view_ref;
  RefMember();
  ~RefMember();
};

std::string_view refMemberReturnView1(RefMember a) { return a.str_ref; }
std::string_view refMemberReturnView2(RefMember a) { return *a.str_ptr; }
std::string_view refMemberReturnView3(RefMember a) { return a.str; } // expected-warning {{stack memory associated with parameter 'a' is returned}} expected-note {{returned here}} \
                                                                     // expected-note {{result of call to 'operator basic_string_view' aliases the storage of parameter 'a' because the implicit object parameter is inferred as lifetimebound}}
std::string& refMemberReturnRef1(RefMember a) { return a.str_ref; }
std::string& refMemberReturnRef2(RefMember a) { return *a.str_ptr; }
std::string& refMemberReturnRef3(RefMember a) { return a.str; } // expected-warning {{stack memory associated with parameter 'a' is returned}} expected-note {{returned here}}
std::string_view refViewMemberReturnView1(RefMember a) { return a.view; }
std::string_view& refViewMemberReturnView2(RefMember a) { return a.view; } // expected-warning {{stack memory associated with parameter 'a' is returned}} expected-note {{returned here}}
std::string_view refViewMemberReturnRefView1(RefMember a) { return a.view_ref; }
std::string_view& refViewMemberReturnRefView2(RefMember a) { return a.view_ref; }
} // namespace field_access

namespace pointer_to_member {
struct S { int x; void f() const; };

// `&(obj.*pm)` borrows the object, like `&obj.field`.
void via_dot_star() {
  const int *p;
  {
    S s{5};
    int S::*pm = &S::x;
    p = &(s.*pm); // expected-warning {{local variable 's' does not live long enough}}
  }               // expected-note {{local variable 's' is destroyed here}}
  use(*p);        // expected-note {{later used here}}
}

void via_arrow_star() {
  const int *p;
  {
    S s{5};
    int S::*pm = &S::x;
    S *sp = &s;     // expected-warning {{local variable 's' does not live long enough}}
    p = &(sp->*pm); // expected-note {{local variable 'sp' aliases the storage of local variable 's'}}
  }                 // expected-note {{local variable 's' is destroyed here}}
  use(*p);          // expected-note {{later used here}}
}

// Negative: a long-lived object borrowed through `.*` stays silent.
void via_dot_star_ok() {
  static S s{5};
  int S::*pm = &S::x;
  const int *p = &(s.*pm);
  use(*p);  // no-warning
}

// A pointer/view member makes `obj.*pm` an origin one level deeper than the
// object; flowing only the outer (storage) level still ties the borrow to the
// object, so a dangle is caught.
struct V { std::string_view view; };
void via_dot_star_view_member() {
  std::string_view *p;
  {
    V v;
    std::string_view V::*pm = &V::view;
    p = &(v.*pm); // expected-warning {{local variable 'v' does not live long enough}}
  }               // expected-note {{local variable 'v' is destroyed here}}
  use(*p);        // expected-note {{later used here}}
}

// A pointer-to-member-function result is only callable (not storable), so it
// carries no borrow -- but calling one on a dangling object is still caught.
void via_member_function_ptr() {
  void (S::*pmf)() const = &S::f;
  S *sp;
  {
    S s;
    sp = &s; // expected-warning {{local variable 's' does not live long enough}}
  }          // expected-note {{local variable 's' is destroyed here}}
  (sp->*pmf)(); // expected-note {{later used here}}
}
} // namespace pointer_to_member

namespace attr_on_template_params {
struct MyObj {
  ~MyObj();
};

template <typename T>
struct MemberFuncsTpl {
  ~MemberFuncsTpl();
  // Template Version A: Attribute on declaration only
  const T* memberA(const T& x [[clang::lifetimebound]]);
  // Template Version B: Attribute on definition only
  const T* memberB(const T& x);
  // Template Version C: Attribute on BOTH declaration and definition
  const T* memberC(const T& x [[clang::lifetimebound]]);
};

template <typename T>
const T* MemberFuncsTpl<T>::memberA(const T& x) {
    return &x;
}
template <typename T>
const T* MemberFuncsTpl<T>::memberB(const T& x [[clang::lifetimebound]]) {
    return &x;
}
template <typename T>
const T* MemberFuncsTpl<T>::memberC(const T& x [[clang::lifetimebound]]) {
    return &x;
}

void test() {
  MemberFuncsTpl<MyObj> mtf;
  const MyObj* pTMA = mtf.memberA(MyObj()); // expected-warning {{temporary object does not live long enough}} // expected-note {{temporary object is destroyed here}} \
                                            // expected-note {{result of call to 'memberA' aliases the storage of temporary object because parameter 'x' is marked as lifetimebound}}
  const MyObj* pTMB = mtf.memberB(MyObj()); // tu-warning {{temporary object does not live long enough}} // tu-note {{temporary object is destroyed here}} \
                                            // tu-note {{result of call to 'memberB' aliases the storage of temporary object because parameter 'x' is inferred as lifetimebound}}
  const MyObj* pTMC = mtf.memberC(MyObj()); // expected-warning {{temporary object does not live long enough}} // expected-note {{temporary object is destroyed here}} \
                                            // expected-note {{result of call to 'memberC' aliases the storage of temporary object because parameter 'x' is marked as lifetimebound}}
  use(pTMA);  // expected-note {{later used here}}
  use(pTMB);  // tu-note {{later used here}}
  use(pTMC);  // expected-note {{later used here}}
}

} // namespace attr_on_template_params

namespace non_trivial_views {
struct [[gsl::Pointer]] View {
    View(const std::string&);
    ~View(); // Forces a CXXBindTemporaryExpr.
};

View test1(std::string a) {
  // Make sure we handle CXXBindTemporaryExpr of view types.
  return View(a); // expected-warning {{stack memory associated with parameter 'a' is returned}} expected-note {{returned here}}
}

View test2(std::string a) {
  View b = View(a); // expected-warning {{stack memory associated with parameter 'a' is returned}}
  return b;         // expected-note {{returned here}}
}

View test3(std::string a) {
  const View& b = View(a);  // expected-warning {{stack memory associated with parameter 'a' is returned}}
  return b;                 // expected-note {{returned here}}
}
} // namespace non_trivial_views

namespace OwnerArrowOperator {
void test_optional_arrow() {
  const char* p;
  {
    std::optional<std::string> opt;
    p = opt->data();  // expected-warning {{local variable 'opt' does not live long enough}} \
                      // expected-note {{result of call to 'operator->' aliases the storage of local variable 'opt' because the implicit object parameter is inferred as lifetimebound}} \
                      // expected-note {{result of call to 'data' aliases the storage of local variable 'opt' because the implicit object parameter is inferred as lifetimebound}}
  }                   // expected-note {{local variable 'opt' is destroyed here}}
  use(*p);            // expected-note {{later used here}}
}

void test_optional_arrow_lifetimebound() {
  View v;
  {
    std::optional<MyObj> opt;
    v = opt->getView();  // expected-warning {{local variable 'opt' does not live long enough}} \
                         // expected-note {{result of call to 'operator->' aliases the storage of local variable 'opt' because the implicit object parameter is inferred as lifetimebound}} \
                         // expected-note {{result of call to 'getView' aliases the storage of local variable 'opt' because the implicit object parameter is marked as lifetimebound}}
  }                      // expected-note {{local variable 'opt' is destroyed here}}
  v.use();               // expected-note {{later used here}}
}

void test_unique_ptr_arrow() {
  const char* p;
  {
    std::unique_ptr<std::string> up;
    p = up->data();  // expected-warning {{local variable 'up' does not live long enough}} \
                     // expected-note {{result of call to 'operator->' aliases the storage of local variable 'up' because the implicit object parameter is inferred as lifetimebound}} \
                     // expected-note {{result of call to 'data' aliases the storage of local variable 'up' because the implicit object parameter is inferred as lifetimebound}}
  }                  // expected-note {{local variable 'up' is destroyed here}}
  use(*p);           // expected-note {{later used here}}
}

void test_optional_view_arrow() {
    const char* p;
    {
        std::optional<std::string_view> opt;
        p = opt->data();
    }
    use(*p);
}
} // namespace OwnerArrowOperator

namespace lambda_captures {
auto return_ref_capture() {
  int local = 1;
  auto lambda = [&local]() { return local; }; // expected-warning {{stack memory associated with local variable 'local' is returned}}
  return lambda;                              // expected-note {{returned here}}
}

void safe_ref_capture() {
  int local = 1;
  auto lambda = [&local]() { return local; };
  lambda();
}

auto capture_int_by_value() {
  int x = 1;
  auto lambda = [x]() { return x; };
  return lambda;
}

auto capture_view_by_value() {
  MyObj obj;
  View v(obj);                       // expected-warning {{stack memory associated with local variable 'obj' is returned}}
  auto lambda = [v]() { return v; }; // expected-note {{local variable 'v' aliases the storage of local variable 'obj'}}
  return lambda; // expected-note {{returned here}}
}

void capture_view_by_value_safe() {
  MyObj obj;
  View v(obj);
  auto lambda = [v]() { return v; };
  lambda();
}

auto capture_pointer_by_ref() {
  MyObj obj;
  MyObj* p = &obj;
  auto lambda = [&p]() { return p; }; // expected-warning {{stack memory associated with local variable 'p' is returned}}
  return lambda;                      // expected-note {{returned here}}
}

auto capture_multiple() {
  int a, b;
  auto lambda = [
    &a,  // expected-warning {{stack memory associated with local variable 'a' is returned}}
    &b   // expected-warning {{stack memory associated with local variable 'b' is returned}}
  ]() { return a + b; };
  return lambda; // expected-note 2 {{returned here}}
}

auto capture_raw_pointer_by_value() {
  int x;
  int* p = &x;                       // expected-warning {{stack memory associated with local variable 'x' is returned}}
  auto lambda = [p]() { return p; }; // expected-note {{local variable 'p' aliases the storage of local variable 'x'}}
  return lambda; // expected-note {{returned here}}
}

auto capture_raw_pointer_init_capture() {
  int x;
  int* p = &x;                           // expected-warning {{stack memory associated with local variable 'x' is returned}}
  auto lambda = [q = p]() { return q; }; // expected-note {{local variable 'p' aliases the storage of local variable 'x'}}
  return lambda; // expected-note {{returned here}}
}

auto capture_view_init_capture() {
  MyObj obj;
  View v(obj);                           // expected-warning {{stack memory associated with local variable 'obj' is returned}}
  auto lambda = [w = v]() { return w; }; // expected-note {{local variable 'v' aliases the storage of local variable 'obj'}}
  return lambda; // expected-note {{returned here}}
}

auto capture_lambda() {
  int x;
  auto inner = [&x]() { return x; };          // expected-warning {{stack memory associated with local variable 'x' is returned}}
  auto outer = [inner]() { return inner(); }; // expected-note {{local variable 'inner' aliases the storage of local variable 'x'}}
  return outer; // expected-note {{returned here}}
}

auto return_copied_lambda() {
  int local = 1;
  auto lambda = [&local]() { return local; }; // expected-warning {{stack memory associated with local variable 'local' is returned}}
  auto lambda_copy = lambda; // expected-note {{local variable 'lambda' aliases the storage of local variable 'local'}}
  return lambda_copy; // expected-note {{returned here}}
}

auto implicit_ref_capture() {
  int local = 1;
  auto lambda = [&]() { return local; }; // expected-warning {{stack memory associated with local variable 'local' is returned}}
  return lambda;                         // expected-note {{returned here}}
}

// TODO: Include the name of the variable in the diagnostic to improve
// clarity, especially for implicit lambda captures where multiple warnings
// can point to the same source location.
auto implicit_ref_capture_multiple() {
  int local = 1, local2 = 2;
  auto lambda = [&]() { return local + local2; }; // expected-warning {{stack memory associated with local variable 'local2' is returned}} expected-warning {{stack memory associated with local variable 'local' is returned}}
  return lambda;                                  // expected-note 2 {{returned here}}
}

auto implicit_value_capture() {
  MyObj obj;
  View v(obj);                       // expected-warning {{stack memory associated with local variable 'obj' is returned}}
  auto lambda = [=]() { return v; }; // expected-note {{local variable 'v' aliases the storage of local variable 'obj'}}
  return lambda; // expected-note {{returned here}}
}

auto* pointer_to_lambda_outlives() {
  auto lambda = []() { return 42; };
  return &lambda; // expected-warning {{stack memory associated with local variable 'lambda' is returned}} \
                  // expected-note {{returned here}}
}

auto capture_static() {
  static int local = 1;
  // Only automatic storage duration variables may be captured.
  // Variables with static storage duration behave like globals and are directly accessible.
  // The below lambdas should not capture `local`.
  auto lambda = [&]() { return local; };
  auto lambda2 = []() { return local; };
  lambda2();
  return lambda;
}

auto capture_static_address_by_value() {
  static int local = 1;
  int* p = &local;
  auto lambda = [p]() { return p; };
  return lambda;
}

auto capture_static_address_by_ref() {
  static int local = 1;
  int* p = &local;
  auto lambda = [&p]() { return p; }; // expected-warning {{stack memory associated with local variable 'p' is returned}}
  return lambda;                      // expected-note {{returned here}}
}

auto capture_multilevel_pointer() {
  int x;
  int *p = &x;                                     // expected-warning {{stack memory associated with local variable 'x' is returned}}
  int **q = &p;                                    // expected-warning {{stack memory associated with local variable 'p' is returned}}
  int ***r = &q;                                   // expected-warning {{stack memory associated with local variable 'q' is returned}}
  auto lambda = [=]() { return *p + **q + ***r; }; // expected-note {{local variable 'p' aliases the storage of local variable 'x'}} \
                                                   // expected-note {{local variable 'r' aliases the storage of local variable 'q'}} \
                                                   // expected-note {{local variable 'q' aliases the storage of local variable 'p'}}
  return lambda; // expected-note 3 {{returned here}}
}
} // namespace lambda_captures

namespace global_init_lambda {
// A lambda defined in a global-storage variable initializer is reached by the
// call graph, so TU-end analysis (not just per-function mode) sees a stack
// address escaping to a global.
int *leaked = nullptr; // expected-note 3 {{this global dangles}}

int escaping = [] {
  int local = 0;
  leaked = &local; // expected-warning {{stack memory associated with local variable 'local' escapes to the global variable 'leaked' which will dangle}}
  return 1;
}();

// A lambda nested inside another global-init lambda is reached too.
int nested = [] {
  auto inner = [] {
    int local = 0;
    leaked = &local; // expected-warning {{stack memory associated with local variable 'local' escapes to the global variable 'leaked' which will dangle}}
    return 0;
  };
  return inner();
}();

// A static data member initializer is reached the same way.
struct S {
  static inline int member = [] {
    int local = 0;
    leaked = &local; // expected-warning {{stack memory associated with local variable 'local' escapes to the global variable 'leaked' which will dangle}}
    return 1;
  }();
};

// A clean lambda introduces no false positive.
int ok = [] {
  int local = 42;
  return local;
}();
} // namespace global_init_lambda

namespace LoopLocalPointers {

void conditional_assignment_in_loop() {
  for (int i = 0; i < 10; ++i) {
    MyObj obj;
    MyObj* view;
    if (i > 5) {
      view = &obj;
    }
    use(*view);
  }
}

void unconditional_assignment_in_loop() {
  for (int i = 0; i < 10; ++i) {
    MyObj obj;
    MyObj* view = &obj;
    use(*view);
  }
}

// FIXME: False positive. Requires modeling flow-sensitive aliased origins
// to properly expire pp's inner origin when p's lifetime ends.
void multi_level_pointer_in_loop() {
  for (int i = 0; i < 10; ++i) {
    MyObj obj;
    MyObj* p;
    MyObj** pp;
    if (i > 5) {
      p = &obj; // expected-warning {{local variable 'obj' does not live long enough}}
      pp = &p;
    }
    use(**pp);  // expected-note {{later used here}}
  }             // expected-note {{local variable 'obj' is destroyed here}}
}

void outer_pointer_outlives_inner_pointee() {
  MyObj safe;
  MyObj* view = &safe;
  for (int i = 0; i < 10; ++i) {
    MyObj obj;
    view = &obj;     // expected-warning {{local variable 'obj' does not live long enough}}
  }                  // expected-note {{local variable 'obj' is destroyed here}}
  use(*view);        // expected-note {{later used here}}
}

} // namespace LoopLocalPointers

namespace array {

void element_use_after_scope() {
  int* p;
  {
    int a[10]{};
    p = &a[2]; // expected-warning {{local variable 'a' does not live long enough}}
  }            // expected-note {{local variable 'a' is destroyed here}}
  use(*p);     // expected-note {{later used here}}
}

int* element_use_after_return() {
  int a[10]{};
  int* p = &a[0]; // expected-warning {{stack memory associated with local variable 'a' is returned}}
  return p;       // expected-note {{returned here}}
}

void element_use_same_scope() {
  int a[10]{};
  int* p = &a[0];
  use(*p);
}

void element_reassigned_safe() {
  int safe[10]{};
  int* p;
  {
    int a[10]{};
    p = &a[0];
  }
  p = &safe[0]; // Rescued.
  use(*p);
}

void multidimensional_use_after_scope() {
  int* p;
  {
    int a[3][4]{};
    p = &a[1][2]; // expected-warning {{local variable 'a' does not live long enough}}
  }               // expected-note {{local variable 'a' is destroyed here}}
  use(*p);        // expected-note {{later used here}}
}

void member_array_element_use_after_scope() {
  struct S {
    int arr[10];
    int b;
  };
  int* p;
  {
    S s;
    p = &s.arr[0]; // expected-warning {{local variable 's' does not live long enough}}
  }                // expected-note {{local variable 's' is destroyed here}}
  use(*p);         // expected-note {{later used here}}
}

void array_of_pointers_use_after_scope() {
  int** p;
  {
    int* a[10]{};
    p = a;  // expected-warning {{local variable 'a' does not live long enough}}
  }         // expected-note {{local variable 'a' is destroyed here}}
  use(*p);  // expected-note {{later used here}}
}

void reversed_subscript_use_after_scope() {
  int* p;
  {
    int a[10]{};
    p = &(0[a]); // expected-warning {{local variable 'a' does not live long enough}}
  }              // expected-note {{local variable 'a' is destroyed here}}
  use(*p);       // expected-note {{later used here}}
}

int* return_decayed_array() {
  int a[10]{};
  int *p = a; // expected-warning {{stack memory associated with local variable 'a' is returned}}
  return p;   // expected-note {{returned here}}
}

int* param_array_element(int a[], int n) {
  return &a[n];
}

int* static_array() {
  static int a[10]{};
  return &a[1];
}

void pointer_arithmetic_use_after_scope() {
  int* p;
  int* p2;
  int* p3;
  {
    int a[10]{};
    p = a + 5;  // expected-warning {{local variable 'a' does not live long enough}}
    p2 = a - 5; // expected-warning {{local variable 'a' does not live long enough}}
    p3 = 5 + a; // expected-warning {{local variable 'a' does not live long enough}}
  }             // expected-note 3 {{local variable 'a' is destroyed here}}
  use(*p);      // expected-note {{later used here}}
  use(*p2);     // expected-note {{later used here}}
  use(*p3);     // expected-note {{later used here}}
}

// FIXME: Copying a pointer value out of an array element is not tracked.
void copy_pointer_from_array_use_after_scope() {
  int* q;
  {
    int x = 0;
    int* arr[10] = {&x};
    q = arr[0];
  }
  use(*q);  // Should warn.
}

// FIXME: A pointer inside an array becoming dangling is not detected.
void pointer_in_array_use_after_scope() {
  int* arr[10];
  {
    int x = 0;
    arr[0] = &x;
  }
  use(*arr[0]);  // Should warn.
}

} // namespace array

namespace static_call_operator {
// https://github.com/llvm/llvm-project/issues/187426

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc++23-extensions"

struct S {
  static S operator()(int, int&&);
  static S& operator()(std::string&&,
                       const int& a [[clang::lifetimebound]],
                       const int& b [[clang::lifetimebound]]);
};

void indexing_with_static_operator() {
  S()(1, 2);
  S& x = S()("1", // expected-note {{result of call to 'operator()' aliases the storage of temporary object because parameter 'a' is marked as lifetimebound}} \
             // expected-note {{result of call to 'operator()' aliases the storage of temporary object because parameter 'b' is marked as lifetimebound}}
             2,   // expected-warning {{temporary object does not live long enough}}
             3);  // expected-warning {{temporary object does not live long enough}} expected-note 2 {{temporary object is destroyed here}}

  use(x);  // expected-note 2 {{later used here}}

}

struct Table {
  static const int &operator[](const int &key [[clang::lifetimebound]]);
};

const int &returned_from_static_subscript(const Table &table) {
  int key = 1;
  return table[key]; // expected-warning {{stack memory associated with local variable 'key' is returned}} \
                     // expected-note {{returned here}}
}

void dangling_from_static_subscript(const Table &table) {
  const int *p;
  {
    int key = 1;
    p = &table[key]; // expected-warning {{local variable 'key' does not live long enough}} \
                     // expected-note {{result of call to 'operator[]' aliases the storage of local variable 'key' because parameter 'key' is marked as lifetimebound}}
  }                  // expected-note {{local variable 'key' is destroyed here}}
  use(*p);           // expected-note {{later used here}}
}
#pragma clang diagnostic pop
} // namespace static_call_operator

namespace track_origins_for_lifetimebound_record_type {


struct S {
  S();
  S(const std::string &s [[clang::lifetimebound]]);

  S return_self_after_registration() const;
  std::string_view getData() const [[clang::lifetimebound]];
};

S getS(const std::string &s [[clang::lifetimebound]]);

void from_free_function() {
  S s = getS(std::string("temp")); // expected-warning {{temporary object does not live long enough}} \
                                   // expected-note {{temporary object is destroyed here}} \
                                   // expected-note {{result of call to 'getS' aliases the storage of temporary object because parameter 's' is marked as lifetimebound}}
  use(s);                          // expected-note {{later used here}}
}

void from_constructor() {
  S s(std::string("temp")); // expected-warning {{temporary object does not live long enough}} \
                            // expected-note {{temporary object is destroyed here}}
  use(s);                   // expected-note {{later used here}}
}

struct Factory {
  S make(const std::string &s [[clang::lifetimebound]]);
  static S create(const std::string &s [[clang::lifetimebound]]);
  S makeThis() const [[clang::lifetimebound]];
};

void from_method() {
  Factory f;
  S s = f.make(std::string("temp")); // expected-warning {{temporary object does not live long enough}} \
                                     // expected-note {{temporary object is destroyed here}} \
                                     // expected-note {{result of call to 'make' aliases the storage of temporary object because parameter 's' is marked as lifetimebound}}
  use(s);                            // expected-note {{later used here}}
}

void from_static_method() {
  S s = Factory::create(std::string("temp")); // expected-warning {{temporary object does not live long enough}} \
                                              // expected-note {{temporary object is destroyed here}} \
                                              // expected-note {{result of call to 'create' aliases the storage of temporary object because parameter 's' is marked as lifetimebound}}
  use(s);                                     // expected-note {{later used here}}
}

void from_lifetimebound_this_method() {
  S value;
  {
    Factory f;
    value = f.makeThis(); // expected-warning {{local variable 'f' does not live long enough}} \
                          // expected-note {{result of call to 'makeThis' aliases the storage of local variable 'f' because the implicit object parameter is marked as lifetimebound}}
  }                       // expected-note {{local variable 'f' is destroyed here}}
  use(value);             // expected-note {{later used here}}
}

void across_scope() {
  S s{};
  {
    std::string str{"abc"};
    s = getS(str); // expected-warning {{local variable 'str' does not live long enough}} \
                   // expected-note {{result of call to 'getS' aliases the storage of local variable 'str' because parameter 's' is marked as lifetimebound}}
  }                // expected-note {{local variable 'str' is destroyed here}}
  use(s);          // expected-note {{later used here}}
}

void same_scope() {
  std::string str{"abc"};
  S s = getS(str);
  use(s);
}

S copy_propagation() {
  std::string str{"abc"};
  S a = getS(str); // expected-warning {{stack memory associated with local variable 'str' is returned}} \
                   // expected-note {{result of call to 'getS' aliases the storage of local variable 'str' because parameter 's' is marked as lifetimebound}}
  S b = a; // expected-note {{local variable 'a' aliases the storage of local variable 'str'}}
  return b; // expected-note {{returned here}}
}

void assignment_propagation() {
  S a, b;
  {
    std::string str{"abc"};
    a = getS(str); // expected-warning {{local variable 'str' does not live long enough}} \
                   // expected-note {{result of call to 'getS' aliases the storage of local variable 'str' because parameter 's' is marked as lifetimebound}}
    b = a;         // expected-note {{local variable 'a' aliases the storage of local variable 'str'}}
  }                // expected-note {{local variable 'str' is destroyed here}}
  use(b);          // expected-note {{later used here}}
}

void chained_defaulted_assignment_propagation() {
  S b, c;
  {
    std::string str{"abc"};
    S a = getS(str); // expected-warning {{local variable 'str' does not live long enough}} \
                     // expected-note {{result of call to 'getS' aliases the storage of local variable 'str' because parameter 's' is marked as lifetimebound}}
    c = b = a;       // expected-note {{local variable 'a' aliases the storage of local variable 'str'}} \
                     // expected-note {{result of call to 'operator=' aliases the storage of local variable 'str'}}
  }                  // expected-note {{local variable 'str' is destroyed here}}
  use(c);            // expected-note {{later used here}}
}

S getSNoAnnotation(const std::string &s);

void no_annotation() {
  S s = getSNoAnnotation(std::string("temp"));
  use(s);
}

void mix_annotated_and_not() {
  S s1 = getS(std::string("temp")); // expected-warning {{temporary object does not live long enough}} \
                                    // expected-note {{temporary object is destroyed here}} \
                                    // expected-note {{result of call to 'getS' aliases the storage of temporary object because parameter 's' is marked as lifetimebound}}
  S s2 = getSNoAnnotation(std::string("temp"));
  use(s1); // expected-note {{later used here}}
  use(s2);
}

S getS2(const std::string &a [[clang::lifetimebound]], const std::string &b [[clang::lifetimebound]]);

S multiple_lifetimebound_params() {
  std::string str{"abc"};
  S s = getS2(str, std::string("temp")); // expected-warning {{stack memory associated with local variable 'str' is returned}} \
                                         // expected-note {{result of call to 'getS2' aliases the storage of local variable 'str' because parameter 'a' is marked as lifetimebound}} \
                                         // expected-note {{result of call to 'getS2' aliases the storage of temporary object because parameter 'b' is marked as lifetimebound}} \
                                         // expected-warning {{stack memory associated with temporary object is returned}}
  return s;                              // expected-note 2 {{returned here}}
}

// TODO: Diagnose [[clang::lifetimebound]] on functions whose return value
// cannot refer to any object (e.g., returning int or enum).
int getInt(const std::string &s [[clang::lifetimebound]]);

void primitive_return() {
  int i = getInt(std::string("temp"));
  use(i);
}

template <class T>
T make(const std::string &s [[clang::lifetimebound]]);

void from_template_instantiation() {
  S s = make<S>(std::string("temp")); // expected-warning {{temporary object does not live long enough}} \
                                      // expected-note {{temporary object is destroyed here}} \
                                      // expected-note {{result of call to 'make<track_origins_for_lifetimebound_record_type::S>' aliases the storage of temporary object because parameter 's' is marked as lifetimebound}}
  use(s);                             // expected-note {{later used here}}
}

struct FieldInitFromLifetimebound {
  S value; // expected-note {{this field dangles}}
  FieldInitFromLifetimebound() : value(getS(std::string("temp"))) {} // expected-warning {{stack memory associated with temporary object escapes to the field 'value' which will dangle}} \
                                                                     // expected-note {{result of call to 'getS' aliases the storage of temporary object}}
};

S S::return_self_after_registration() const {
  std::string s{"abc"};
  getS(s);
  return *this;
}

struct SWithUserDefinedCopyLikeOps {
  SWithUserDefinedCopyLikeOps();
  SWithUserDefinedCopyLikeOps(const std::string &s [[clang::lifetimebound]]) : owned(s), data(s) {}

  SWithUserDefinedCopyLikeOps(const SWithUserDefinedCopyLikeOps &other) : owned("copy"), data(owned) {}

  SWithUserDefinedCopyLikeOps &operator=(const SWithUserDefinedCopyLikeOps &) {
    owned = "copy";
    data = owned;
    return *this;
  }

  std::string owned;
  std::string_view data;
};

SWithUserDefinedCopyLikeOps getSWithUserDefinedCopyLikeOps(const std::string &s [[clang::lifetimebound]]);

SWithUserDefinedCopyLikeOps user_defined_copy_ctor_should_not_assume_origin_propagation() {
  std::string str{"abc"};
  SWithUserDefinedCopyLikeOps s = getSWithUserDefinedCopyLikeOps(str);
  SWithUserDefinedCopyLikeOps copy = s; // Copy is rescued by user-defined copy constructor, so should not warn.
  return copy;
}

void user_defined_assignment_should_not_assume_origin_propagation() {
  SWithUserDefinedCopyLikeOps dst;
  {
    std::string str{"abc"};
    SWithUserDefinedCopyLikeOps src = getSWithUserDefinedCopyLikeOps(str);
    dst = src;
  }
  use(dst);
}

void user_defined_explicit_assignment_should_not_assume_origin_propagation() {
  SWithUserDefinedCopyLikeOps dst;
  {
    std::string str{"abc"};
    SWithUserDefinedCopyLikeOps src = getSWithUserDefinedCopyLikeOps(str);
    dst.operator=(src);
  }
  use(dst);
}

const S &getRef(const std::string &s [[clang::lifetimebound]]);

S from_ref() {
  std::string str{"abc"};
  S s = getRef(str);
  return s;
}

using SAlias = S;
SAlias getSAlias(const std::string &s [[clang::lifetimebound]]);

void from_typedef_return() {
  SAlias s = getSAlias(std::string("temp")); // expected-warning {{temporary object does not live long enough}} \
                                             // expected-note {{temporary object is destroyed here}} \
                                             // expected-note {{result of call to 'getSAlias' aliases the storage of temporary object because parameter 's' is marked as lifetimebound}}
  use(s);                                    // expected-note {{later used here}}
}

struct SWithOriginPropagatingCopy {
  SWithOriginPropagatingCopy();
  SWithOriginPropagatingCopy(const std::string &s [[clang::lifetimebound]]) : data(s) {}
  SWithOriginPropagatingCopy(const SWithOriginPropagatingCopy &other) : data(other.data) {}
  std::string_view data;
};

SWithOriginPropagatingCopy getSWithOriginPropagatingCopy(const std::string &s [[clang::lifetimebound]]);

// FIXME: False negative. User-defined copy ctor may propagate origins.
SWithOriginPropagatingCopy user_defined_copy_with_origin_propagation() {
  std::string str{"abc"};
  SWithOriginPropagatingCopy s = getSWithOriginPropagatingCopy(str);
  SWithOriginPropagatingCopy copy = s;
  return copy; // Should warn.
}

struct DefaultedOuter {
  DefaultedOuter();
  DefaultedOuter(const std::string &s [[clang::lifetimebound]]) : inner(s) {}
  SWithUserDefinedCopyLikeOps inner;
};

DefaultedOuter getDefaultedOuter(const std::string &s [[clang::lifetimebound]]);

// The defaulted outer copy ctor propagates origins even though the inner
// user-defined copy ctor may break the borrow. This is intentional: this
// pattern does not fit the ownership model this analysis supports.
DefaultedOuter nested_defaulted_outer_with_user_defined_inner() {
  std::string str{"abc"};
  DefaultedOuter o = getDefaultedOuter(str); // expected-warning {{stack memory associated with local variable 'str' is returned}} \
                                             // expected-note {{result of call to 'getDefaultedOuter' aliases the storage of local variable 'str' because parameter 's' is marked as lifetimebound}}
  DefaultedOuter copy = o; // expected-note {{local variable 'o' aliases the storage of local variable 'str'}}
  return copy; // expected-note {{returned here}}
}

std::string_view getSV(S s [[clang::lifetimebound]]);

// FIXME: False negative. Non-pointer/ref/gsl::Pointer parameter types marked
// [[clang::lifetimebound]] are not registered for origin tracking.
void dangling_view_from_non_pointer_param() {
  std::string_view sv;
  {
    S s;
    sv = getSV(s);
  }
  use(sv); // Should warn.
}

MyObj getMyObj(const MyObj &obj [[clang::lifetimebound]]);

void gsl_owner_return() {
  MyObj obj;
  View v = obj;
  getMyObj(obj);
  use(v);
}

std::vector<std::string_view> createViews(const std::string &s [[clang::lifetimebound]]);

std::span<std::string_view> owner_to_pointer_via_gsl_construction() {
  std::string local;
  auto views = createViews(local);
  return views; // expected-warning {{stack memory associated with local variable 'views' is returned}} \
                // expected-note {{returned here}}
}

std::unique_ptr<S> getUniqueS(const std::string &s [[clang::lifetimebound]]);

void owner_return_unique_ptr_s() {
  auto ptr = getUniqueS(std::string("temp")); // expected-warning {{temporary object does not live long enough}} \
                                              // expected-note {{temporary object is destroyed here}} \
                                              // expected-note {{result of call to 'getUniqueS' aliases the storage of temporary object because parameter 's' is marked as lifetimebound}}
  use(ptr);                                   // expected-note {{later used here}}
}

std::string_view return_dangling_view_through_owner() {
  std::string local;
  auto ups = getUniqueS(local);
  S* s = ups.get(); // expected-warning {{stack memory associated with local variable 'ups' is returned}} \
                    // expected-note {{result of call to 'get' aliases the storage of local variable 'ups' because the implicit object parameter is inferred as lifetimebound}}
  std::string_view sv = s->getData(); // expected-note {{local variable 's' aliases the storage of local variable 'ups'}} \
                                      // expected-note {{result of call to 'getData' aliases the storage of local variable 'ups' because the implicit object parameter is marked as lifetimebound}}
  return sv; // expected-note {{returned here}}
}

void owner_outlives_lifetimebound_source() {
  std::unique_ptr<S> ups;
  {
    std::string local;
    ups = getUniqueS(local); // expected-warning {{local variable 'local' does not live long enough}} \
                             // expected-note {{result of call to 'getUniqueS' aliases the storage of local variable 'local' because parameter 's' is marked as lifetimebound}}
  } // expected-note {{local variable 'local' is destroyed here}}
  use(ups);  // expected-note {{later used here}}
}

} // namespace track_origins_for_lifetimebound_record_type

namespace gslpointer_construction_from_lifetimebound {
// https://github.com/llvm/llvm-project/issues/175898
struct Bar {};
template <typename T> struct [[gsl::Pointer]] Pointer {
  Pointer();
  Pointer(const T &bar [[clang::lifetimebound]]);
  Pointer(const Pointer<T> &p);
  const T &operator*() const [[clang::lifetimebound]];
};


void local_pointer() {
  Pointer<int> p;
  {
    int v;
    p = Pointer(v); // expected-warning {{local variable 'v' does not live long enough}}
  }                 // expected-note {{local variable 'v' is destroyed here}}
  use(*p);          // expected-note {{later used here}}
}

void nested_local_pointer() {
  Pointer<Pointer<Pointer<Bar>>> ppp;
  Pointer<Pointer<Bar>> pp;
  Pointer<Bar> p;
  {
    Bar v;
    p = Pointer(v);     // expected-warning {{local variable 'v' does not live long enough}}
    pp = Pointer(p);    // expected-note {{local variable 'p' aliases the storage of local variable 'v'}}
    ppp = Pointer(pp);  // expected-note {{local variable 'pp' aliases the storage of local variable 'v'}}
  }                     // expected-note {{local variable 'v' is destroyed here}}
  use(***ppp);          // expected-note {{later used here}}
}

struct PFieldFromParam {
  Pointer<Bar> value;                      // expected-note {{this field dangles}}
  PFieldFromParam(Bar bar) : value(bar) {} // expected-warning {{stack memory associated with parameter 'bar' escapes to the field 'value' which will dangle}}
};

struct PFieldFromTemp {
  Pointer<Bar> value;                // expected-note {{this field dangles}}
  PFieldFromTemp() : value(Bar{}) {} // expected-warning {{stack memory associated with temporary object escapes to the field 'value' which will dangle}}
};

template <typename T> struct [[gsl::Pointer]] MultiArgPointer {
  MultiArgPointer();
  MultiArgPointer(const T &bar [[clang::lifetimebound]], int flags = 0);
};

void multi_arg_pointer() {
  MultiArgPointer<int> p, q;
  {
    int v;
    p = MultiArgPointer(v, 1); // expected-warning {{local variable 'v' does not live long enough}}
    q = MultiArgPointer(v);    // expected-warning {{local variable 'v' does not live long enough}}
  }                            // expected-note 2 {{local variable 'v' is destroyed here}}
  use(p, q);                   // expected-note 2 {{later used here}}
}

// A gsl::Pointer argument is seen through, as for a single argument.
struct [[gsl::Pointer]] ViewArgPointer {
  ViewArgPointer(const Pointer<int> &p [[clang::lifetimebound]], int flags);
};

ViewArgPointer view_arg_through_param(const int &x) {
  Pointer<int> p(x);
  return ViewArgPointer(p, 0);
}

ViewArgPointer view_arg_dangling() {
  int x;
  Pointer<int> p(x);           // expected-warning {{stack memory associated with local variable 'x' is returned}}
  return ViewArgPointer(p, 0); // expected-note {{returned here}}
}

// Without an annotation, an owner argument of a constructor taking several
// arguments is not assumed to be borrowed.
struct [[gsl::Pointer]] UnannotatedMultiArgPointer {
  UnannotatedMultiArgPointer();
  UnannotatedMultiArgPointer(const MyObj &obj, int flags);
};

void unannotated_multi_arg_pointer() {
  UnannotatedMultiArgPointer p;
  {
    MyObj obj;
    p = UnannotatedMultiArgPointer(obj, 1);
  }
  use(p);
}

} // namespace gslpointer_construction_from_lifetimebound
namespace conditional_operator_control_flow {
// https://github.com/llvm/llvm-project/issues/183895

#ifdef __cpp_exceptions

void throw_branches(bool cond, int *value) {
  use(cond ? throw 1 : value);
  cond ? throw 1 : throw 2;
}

void nested_throw_branches(bool cond, bool cond2, int *value) {
  use(cond ? (cond2 ? throw 1 : value) : throw 2);
  use(cond ? throw 1 : (cond2 ? value : throw 2));
}

// A `throw` arm of a binary conditional `a ?: b` carries no origins; flowing it
// must not crash, and the common value's loans must still flow.
int *binary_conditional_throw_select(int *in) {
  return in ?: throw 1; // no-warning (in is caller storage)
}

void binary_conditional_throw_void(int *in) {
  in ?: throw 1; // no-warning
}

int *binary_conditional_throw_dangling() {
  int x;
  int *p = &x;         // expected-warning {{stack memory associated with local variable 'x' is returned}}
  return p ?: throw 1; // expected-note {{returned here}}
}

#endif

int *f(int *p [[clang::lifetimebound]]);
[[noreturn]] int *noret_f(int *p [[clang::lifetimebound]]);


constexpr bool kTrue = true;
constexpr bool kFalse = false;

int *constexpr_dead_false(int *num) {
  int local = 0;
  return kTrue ? num : f(&local);
}

int *constexpr_dead_nested(int *num) {
  int local = 0;
  return kTrue ? (kTrue ? num : f(&local)) : num; 
}

int *constexpr_live_false(int *num) {
  int local = 0;
  return kFalse ? num : f(&local); // expected-warning {{stack memory associated with local variable 'local' is returned}} // expected-note {{returned here}} \
                                   // expected-note {{result of call to 'f' aliases the storage of local variable 'local' because parameter 'p' is marked as lifetimebound}}
}

int *constexpr_live_nested(int *num) {
  int local = 0;
  return kTrue ? (kFalse ? num : f(&local)) : num; // expected-warning {{stack memory associated with local variable 'local' is returned}} // expected-note {{returned here}} \
                                                   // expected-note {{result of call to 'f' aliases the storage of local variable 'local' because parameter 'p' is marked as lifetimebound}}
}
int *noreturn_dead_false(bool cond, int *num) {
  int local = 0;
  return cond ? num : noret_f(&local);
}

int *noreturn_dead_nested(bool cond, bool cond2, int *num) {
  int local = 0;
  return cond ? (cond2 ? num : noret_f(&local)) : num;
}

} // namespace conditional_operator_control_flow

namespace new_allocation {

//===----------------------------------------------------------------------===//
// new
//===----------------------------------------------------------------------===//

void new_view_from_dead_scope() {
  View *p;
  {
    MyObj obj;
    p = new View(obj); // expected-warning {{local variable 'obj' does not live long enough}}
  }                    // expected-note {{local variable 'obj' is destroyed here}}
  p->use();            // expected-note {{later used here}}
}

void new_int_basic() {
  int *p = new int; // expected-warning {{allocated object does not live long enough}}
  delete p;         // expected-note {{allocated object is freed here}}
  use(*p);          // expected-note {{later used here}}
}

void new_int_parens() {
  int *p = new int(); // expected-warning {{allocated object does not live long enough}}
  delete p;           // expected-note {{allocated object is freed here}}
  use(*p);            // expected-note {{later used here}}
}

void new_int_braces() {
  int *p = new int{}; // expected-warning {{allocated object does not live long enough}}
  delete p;           // expected-note {{allocated object is freed here}}
  use(*p);            // expected-note {{later used here}}
}

void new_int_aligned() {
  int *p = new (std::align_val_t(sizeof(int))) int{}; // expected-warning {{allocated object does not live long enough}}
  delete p;                                           // expected-note {{allocated object is freed here}}
  use(*p);                                            // expected-note {{later used here}}
}

void new_int_nothrow() {
  int *p = new (std::nothrow) int{}; // expected-warning {{allocated object does not live long enough}}
  delete p;                          // expected-note {{allocated object is freed here}}
  use(*p);                           // expected-note {{later used here}}
}

void new_int_aligned_nothrow() {
  int *p = new (std::align_val_t(sizeof(int)), std::nothrow) int{}; // expected-warning {{allocated object does not live long enough}}
  delete p;                                                         // expected-note {{allocated object is freed here}}
  use(*p);                                                          // expected-note {{later used here}}
}

void conditional_delete(bool cond) {
  int *p1 = new int;       // expected-warning {{allocated object does not live long enough}}
  int *p2 = new int;       // expected-warning {{allocated object does not live long enough}}
  delete (cond ? p1 : p2); // expected-note 2 {{allocated object is freed here}}
  use(*p1);                // expected-note {{later used here}}
  use(*p2);                // expected-note {{later used here}}
}

int* foo(int* x [[clang::lifetimebound]], int* y [[clang::lifetimebound]]);

void delete_returned_from_call() {
  int* x = new int(1); // expected-warning {{allocated object does not live long enough}}
  int* y = new int(2); // expected-warning {{allocated object does not live long enough}}
  delete foo(x, y);    // expected-note 2 {{allocated object is freed here}}
  use(x);              // expected-note {{later used here}}
  use(y);              // expected-note {{later used here}}
}

void new_pointer_from_pointer() {
  MyObj **p;
  {
    MyObj obj;
    MyObj *q = &obj;    // expected-warning {{local variable 'obj' does not live long enough}}
    p = new MyObj *(q); // expected-note {{local variable 'q' aliases the storage of local variable 'obj'}}
  }                     // expected-note {{local variable 'obj' is destroyed here}}
  use(**p);             // expected-note {{later used here}}
}

void new_pointer_from_dead_object() {
  MyObj **p;
  {
    MyObj obj;
    p = new MyObj *(&obj); // expected-warning {{local variable 'obj' does not live long enough}}
  }                        // expected-note {{local variable 'obj' is destroyed here}}
  use(**p);                // expected-note {{later used here}}
}

struct MultiView {
  MultiView(MyObj& a [[clang::lifetimebound]], MyObj& b [[clang::lifetimebound]]);
};

void new_multiview_from_mixed_scope() {
  MyObj obj1;
  MultiView *p;
  {
    MyObj obj2;
    p = new MultiView(obj1, obj2); // expected-warning {{local variable 'obj2' does not live long enough}}
  }                                // expected-note {{local variable 'obj2' is destroyed here}}
  use(p);                          // expected-note {{later used here}}
}

void new_array_basic() {
  int *p = new int[2]; // expected-warning {{allocated object does not live long enough}}
  delete[] p;          // expected-note {{allocated object is freed here}}
  use(p[0]);           // expected-note {{later used here}}
}

void new_array_parens() {
  int *p = new int[2](); // expected-warning {{allocated object does not live long enough}}
  delete[] p;            // expected-note {{allocated object is freed here}}
  use(p[0]);             // expected-note {{later used here}}
}

void new_array_braces() {
  int *p = new int[2]{}; // expected-warning {{allocated object does not live long enough}}
  delete[] p;            // expected-note {{allocated object is freed here}}
  use(p[0]);             // expected-note {{later used here}}
}

// FIXME: https://github.com/llvm/llvm-project/issues/187471
void new_pointer_array_from_dead_objects() {
  MyObj **arr;
  {
    MyObj a, b;
    arr = new MyObj *[2]{&a, &b};
  }
  use(arr[0]->id);
  use(arr[1]->id);
}

struct PointerArrayFieldHolder {
  MyObj **Ptrs;
};

// FIXME: https://github.com/llvm/llvm-project/issues/187471
void pointer_array_field_sensitivity() {
  PointerArrayFieldHolder h;
  {
    MyObj a, b;
    h.Ptrs = new MyObj *[2]{&a, &b};
  }
  use(h.Ptrs[0]->id);
}

//===----------------------------------------------------------------------===//
// delete
//===----------------------------------------------------------------------===//

void delete_direct_use_after_free() {
  MyObj *p = new MyObj; // expected-warning {{allocated object does not live long enough}}
  delete p;             // expected-note {{allocated object is freed here}}
  use(p->id);           // expected-note {{later used here}}
}

void delete_alias_use_after_free() {
  MyObj *p = new MyObj; // expected-warning {{allocated object does not live long enough}}
  MyObj *q = p;         // expected-note {{local variable 'p' aliases the storage of allocated object}}
  delete p;             // expected-note {{allocated object is freed here}}
  use(q->id);           // expected-note {{later used here}}
}

void delete_pointer_propagation_use_after_free() {
  MyObj *p = new MyObj; // expected-warning {{allocated object does not live long enough}}
  MyObj **pp = &p;
  delete p;             // expected-note {{allocated object is freed here}}
  use((*pp)->id);       // expected-note {{later used here}}
}

void delete_param_pointer(int* x) { // expected-warning {{parameter 'x' does not live long enough}}
  delete x;                         // expected-note {{parameter 'x' is freed here}}
  use(x);                           // expected-note {{later used here}}
}

// FIXME: false-negative
struct S {
  int *x;
  void foo() {
    delete x;
    use(x);
  }
};

void use_inner_origin_after_delete(MyObj* obj) { // expected-warning {{parameter 'obj' does not live long enough}}
    int* p = &obj->id;
    delete obj;                                   // expected-note {{parameter 'obj' is freed here}}
    use(*p);                                      // expected-note {{later used here}}
}

void delete_nullptr_no_warning() {
  int *p = nullptr;
  delete p;
}

void delete_array_nullptr_no_warning() {
  int *p = nullptr;
  delete[] p;
}

struct ClassSpecificDelete {
  int X;
  static void operator delete(void *);
};

void class_specific_operator_delete_use_after_free() {
  ClassSpecificDelete *p = new ClassSpecificDelete; // expected-warning {{allocated object does not live long enough}}
  delete p;                                         // expected-note {{allocated object is freed here}}
  use(p->X);                                        // expected-note {{later used here}}
}

struct ClassSpecificNew {
  int X;
  static void *operator new(std::size_t);
  static void operator delete(void *);
};

void class_specific_operator_new_use_after_free() {
  ClassSpecificNew *p = new ClassSpecificNew; // expected-warning {{allocated object does not live long enough}}
  delete p;                                   // expected-note {{allocated object is freed here}}
  use(p->X);                                  // expected-note {{later used here}}
}

struct PointerFieldHolder {
  MyObj *Ptr;
};

// FIXME: https://github.com/llvm/llvm-project/issues/184344
void delete_through_pointer_field() {
  PointerFieldHolder h{new MyObj};
  delete h.Ptr;
  use(h.Ptr->id);
}

void delete_stack_object() {
  MyObj obj;
  MyObj* p = &obj; // expected-warning {{local variable 'obj' does not live long enough}}
  delete &obj;     // expected-note {{local variable 'obj' is freed here}}
  use(p->id);      // expected-note {{later used here}}
}

void delete_stack_object_int() {
  int obj;
  int* p = &obj;  // expected-warning {{local variable 'obj' does not live long enough}}
  delete &obj;    // expected-note {{local variable 'obj' is freed here}}
  use(*p);        // expected-note {{later used here}}
}

void allocate_void_ptr() {
    void** v = new void*;
    delete v;
}

} // namespace new_allocation

namespace allocating_freeing_functions {

// Allocating/freeing functions are annotated with the ownership attributes:
//   * ownership_returns: the result is a fresh allocation with a new loan.
//   * ownership_takes:   the annotated arguments are freed, invalidating their
//                        origins.
// Plain malloc/free-style builtins are modeled the same way without any
// attributes.

__attribute__((ownership_returns(malloc))) int *myalloc(void);
__attribute__((ownership_takes(malloc, 1))) void myfree(int *p);
__attribute__((ownership_takes(malloc, 1, 2))) void myfree2(int *a, int *b);
__attribute__((ownership_takes(malloc, 3))) void myfree3(int *a, int *b, int *c);
__attribute__((ownership_returns(malloc), ownership_takes(malloc, 1))) int *
myrealloc(int *p);

int *g_owned_ptr;

void ownership_returns_basic_uaf() {
  int *p = myalloc(); // expected-warning {{object allocated by 'myalloc' does not live long enough}}
  myfree(p);          // expected-note {{object allocated by 'myalloc' is freed here}}
  *p = 1;             // expected-note {{later used here}}
}

void ownership_returns_free_no_use() {
  int *p = myalloc();
  myfree(p);
}

void ownership_returns_free_stack() {
  int local = 42;
  int *p = &local; // expected-warning {{local variable 'local' does not live long enough}}
  myfree(&local);  // expected-note {{local variable 'local' is freed here}}
  use(*p);         // expected-note {{later used here}}
}

void ownership_returns_global_alias_uaf() {
  int *p = myalloc(); // expected-warning {{object allocated by 'myalloc' does not live long enough}}
  g_owned_ptr = p;    // expected-note {{local variable 'p' aliases the storage of object allocated by 'myalloc'}}
  myfree(p);          // expected-note {{object allocated by 'myalloc' is freed here}}
  *g_owned_ptr = 1;   // expected-note {{later used here}}
  g_owned_ptr = nullptr;
}

void ownership_returns_heap_escape_ok() {
  int *p = myalloc();
  g_owned_ptr = p;
  myfree(p);
  g_owned_ptr = nullptr;
}

void ownership_returns_free_param(int *p) { // expected-warning {{parameter 'p' does not live long enough}}
  myfree(p);                                // expected-note {{parameter 'p' is freed here}}
  *p = 1;                                   // expected-note {{later used here}}
}

void ownership_returns_multi_arg_free() {
  int *a = myalloc(); // expected-warning {{object allocated by 'myalloc' does not live long enough}}
  int *b = myalloc(); // expected-warning {{object allocated by 'myalloc' does not live long enough}}
  myfree2(a, b);      // expected-note 2 {{object allocated by 'myalloc' is freed here}}
  *a = 1;             // expected-note {{later used here}}
  *b = 1;             // expected-note {{later used here}}
}

void ownership_returns_third_arg_free() {
  int *a = myalloc();
  int *b = myalloc();
  int *c = myalloc(); // expected-warning {{object allocated by 'myalloc' does not live long enough}}
  myfree3(a, b, c);   // expected-note {{object allocated by 'myalloc' is freed here}}
  *a = 1;
  *b = 1;
  *c = 1; // expected-note {{later used here}}
  myfree(a);
  myfree(b);
}

void ownership_returns_realloc() {
  int *p = myalloc();
  p = myrealloc(p); // expected-warning {{object allocated by 'myrealloc' does not live long enough}}
  *p = 1;
  myfree(p);        // expected-note {{object allocated by 'myrealloc' is freed here}}
  *p = 1;           // expected-note {{later used here}}
}

void ownership_returns_free_then_reassign() {
  int *p = myalloc();
  myfree(p);
  p = myalloc();
  *p = 1;
  myfree(p);
}

void ownership_returns_conditional_free(int k) {
  int *p = myalloc(); // expected-warning {{object allocated by 'myalloc' does not live long enough}}
  if (k)
    myfree(p);        // expected-note {{object allocated by 'myalloc' is freed here}}
  else
    myfree(p);
  *p = 1;             // expected-note {{later used here}}
}

void ownership_returns_double_free() {
  int *p = myalloc(); // expected-warning {{object allocated by 'myalloc' does not live long enough}}
  myfree(p);          // expected-note {{object allocated by 'myalloc' is freed here}}
  myfree(p);          // expected-note {{later used here}}
}

struct OwnershipAllocator {
  __attribute__((ownership_returns(malloc))) int *alloc(void);
  // The index accounts for the implicit 'this' parameter, so 2 is the first
  // explicit parameter.
  __attribute__((ownership_takes(malloc, 2))) void dealloc(int *p);
  __attribute__((ownership_returns(malloc), ownership_takes(malloc, 2))) int *
  realloc2(int *p);
};

void ownership_returns_member_allocator() {
  OwnershipAllocator a;
  int *p = a.alloc(); // expected-warning {{object allocated by 'alloc' does not live long enough}}
  a.dealloc(p);       // expected-note {{object allocated by 'alloc' is freed here}}
  *p = 1;             // expected-note {{later used here}}
}

void ownership_returns_member_realloc() {
  OwnershipAllocator a;
  int *p = a.alloc();
  p = a.realloc2(p); // expected-warning {{object allocated by 'realloc2' does not live long enough}}
  *p = 1;
  a.dealloc(p);      // expected-note {{object allocated by 'realloc2' is freed here}}
  *p = 1;            // expected-note {{later used here}}
}

void ownership_returns_member_realloc_in_loop(int n) {
  OwnershipAllocator a;
  int *p = a.alloc();
  for (int i = 0; i < n; ++i) {
    p = a.realloc2(p);
    *p = i;
  }
  a.dealloc(p);
}

struct OwnershipTaker {
  OwnershipTaker(int *p) __attribute__((ownership_takes(malloc, 2)));
  OwnershipTaker(int *kept, int *freed)
      __attribute__((ownership_takes(malloc, 3)));
};

void ownership_takes_constructor() {
  int *p = myalloc(); // expected-warning {{object allocated by 'myalloc' does not live long enough}}
  OwnershipTaker{p};  // expected-note {{object allocated by 'myalloc' is freed here}}
  *p = 1;             // expected-note {{later used here}}
}

void ownership_takes_constructor_second_arg() {
  int *kept = myalloc();
  int *freed = myalloc();        // expected-warning {{object allocated by 'myalloc' does not live long enough}}
  OwnershipTaker{kept, freed};   // expected-note {{object allocated by 'myalloc' is freed here}}
  *kept = 1;
  *freed = 1;                   // expected-note {{later used here}}
  myfree(kept);
}

struct UserDefinedNewDeleteOps {
  int x;
  static void *operator new(std::size_t)
      __attribute__((ownership_returns(malloc)));
  static void operator delete(void *)
      __attribute__((ownership_takes(malloc, 1)));
  // Inverse case: a placement `new` (returns memory) annotated to take/free
  // its placement argument.
  static void *operator new(std::size_t, void *p)
      __attribute__((ownership_takes(malloc, 2)));
};

void user_defined_new_delete_use_after_free() {
  UserDefinedNewDeleteOps *p = new UserDefinedNewDeleteOps; // expected-warning {{allocated object does not live long enough}}
  delete p;                                                 // expected-note {{allocated object is freed here}}
  p->x = 1;                                                 // expected-note {{later used here}}
}

void user_defined_new_delete_explicit_call_use_after_free() {
  UserDefinedNewDeleteOps *p = new UserDefinedNewDeleteOps; // expected-warning {{allocated object does not live long enough}}
  UserDefinedNewDeleteOps::operator delete(p);              // expected-note {{allocated object is freed here}}
  p->x = 1;                                                 // expected-note {{later used here}}
}

void user_defined_new_delete_explicit_allocator_use_after_free() {
  auto *p = static_cast<UserDefinedNewDeleteOps *>(
      UserDefinedNewDeleteOps::operator new(sizeof(UserDefinedNewDeleteOps))); // expected-warning {{object allocated by 'operator new' does not live long enough}}
  UserDefinedNewDeleteOps::operator delete(p);                                 // expected-note {{object allocated by 'operator new' is freed here}}
  p->x = 1;                                                                    // expected-note {{later used here}}
}

void user_defined_new_delete_placement_explicit_call_use_after_free() {
  int local = 42;
  int *p = &local;                                                           // expected-warning {{local variable 'local' does not live long enough}}
  UserDefinedNewDeleteOps::operator new(sizeof(UserDefinedNewDeleteOps), p); // expected-note {{local variable 'local' is freed here}}
  *p = 1;                                                                    // expected-note {{later used here}}
}

void user_defined_new_delete_placement_expr_inert() {
  char buf[sizeof(UserDefinedNewDeleteOps)];
  // FIXME: Honor ownership_takes on placement new to diagnose the
  // use-after-free below.
  auto *p = new (buf) UserDefinedNewDeleteOps;
  p->x = 1;
}

void user_defined_new_delete_free_then_reassign() {
  auto *p = static_cast<UserDefinedNewDeleteOps *>(
      UserDefinedNewDeleteOps::operator new(sizeof(UserDefinedNewDeleteOps)));
  UserDefinedNewDeleteOps::operator delete(p);
  p = new UserDefinedNewDeleteOps;
  delete p;
}

void builtin_malloc_free_uaf() {
  int *p = (int *)malloc(sizeof(int)); // expected-warning {{object allocated by 'malloc' does not live long enough}}
  free(p);                             // expected-note {{object allocated by 'malloc' is freed here}}
  *p = 1;                              // expected-note {{later used here}}
}

void builtin_malloc_prefixed_uaf() {
  int *p = (int *)__builtin_malloc(sizeof(int)); // expected-warning {{object allocated by '__builtin_malloc' does not live long enough}}
  __builtin_free(p);                             // expected-note {{object allocated by '__builtin_malloc' is freed here}}
  *p = 1;                                        // expected-note {{later used here}}
}

void builtin_calloc_free_uaf() {
  int *p = (int *)calloc(1, sizeof(int)); // expected-warning {{object allocated by 'calloc' does not live long enough}}
  free(p);                                // expected-note {{object allocated by 'calloc' is freed here}}
  *p = 1;                                 // expected-note {{later used here}}
}

void builtin_realloc() {
  int *p = (int *)malloc(sizeof(int));
  p = (int *)realloc(p, sizeof(int) * 2); // expected-warning {{object allocated by 'realloc' does not live long enough}}
  *p = 1;
  free(p); // expected-note {{object allocated by 'realloc' is freed here}}
  *p = 1;  // expected-note {{later used here}}
}

// GH247059: The result of the current call is not freed by that call.
void realloc_in_loop(int n) {
  char *p = 0;
  for (int i = 0; i < n; ++i) {
    p = (char *)realloc(p, i + 1);
    p[i] = 'a';
  }
  free(p);
}

void free_malloc_in_loop(int n) {
  char *p = (char *)malloc(1);
  for (int i = 0; i < n; ++i) {
    free(p);
    p = (char *)malloc(i + 1);
    p[0] = 'a';
  }
  free(p);
}

void use_old_pointer_after_realloc() {
  char *p = (char *)malloc(1);     // expected-warning {{object allocated by 'malloc' does not live long enough}}
  char *q = (char *)realloc(p, 2); // expected-note {{object allocated by 'malloc' is freed here}}
  p[0] = 'a';                      // expected-note {{later used here}}
  free(q);
}

} // namespace allocating_freeing_functions

namespace placement_new {

void placement_new_int_basic() {
  int *p;
  {
    int storage;
    p = new (&storage) int; // expected-warning {{local variable 'storage' does not live long enough}}
  }                         // expected-note {{local variable 'storage' is destroyed here}}
  use(*p);                  // expected-note {{later used here}}
}

void placement_new_view_from_dead_scope() {
  View storage;
  View *p = &storage;
  {
    MyObj obj;
    p = new (&storage) View(obj); // expected-warning {{local variable 'obj' does not live long enough}}
  }                               // expected-note {{local variable 'obj' is destroyed here}}
  p->use();                       // expected-note {{later used here}}
}

void placement_new_pointer_from_dead_object() {
  MyObj *slot = nullptr;
  MyObj **p = &slot;
  {
    MyObj obj;
    p = new (&slot) MyObj *(&obj); // expected-warning {{local variable 'obj' does not live long enough}}
  }                                // expected-note {{local variable 'obj' is destroyed here}}
  use(**p);                        // expected-note {{later used here}}
}

void placement_new_array_basic() {
  int *p;
  {
    int storage[2];
    p = new (&storage) int[2]; // expected-warning {{local variable 'storage' does not live long enough}}
  }                            // expected-note {{local variable 'storage' is destroyed here}}
  use(p[0]);                   // expected-note {{later used here}}
}

void placement_new_array_braces() {
  int *p;
  {
    int storage[2];
    p = new (&storage) int[2]{}; // expected-warning {{local variable 'storage' does not live long enough}}
  }                              // expected-note {{local variable 'storage' is destroyed here}}
  use(p[0]);                     // expected-note {{later used here}}
}

void placement_new_heap_then_delete_use_after_free() {
  int *storage = new int(7); // expected-warning {{allocated object does not live long enough}}
  int *p = new (storage) int(42); // expected-note {{local variable 'storage' aliases the storage of allocated object}}
  delete storage;            // expected-note {{allocated object is freed here}}
  use(*p);                   // expected-note {{later used here}}
}

struct PlacementArg {};

struct VariadicPlacementNew {
  void *operator new(std::size_t, ...);
};

void variadic_placement_new() {
  PlacementArg arg;
  use(new (arg) VariadicPlacementNew);
}

struct Arena {};

struct CustomPlacementNew {
  int X;
  void *operator new(std::size_t, Arena &, int);
  void operator delete(void *);
};

struct SingleArgCustomPlacementNew {
  int X;
  void *operator new(std::size_t, Arena &);
  void operator delete(void *);
};

void custom_placement_new_not_heap(Arena &A) {
  CustomPlacementNew *p = new (A, 0) CustomPlacementNew;
  delete p;
  use(p->X);
}

void single_arg_custom_placement_new_not_heap(Arena &A) {
  SingleArgCustomPlacementNew *p = new (A) SingleArgCustomPlacementNew;
  delete p;
  use(p->X);
}

int* foo(int* x [[clang::lifetimebound]], int* y [[clang::lifetimebound]]);

void placement_new_delete_result_of_lifetimebound_call() {
  int *x = new int(1); // expected-warning {{allocated object does not live long enough}}
  int *y = new int(2); // expected-warning {{allocated object does not live long enough}}
  int *slot = nullptr;
  int **p = new (&slot) int *(foo(x, y)); // expected-note {{local variable 'x' aliases the storage of allocated object}} \
                                          // expected-note {{local variable 'y' aliases the storage of allocated object}} \
                                          // expected-note 2 {{result of call to 'foo' aliases the storage of allocated object}}
  delete foo(x, y);    // expected-note 2 {{allocated object is freed here}}
  use(**p);            // expected-note 2 {{later used here}}
}


struct PointerFieldHolder {
  MyObj *Ptr;
};

// FIXME: https://github.com/llvm/llvm-project/issues/184344
void placement_new_pointer_field_use_after_scope() {
  PointerFieldHolder h;
  PointerFieldHolder *p = &h;
  {
    MyObj obj;
    p = new (&h) PointerFieldHolder{&obj};
  }
  use(p->Ptr->id);
}
} // namespace placement_new

// FIXME: Currently this is not diagnosed because placement new does not overwrite the placement argument's origins.
namespace placement_new_argument {
struct PlacementNewInMethod {
  View V;

  void bad_store_after_placement_new() {
    {
      MyObj obj;
      new (&V) View(obj);
    }
    V.use();
  }
};

void placement_new_member_call_from_dead_scope() {
  View *storage = new View;
  {
    MyObj obj;
    new (storage) View(obj);
  }
  storage->use();
}

struct ViewPointerFieldHolder {
  View *Ptr;
};

void placement_new_pointer_field_from_dead_scope() {
  ViewPointerFieldHolder h{new View};
  {
    MyObj obj;
    new (h.Ptr) View(obj);
  }
  h.Ptr->use();
}

void placement_new_array_subscript_from_dead_scope() {
  View *slots[1] = {new View};
  {
    MyObj obj;
    new (slots[0]) View(obj);
  }
  slots[0]->use();
}

void placement_new_pointer_reference_from_dead_scope() {
  View *storage = new View;
  View *&ref = storage;
  {
    MyObj obj;
    new (ref) View(obj);
  }
  storage->use();
}

void placement_new_conditional_pointer_from_dead_scope(bool flag) {
  View *x = new View;
  View *y = new View;
  {
    MyObj obj;
    new (flag ? x : y) View(obj);
  }
  x->use();
  y->use();
}

View *identity(View *p [[clang::lifetimebound]]);

void placement_new_function_pointer_from_dead_scope() {
  View *storage = new View;
  {
    MyObj obj;
    new (identity(storage)) View(obj);
  }
  storage->use();
}

struct ViewStorage {
  View Storage;
  View *get() [[clang::lifetimebound]];
};

void placement_new_member_function_pointer_from_dead_scope() {
  ViewStorage storage;
  {
    MyObj obj;
    new (storage.get()) View(obj);
  }
  storage.Storage.use();
}

void placement_new_addressof_from_dead_scope() {
  View storage;
  {
    MyObj obj;
    new (&storage) View(obj);
  }
  storage.use();
}

void placement_new_explicit_void_cast_from_dead_scope() {
  View *storage = new View;
  {
    MyObj obj;
    new ((void *)storage) View(obj);
  }
  storage->use();
}

void placement_new_direct_array_use_after_placement() {
  char storage[sizeof(std::string)];
  std::string* str1 = new (storage) std::string{"Old"};
  auto p1 = str1->c_str();
  new (storage) std::string{"New"};
  use(*p1);
}

} // namespace placement_new_argument

namespace method_call_uses_field_origins {
int GLOBAL_INT;
std::string GLOBAL_STRING{"123"};

struct S {
  int* p_;
  void bar();
  void foo() {
    {
      int num;
      this->p_ = &num; // expected-warning {{local variable 'num' does not live long enough}}
    }                  // expected-note {{local variable 'num' is destroyed here}}
    bar();             // expected-note {{later used here}}
    this->p_ = &GLOBAL_INT;
  }
  void baz() {
    {
      int num;
      this->p_ = &num;
    }
    this->p_ = &GLOBAL_INT;
    bar();
  }
  void parenthesized_this_call() {
    {
      int num;
      this->p_ = &num; // expected-warning {{local variable 'num' does not live long enough}}
    }                  // expected-note {{local variable 'num' is destroyed here}}
    (this)->bar();     // expected-note {{later used here}}
    this->p_ = &GLOBAL_INT;
  }
  void alias_note_for_field_use() {
    {
      int num;
      int *p = &num; // expected-warning {{local variable 'num' does not live long enough}}
      this->p_ = p;  // expected-note {{local variable 'p' aliases the storage of local variable 'num'}}
    }                // expected-note {{local variable 'num' is destroyed here}}
    bar();           // expected-note {{later used here}}
  }
  void alias_note_ignores_later_flow() {
    int *q;
    {
      int num;
      int *p = &num; // expected-warning {{local variable 'num' does not live long enough}}
      this->p_ = p;  // expected-note {{local variable 'p' aliases the storage of local variable 'num'}}
      q = p;
    }                // expected-note {{local variable 'num' is destroyed here}}
    bar();           // expected-note {{later used here}}
    this->p_ = q;
  }
  void alias_note_from_previous_iteration(int n) {
    int *q;
    {
      int num;
      q = &num;      // expected-warning {{local variable 'num' does not live long enough}}
    }                // expected-note {{local variable 'num' is destroyed here}}
    for (int i = 0; i < n; ++i) {
      bar();         // expected-note {{later used here}}
      this->p_ = q;  // expected-note {{local variable 'q' aliases the storage of local variable 'num'}}
    }
    this->p_ = nullptr;
  }
};

struct T {
  std::string_view v;
  void bar();
  void foo() {
    v = std::string("tmp"); // expected-warning {{temporary object does not live long enough}} expected-note {{temporary object is destroyed here}}
    bar();                  // expected-note {{later used here}}
  }
};

// FIXME: false-negative
void foo() {
  S s;
  {
    int num;
    s.p_ = &num; // does not warn
  }
  s.bar();
  s.p_ = &GLOBAL_INT;
}

struct S2 : S {
  void bar2();
  void foo2() {
    {
      int num;
      this->p_ = &num; // expected-warning {{local variable 'num' does not live long enough}}
    }                  // expected-note {{local variable 'num' is destroyed here}}
    bar();             // expected-note {{later used here}}
    this->p_ = &GLOBAL_INT;
  }
  void baz2() {
    {
      int num;
      this->p_ = &num; // expected-warning {{local variable 'num' does not live long enough}}
    }                  // expected-note {{local variable 'num' is destroyed here}}
    bar2();            // expected-note {{later used here}}
    this->p_ = nullptr;
  }
};

} // namespace method_call_uses_field_origins

namespace CXXDefaultInitExprTests {
struct Holder {
  std::string_view view = std::string("temporary"); // expected-warning {{stack memory associated with temporary object escapes to the field 'view' which will dangle}} expected-note {{this field dangles}}
  Holder() {}
};
} // namespace CXXDefaultInitExprTests

namespace base_class_fields {
struct X { int* x; }; // expected-note {{this field dangles}}
struct Y : X {
  int* y;
  void bar() {
    {
      int a;
      x = &a; // expected-warning {{stack memory associated with local variable 'a' escapes to the field 'x' which will dangle}}
    }
    (void)x;
  }
  void baz() {
    {
      int a;
      x = &a; // expected-warning {{local variable 'a' does not live long enough}}
    }         // expected-note {{local variable 'a' is destroyed here}}
    use(x);   // expected-note {{later used here}}
    x = nullptr;
  }
};
} // namespace base_class_fields

namespace callable_wrappers {

std::function<void()> direct_return() {
  int x;
  return [&x]() { (void)x; }; // expected-warning {{stack memory associated with local variable 'x' is returned}} \
                              // expected-note {{returned here}}
}

std::function<void()> copy_function() {
  int x;
  std::function<void()> f = [&x]() { (void)x; }; // expected-warning {{stack memory associated with local variable 'x' is returned}}
  std::function<void()> f2 = f; // expected-note {{local variable 'f' aliases the storage of local variable 'x'}}
  return f2; // expected-note {{returned here}}
}

std::function<void()> copy_assign() {
  int x;
  std::function<void()> f = [&x]() { (void)x; }; // expected-warning {{stack memory associated with local variable 'x' is returned}}
  std::function<void()> f2 = []() {};
  f2 = f; // expected-note {{local variable 'f' aliases the storage of local variable 'x'}}
  return f2; // expected-note {{returned here}}
}

std::function<void()> chained_copy_assign() {
  int x;
  std::function<void()> f = [&x]() { (void)x; }; // expected-warning {{stack memory associated with local variable 'x' is returned}}
  std::function<void()> f2 = []() {};
  std::function<void()> f3 = []() {};
  f3 = f2 = f; // expected-note {{local variable 'f' aliases the storage of local variable 'x'}} \
               // expected-note {{result of call to 'operator=' aliases the storage of local variable 'x'}}
  return f3; // expected-note {{returned here}}
}

std::function<void()> move_assign() {
  int x;
  std::function<void()> f = [&x]() { (void)x; }; // expected-warning {{stack memory associated with local variable 'x' is returned}}
  std::function<void()> f2 = []() {};
  f2 = std::move(f); // expected-note {{result of call to 'move<std::function<void ()> &>' aliases the storage of local variable 'x'}}
  return f2; // expected-note {{returned here}}
}

std::function<void()> reassign_safe_then_unsafe() {
  static int safe = 1;
  int local = 2;
  std::function<void()> f = []() { (void)safe; };
  f = [&local]() { (void)local; }; // expected-warning {{stack memory associated with local variable 'local' is returned}}
  return f;                        // expected-note {{returned here}}
}

std::function<void()> reassign_unsafe_then_safe() {
  static int safe = 1;
  int local = 2;
  std::function<void()> f = [&local]() { (void)local; };
  f = []() { (void)safe; };
  return f;
}

std::function<void()> non_capturing_lambda() {
  return []() {};
}

void free_function();

std::function<void()> reassign_lambda_to_function_pointer() {
  int local;
  std::function<void()> f = [&local]() { (void)local; };
  f = &free_function;
  return f;
}

struct Functor { void operator()() const; };

std::function<void()> reassign_lambda_to_functor() {
  int local;
  Functor c;
  std::function<void()> f = [&local]() { (void)local; };
  f = c;
  return f;
}

std::function<void()> capture_lifetimebound_param(int &x [[clang::lifetimebound]]) {
  return [&]() { (void)x; };
}

void uaf_via_lifetimebound() {
  std::function<void()> f = []() {};
  {
    int local;
    f = capture_lifetimebound_param(local); // expected-warning {{local variable 'local' does not live long enough}} \
                                            // expected-note {{result of call to 'capture_lifetimebound_param' aliases the storage of local variable 'local' because parameter 'x' is marked as lifetimebound}}
  } // expected-note {{local variable 'local' is destroyed here}}
  use(f);  // expected-note {{later used here}}
}

} // namespace callable_wrappers

namespace GH126600 {
struct [[gsl::Pointer]] function_ref {
  template <typename Callable>
  function_ref(Callable &&callable [[clang::lifetimebound]]) : ref(callable) {}
  void (*ref)();
};

// FIXME: The lifetimebound annotation tracks the outer callable object's
// storage rather than what the callable captures. A mechanism like
// lifetimebound(2) could enable tracking inner lifetimes, which would
// avoid this warning for non-capturing lambdas.
void assign_non_capturing_to_function_ref(function_ref &r) {
  r = []() {}; // expected-warning {{temporary object does not live long enough}} \
               // expected-note {{temporary object is destroyed here}}
  use(r);  // expected-note {{later used here}}
}

} // namespace GH126600

namespace GH188832 {
inline namespace __1 {
template <class T>
struct __optional_storage_base {
  T& operator*() &;
  T* operator->();
  T& value() &;
};

template <class T>
struct [[gsl::Owner]] optional : __optional_storage_base<T> {
  ~optional();
};
} // namespace __1

const MyObj& return_optional_deref() {
  optional<MyObj> opt;
  return *opt; // expected-warning {{stack memory associated with local variable 'opt' is returned}} \
               // expected-note {{result of call to 'operator*' aliases the storage of local variable 'opt' because the implicit object parameter is inferred as lifetimebound}} \
               // expected-note {{returned here}}
}

const MyObj& return_optional_value() {
  optional<MyObj> opt;
  return opt.value(); // expected-warning {{stack memory associated with local variable 'opt' is returned}} \
                      // expected-note {{result of call to 'value' aliases the storage of local variable 'opt' because the implicit object parameter is inferred as lifetimebound}} \
                      // expected-note {{returned here}}
}

const int* return_optional_arrow() {
  optional<MyObj> opt;
  return &opt->id; // expected-warning {{stack memory associated with local variable 'opt' is returned}} \
                   // expected-note {{result of call to 'operator->' aliases the storage of local variable 'opt' because the implicit object parameter is inferred as lifetimebound}} \
                   // expected-note {{returned here}}
}

void deref_use_after_scope() {
  const MyObj* p;
  {
    optional<MyObj> opt;
    p = &*opt; // expected-warning {{local variable 'opt' does not live long enough}} \
               // expected-note {{result of call to 'operator*' aliases the storage of local variable 'opt' because the implicit object parameter is inferred as lifetimebound}}
  }            // expected-note {{local variable 'opt' is destroyed here}}
  use(p->id);  // expected-note {{later used here}}
}

} // namespace GH188832

namespace GH191954 {
  int* return_moved_pointer() {
    int x;
    int* f = &x;       // expected-warning {{stack memory associated with local variable 'x' is returned}}
    int* a;
    a = std::move(f); // expected-note {{result of call to 'move<int *&>' aliases the storage of local variable 'x'}}
    return a;         // expected-note {{returned here}}
  }

  int* return_moved_pointer2() {
    int x;
    int* f = &x;         // expected-warning {{stack memory associated with local variable 'x' is returned}}
    return std::move(f); // expected-note {{returned here}} \
                         // expected-note {{result of call to 'move<int *&>' aliases the storage of local variable 'x'}}
  }

  View return_moved_view() {
    MyObj o;
    View v(o);              // expected-warning {{stack memory associated with local variable 'o' is returned}}
    View v2 = std::move(v); // expected-note {{result of call to 'move<View &>' aliases the storage of local variable 'o'}}
    return v2; // expected-note {{returned here}}
  }

  int* return_forwarded_pointer() {
    int x;
    int* f = &x;                  // expected-warning {{stack memory associated with local variable 'x' is returned}}
    return std::forward<int*>(f); // expected-note {{returned here}} \
                                  // expected-note {{result of call to 'forward<int *>' aliases the storage of local variable 'x'}}
  }

  int g;
  int* return_moved_pointer_to_global() {
    int* f = &g;
    return std::move(f);
  }
} // namespace GH191954

//===----------------------------------------------------------------------===//
// lifetime-capture-by
//===----------------------------------------------------------------------===//

void setCaptureBy(View& res, View in [[clang::lifetime_capture_by(res)]]);

void use_after_free_capture_by() {
  View res;
  {
    MyObj a;      
    setCaptureBy(res, a); // expected-warning {{local variable 'a' does not live long enough}}
  }               // expected-note {{local variable 'a' is destroyed here}}
  use(res);       // expected-note {{later used here}}
}

View use_after_return_capture_by() {
  MyObj a;
  View res;
  setCaptureBy(res, a);   // expected-warning {{stack memory associated with local variable 'a' is returned}}
  return res;             // expected-note {{returned here}}
                   
}

void transitive_capture() {
  View v1, v2;
  {
    MyObj local;
    setCaptureBy(v1, local); // expected-warning {{local variable 'local' does not live long enough}}
    setCaptureBy(v2, v1);    // expected-note {{local variable 'v1' aliases the storage of local variable 'local'}}
  }                 // expected-note {{local variable 'local' is destroyed here}}
  use(v2);          // expected-note {{later used here}}
}

void set1(View& res, const MyObj& in [[clang::lifetime_capture_by(res)]]);

void test_reference_to_view() {
  View v;
  {
    MyObj local;
    set1(v, local);   // expected-warning {{local variable 'local' does not live long enough}}
  }                   // expected-note {{local variable 'local' is destroyed here}}
  use(v);             // expected-note {{later used here}}
}

void set2(MyObj** res, const MyObj& in [[clang::lifetime_capture_by(res)]]);

void test_pointer_to_pointer() {
  MyObj *ptr = nullptr;
  {
    MyObj local;
    set2(&ptr, local); // indirect-warning {{local variable 'local' does not live long enough}}
  }                    // indirect-note {{local variable 'local' is destroyed here}}
  use(ptr);            // indirect-note {{later used here}}
}

// FIXME: A store into the storage a parameter points to is not tracked.
void test_pointer_to_pointer_2(MyObj **ptr) {
  {
    MyObj local;
    set2(ptr, local);
  }
  use(ptr);
}

void test_pointer_to_pointer_3() {
  MyObj *ptr = nullptr;
  MyObj **pp = &ptr;
  {
    MyObj local;
    set2(pp, local); // indirect-warning {{local variable 'local' does not live long enough}}
  }                  // indirect-note {{local variable 'local' is destroyed here}}
  use(ptr);          // indirect-note {{later used here}}
}

void set3(MyObj*& res, const MyObj& in [[clang::lifetime_capture_by(res)]]);

void test_reference_to_pointer() {
  MyObj *ptr = nullptr;
  {
    MyObj local;
    set3(ptr, local);   // expected-warning {{local variable 'local' does not live long enough}}
  }                     // expected-note {{local variable 'local' is destroyed here}}
  use(ptr);             // expected-note {{later used here}}
}

struct [[gsl::Pointer]] MyContainer {
  View stored;
  void set(View s [[clang::lifetime_capture_by_this]]);
};

void member_capture() {
  MyContainer c;
  {
    MyObj local;
    c.set(local);   // expected-warning {{local variable 'local' does not live long enough}}
  }                 // expected-note {{local variable 'local' is destroyed here}}
  use(c);           // expected-note {{later used here}}
}

struct SimpleContainer {
  View stored;
  void set(View s [[clang::lifetime_capture_by_this]]);
};

void member_capture_simple_container() {
  SimpleContainer c;
  {
    MyObj local;
    c.set(local);   // expected-warning {{local variable 'local' does not live long enough}}
  }                 // expected-note {{destroyed here}}
  use(c);           // expected-note {{later used here}}
}

void captureTwo(View& into, 
                View a [[clang::lifetime_capture_by(into)]], 
                View b [[clang::lifetime_capture_by(into)]]);

void multiple_captures() {
  View res;
  MyObj val1;
  {
    MyObj val2;
    captureTwo(res, val1, val2); // expected-warning {{local variable 'val2' does not live long enough}}
  }                              // expected-note {{local variable 'val2' is destroyed here}}
  use(res);                      // expected-note {{later used here}}
}

void multiple_local_captures() {
  View res;
  {
    MyObj val1;
    MyObj val2;
    captureTwo(res, val1, val2); // expected-warning {{local variable 'val1' does not live long enough}} // expected-warning {{local variable 'val2' does not live long enough}}
  }                              // expected-note {{local variable 'val2' is destroyed here}} expected-note {{local variable 'val1' is destroyed here}}
  use(res);                      // expected-note 2 {{later used here}}
}

void captureIntoTwo(View& v1, View& v2, 
                    View s [[clang::lifetime_capture_by(v1, v2)]]);

void captured_by_multiple_params() {
   View v1, v2;
  {
    MyObj local;
    captureIntoTwo(v1, v2, local);  // expected-warning {{local variable 'local' does not live long enough}}
  }                                 // expected-note {{local variable 'local' is destroyed here}}
  use(v1);                          // expected-note {{later used here}}
}

void captured_by_multiple_params_2() {
   View v1, v2;
  {
    MyObj local;
    captureIntoTwo(v1, v2, local);  // expected-warning {{local variable 'local' does not live long enough}}
  }                                 // expected-note {{local variable 'local' is destroyed here}}
  use(v2);                          // expected-note {{later used here}}
}

void capturing_multiple_locals() {
    View v;
    {
        MyObj local1;
        setCaptureBy(v, local1);    // expected-warning{{local variable 'local1' does not live long enough}}
        MyObj local2;   
        setCaptureBy(v, local2);    // expected-warning{{local variable 'local2' does not live long enough}}
    }                               // expected-note {{local variable 'local1' is destroyed here}} expected-note {{local variable 'local2' is destroyed here}}
    use(v);                         // expected-note 2 {{later used here}}
}

namespace off_by_one_crash {
struct Item {
  const int* ptr;
};

struct Container {
  const Item* saved;
  void size();
};

struct Helper {
  void AddItem(const Item& item [[clang::lifetime_capture_by(c)]],
               Container& c) const;
  void Populate() const {
    Container c{};
    {
      Item item;
      AddItem(item, c); // expected-warning {{local variable 'item' does not live long enough}}
    }                   // expected-note {{local variable 'item' is destroyed here}}
    c.size();           // expected-note {{later used here}}
  }
};
} // namespace off_by_one_crash

// `lifetime_capture_by_this` on a constructor parameter means `lifetimebound`.
namespace constructor_test {
struct Item {};

struct Container {
  const Item* saved;
  Container() = default;
  Container(const Item& item [[clang::lifetime_capture_by_this]]) {
    saved = &item;
  }
};

void test() {
  Container c;
  {
    Item item;
    c = Container(item); // expected-warning {{local variable 'item' does not live long enough}}
  }                      // expected-note {{local variable 'item' is destroyed here}}
  use(c);                // expected-note {{later used here}}
}

Container returned() {
  Item item;
  return Container(item); // expected-warning {{stack memory associated with local variable 'item' is returned}} \
                          // expected-note {{returned here}}
}
} // namespace constructor_test

struct [[gsl::Pointer()]] PtrWithInt { int x; };
PtrWithInt f() {
  return PtrWithInt{10};
}

// A GNU statement expression (`({ ...; e; })`) yields the value of its final
// expression `e`. `e`'s origins flow into the statement expression's value, so
// a borrow `e` carries is tracked: a borrow of a body-local dangles, and a
// borrow forwarded from an outer object propagates to the value's users.
namespace statement_expression {

// A borrow of a statement-expression-local escaping via the value.
void borrow_of_local() {
  int *p = ({ int x = 7; &x; }); // expected-warning {{local variable 'x' does not live long enough}} expected-note {{local variable 'x' is destroyed here}}
  use(p); // expected-note {{later used here}}
}

// An outer borrow forwarded through a statement expression and returned:
// use-after-return.
int *return_borrow_of_local() {
  int local = 0;
  return ({ (void)0; &local; }); // expected-warning {{stack memory associated with local variable 'local' is returned}} expected-note {{returned here}}
}

// A view bound to a temporary produced by the statement expression dangles.
void borrow_temporary() {
  std::string_view view = ({ std::string x = "long enough heap string!!!!!!"; x; }); // expected-warning {{temporary object does not live long enough}} expected-note {{temporary object is destroyed here}}
  use(view);  // expected-note {{later used here}}
}

// Forwarding an outer borrow that dangles.
void forward_outer_borrow() {
  int *p;
  {
    int local = 0;
    p = ({ (void)0; &local; }); // expected-warning {{local variable 'local' does not live long enough}}
  } // expected-note {{local variable 'local' is destroyed here}}
  use(p); // expected-note {{later used here}}
}

// The statement-expression result carries the borrow, so a `?:` sibling
// supplying a valid loan no longer hides it via the merge.
void masked(bool c) {
  static int valid;
  int *keep = &valid;
  int *r;
  {
    int local = 0;
    r = c ? keep : ({ &local; }); // expected-warning {{local variable 'local' does not live long enough}}
  } // expected-note {{local variable 'local' is destroyed here}}
  use(r); // expected-note {{later used here}}
}

// Both conditional arms are statement expressions returning a borrow of a
// body-local; each is caught as a returned stack address.
int *conditional_arms(bool c) {
  return c ? ({ int x = 7; &x; })  // expected-warning {{stack memory associated with local variable 'x' is returned}} expected-note 2 {{returned here}}
           : ({ int y = 7; &y; }); // expected-warning {{stack memory associated with local variable 'y' is returned}}
}

// Negative: a statement expression yielding a long-lived borrow stays silent.
void ok() {
  static int s;
  int *p = ({ int unused = 0; (void)unused; &s; });
  use(p); // no-warning
}

// A discarded statement expression's value is not consumed, so a borrow of a
// body-local in it does not reach any user and is correctly not flagged.
void discarded_body_local() {
  (void)({ int x = 7; &x; }); // no-warning
}
} // namespace statement_expression

// This would normally trigger a suggestion warning if -Wlifetime-safety-suggestions was on.
// Since it is off, we expect NO warnings or notes here.
View suggestion_disabled_test(View a) {
  return a;
}

// Test case for false positive involving conditional operator in a loop.
struct LoopCondBindS {
  int* get() const [[clang::lifetimebound]];
};
void consume_loop_cond_bind(int*);
void test_loop_cond_bind(bool cond) {
  for (int i = 0; i < 2; i++) {
    LoopCondBindS s;
    consume_loop_cond_bind(cond ? s.get() : nullptr); // no-warning
  }
  for (int i = 0; i < 2; i++) {
    int x, y;
    consume_loop_cond_bind(cond ? &x : &y); // no-warning
  }
}

//===----------------------------------------------------------------------===//
// buildOriginFlowChain
//===----------------------------------------------------------------------===//

void used_variable_reassigned() {
  View p, q, r;
  {
    MyObj a;
    p = a; // expected-warning {{local variable 'a' does not live long enough}}
    q = p; // expected-note {{local variable 'p' aliases the storage of local variable 'a'}}
    r = q; // expected-note {{local variable 'q' aliases the storage of local variable 'a'}}
  }        // expected-note {{destroyed here}}
  r.use(); // expected-note {{later used here}}

  MyObj b;
  r = b;
  r.use();
}

void multi_reassigned(bool condition) {
  MyObj v1, v2, v3;
  View p1, p2, p3, p4;
  {
    MyObj v4;

    p1 = v1;
    p2 = v2;
    p3 = v3;
    p4 = v4;    // expected-warning {{local variable 'v4' does not live long enough}}

    while (condition) {
      View temp = p1;
      p1 = p2;  // expected-note {{local variable 'p2' aliases the storage of local variable 'v4'}}
      p2 = p3;  // expected-note {{local variable 'p3' aliases the storage of local variable 'v4'}}
      p3 = p4;  // expected-note {{local variable 'p4' aliases the storage of local variable 'v4'}}
      p4 = temp;
    }
  }  // expected-note {{destroyed here}}

  p1.use();  // expected-note {{later used here}}
}

#define BRANCH(con) \
  if (con) {} else {}

#define BRANCH10(con) \
  BRANCH(con); \
  BRANCH(con); \
  BRANCH(con); \
  BRANCH(con); \
  BRANCH(con); \
  BRANCH(con); \
  BRANCH(con); \
  BRANCH(con); \
  BRANCH(con); \
  BRANCH(con)

#define BRANCH100(con) \
  BRANCH10(con); \
  BRANCH10(con); \
  BRANCH10(con); \
  BRANCH10(con); \
  BRANCH10(con); \
  BRANCH10(con); \
  BRANCH10(con); \
  BRANCH10(con); \
  BRANCH10(con); \
  BRANCH10(con)

void test_exponential_paths(bool c) {
  View v;
  {
    MyObj a;
    View p = a;  // expected-warning{{local variable 'a' does not live long enough}}
    BRANCH100(c);
    v = p;  // expected-note {{local variable 'p' aliases the storage of local variable 'a'}}
  }         // expected-note {{local variable 'a' is destroyed here}}
  v.use();  // expected-note {{later used here}}
}

void test_multiple_paths(bool cond) {
  View v;
  {
    MyObj a;
    View p1, p2, p3;
    p1 = a;     // expected-warning {{local variable 'a' does not live long enough}}
    p2 = p1;
    if (cond) {
      p3 = p1;  // expected-note {{local variable 'p1' aliases the storage of local variable 'a'}}
    } else {
      p3 = p2;
    }

    v = p3; // expected-note {{local variable 'p3' aliases the storage of local variable 'a'}}
  }         // expected-note {{local variable 'a' is destroyed here}}
  v.use();  // expected-note {{later used here}}
}

void test_cyclic_cfg(int n) {
  View v;
  {
    MyObj a;
    View p;
    p = a;  // expected-warning {{local variable 'a' does not live long enough}}
    while (n > 0) {
      p = p;
      n--;
    }
    v = p;  // expected-note {{local variable 'p' aliases the storage of local variable 'a'}}
  }         // expected-note {{local variable 'a' is destroyed here}}
  v.use();  // expected-note {{later used here}}
}

namespace TakeOwnershipTests {
std::unique_ptr<int> takeOwnership(int* i) { return std::unique_ptr<int>(i); }

void doubleFree() {
    std::unique_ptr<int> up;
    {
        int a = 42;
        // No use-after-scope warning here.
        // This is a double-free due to multiple ownership which is currently not supported.
        up = takeOwnership(&a);
    }
    use(up.get());
}

void ok() {
    std::unique_ptr<int> up;
    {
        int* a = new int(42);
        up = takeOwnership(a); // Ok.
    }
    use(up.get());
}

void take(std::unique_ptr<int> o);

void foo() {
    int* p;
    std::unique_ptr<int> up;
    {
        std::unique_ptr<int> o = std::unique_ptr<int>(new int(42));
        p = o.get();        // expected-warning {{local variable 'o' may not live long enough}} \
                            // expected-note {{result of call to 'get' aliases the storage of local variable 'o' because the implicit object parameter is inferred as lifetimebound}}
        up = std::move(o);  // expected-note {{potentially moved here}}
    }                       // expected-note {{local variable 'o' is destroyed here}}
    use(*p);                // expected-note {{later used here}}
}
} // namespace TakeOwnershipTests

//===----------------------------------------------------------------------===//
// What counts as a use
//
// A use is an access through an lvalue: reading it (an lvalue-to-rvalue
// conversion) or writing through it. The loans of the accessed lvalue say which
// objects it may name, so a dereference needs no special handling. Taking an
// address, naming a variable, or copying a pointer out of one is not an access.
//===----------------------------------------------------------------------===//

namespace std { class type_info; }

namespace what_is_a_use {
struct Node {
  int id;
  Node *next;
};

void copying_a_pointer_is_not_a_use() {
  Node *p;
  {
    Node local;
    p = &local;  // expected-warning {{local variable 'local' does not live long enough}}
  }              // expected-note {{local variable 'local' is destroyed here}}
  Node *q = p;   // Reads p, not *p.
                 // expected-note@-1 {{local variable 'p' aliases the storage of local variable 'local'}}
  use(q);        // expected-note {{later used here}}
}

void taking_an_address_is_not_a_use() {
  Node *p;
  {
    Node local;
    p = &local;
  }
  Node **pp = &p;          // no-warning: borrows p's storage, never reads it.
  Node *reborrow = &*p;    // no-warning: reborrows, no access.
  Node **pnext = &p->next; // no-warning: address of a field.
  (void)pp; (void)reborrow; (void)pnext;
}

// The results still point into the dead object, so using them warns.
void using_an_address_of_the_pointer_is_a_use() {
  Node *p;
  {
    Node local;
    p = &local;   // expected-warning {{local variable 'local' does not live long enough}}
  }               // expected-note {{local variable 'local' is destroyed here}}
  Node **pp = &p;
  use(pp);        // expected-note {{later used here}}
}

void using_a_reborrow_is_a_use() {
  Node *p;
  {
    Node local;
    p = &local;   // expected-warning {{local variable 'local' does not live long enough}}
  }               // expected-note {{local variable 'local' is destroyed here}}
  Node *reborrow = &*p; // expected-note {{local variable 'p' aliases the storage of local variable 'local'}}
  use(reborrow);  // expected-note {{later used here}}
}

void using_an_address_of_a_field_is_a_use() {
  Node *p;
  {
    Node local;
    p = &local;   // expected-warning {{local variable 'local' does not live long enough}}
  }               // expected-note {{local variable 'local' is destroyed here}}
  Node **pnext = &p->next; // expected-note {{local variable 'p' aliases the storage of local variable 'local'}}
  use(pnext);     // expected-note {{later used here}}
}

void reading_through_a_pointer_is_a_use() {
  Node *p;
  int sink;
  {
    Node local;
    p = &local;   // expected-warning {{local variable 'local' does not live long enough}}
  }               // expected-note {{local variable 'local' is destroyed here}}
  sink = p->id;   // expected-note {{later used here}}
  (void)sink;
}

// Loading a scalar is not a use of the scalar; it is a use of the pointer that
// was dereferenced to reach it.
void reading_a_pointer_field_is_a_use() {
  Node *p;
  Node *sink;
  {
    Node local;
    p = &local;   // expected-warning {{local variable 'local' does not live long enough}}
  }               // expected-note {{local variable 'local' is destroyed here}}
  sink = p->next; // expected-note {{later used here}}
  (void)sink;
}

void writing_through_a_pointer_is_a_use() {
  Node *p;
  {
    Node local;
    p = &local;      // expected-warning {{local variable 'local' does not live long enough}}
  }                  // expected-note {{local variable 'local' is destroyed here}}
  p->id = 1;         // expected-note {{later used here}}
  p->next = nullptr;
}

void incrementing_through_a_pointer_is_a_use() {
  Node *p;
  {
    Node local;
    p = &local;   // expected-warning {{local variable 'local' does not live long enough}}
  }               // expected-note {{local variable 'local' is destroyed here}}
  p->id++;        // expected-note {{later used here}}
}

// Incrementing the pointer itself only touches p's own storage.
void incrementing_the_pointer_is_not_a_use() {
  Node *p;
  {
    Node local;
    p = &local;
  }
  p++;             // no-warning
  p += 1;          // no-warning
}

void discarding_the_value_is_not_a_use() {
  Node *p;
  {
    Node local;
    p = &local;
  }
  (void)p;         // no-warning
}

void element_access(int i) {
  Node *arr[4];
  Node *p, *sink;
  {
    Node local;
    p = &local;
  }
  Node **elem = &arr[i];  // no-warning: address of an element.
  arr[i] = p;             // Reads p, writes the element; neither reads *p.
  sink = arr[i];          // Reads the element, which names part of arr.
  (void)elem; (void)sink;
}

// A dereference only accesses the level actually loaded.
void one_level_per_load() {
  Node **pp;
  {
    Node *inner;
    Node outer;
    inner = &outer;
    pp = &inner;    // expected-warning {{local variable 'inner' does not live long enough}}
  }                 // expected-note {{local variable 'inner' is destroyed here}}
  Node *q = *pp;    // expected-note {{later used here}}
  (void)*q;         // Discarded, so 'outer' is never read.
}

// Each of these reads 'outer' as well.
void reading_the_second_level_is_a_use() {
  Node **pp;
  {
    Node *inner;
    Node outer;
    inner = &outer; // expected-warning {{local variable 'outer' does not live long enough}}
    pp = &inner;    // expected-warning {{local variable 'inner' does not live long enough}}
  }                 // expected-note 2 {{destroyed here}}
  Node *q = *pp;    // expected-note {{later used here}} \
                    // expected-note {{local variable 'pp' aliases the storage of local variable 'outer'}}
  use(*q);          // expected-note {{later used here}}
}

void using_the_loaded_pointer_is_a_use() {
  Node **pp;
  {
    Node *inner;
    Node outer;
    inner = &outer; // expected-warning {{local variable 'outer' does not live long enough}}
    pp = &inner;    // expected-warning {{local variable 'inner' does not live long enough}}
  }                 // expected-note 2 {{destroyed here}}
  Node *q = *pp;    // expected-note {{later used here}} \
                    // expected-note {{local variable 'pp' aliases the storage of local variable 'outer'}}
  use(q);           // expected-note {{later used here}}
}

void using_the_double_pointer_is_a_use() {
  Node **pp;
  {
    Node *inner;
    Node outer;
    inner = &outer; // expected-warning {{local variable 'outer' does not live long enough}}
    pp = &inner;    // expected-warning {{local variable 'inner' does not live long enough}}
  }                 // expected-note 2 {{destroyed here}}
  use(pp);          // expected-note 2 {{later used here}}
}

void reading_through_a_reference_is_a_use() {
  Node *p;
  int sink;
  {
    Node local;
    p = &local;   // expected-warning {{local variable 'local' does not live long enough}}
  }               // expected-note {{local variable 'local' is destroyed here}}
  Node &r = *p;   // Binding a reference is a reborrow, not an access.
                  // expected-note@-1 {{local variable 'p' aliases the storage of local variable 'local'}}
  sink = r.id;    // expected-note {{later used here}}
  (void)sink;
}

void writing_through_a_reference_is_a_use() {
  Node *p;
  {
    Node local;
    p = &local;   // expected-warning {{local variable 'local' does not live long enough}}
  }               // expected-note {{local variable 'local' is destroyed here}}
  Node &r = *p;   // expected-note {{local variable 'p' aliases the storage of local variable 'local'}}
  r.id = 1;       // expected-note {{later used here}}
}

void through_a_conditional(bool cond) {
  Node *p1, *p2, *reborrow;
  int sink;
  {
    Node a, b;
    p1 = &a;        // expected-warning {{local variable 'a' does not live long enough}}
    p2 = &b;        // expected-warning {{local variable 'b' does not live long enough}}
  }                 // expected-note 2 {{destroyed here}}
  reborrow = &*(cond ? p1 : p2);   // no-warning: reborrow only.
  sink = (cond ? p1 : p2)->id;     // expected-note 2 {{later used here}}
  (cond ? p1 : p2)->id = 1;
  (void)reborrow; (void)sink;
}

// Opaque code may dereference what it is handed, so every argument is a use --
// including when there is no FunctionDecl to inspect.
namespace opaque_callees {
void (*g_fp)(Node *);
struct Callable { void m(Node *); };

void through_function_pointer(void (*fp)(Node *)) {
  Node *p;
  {
    Node local;
    p = &local;   // expected-warning {{local variable 'local' does not live long enough}}
  }               // expected-note {{local variable 'local' is destroyed here}}
  fp(p);          // expected-note {{later used here}}
}

void through_global_function_pointer() {
  Node *p;
  {
    Node local;
    p = &local;   // expected-warning {{local variable 'local' does not live long enough}}
  }               // expected-note {{local variable 'local' is destroyed here}}
  g_fp(p);        // expected-note {{later used here}}
}

void through_pointer_to_member(Callable &c, void (Callable::*pmf)(Node *)) {
  Node *p;
  {
    Node local;
    p = &local;   // expected-warning {{local variable 'local' does not live long enough}}
  }               // expected-note {{local variable 'local' is destroyed here}}
  (c.*pmf)(p);    // expected-note {{later used here}}
}

// A view has no lvalue-to-rvalue conversion of its own, so the argument rule is
// the only thing covering it.
void view_through_function_pointer(void (*fp)(View)) {
  View v;
  {
    MyObj local;
    v = local;    // expected-warning {{local variable 'local' does not live long enough}}
  }               // expected-note {{local variable 'local' is destroyed here}}
  fp(v);          // expected-note {{later used here}}
}

#ifdef __cpp_exceptions
void through_throw() {
  Node *p;
  {
    Node local;
    p = &local;   // expected-warning {{local variable 'local' does not live long enough}}
  }               // expected-note {{local variable 'local' is destroyed here}}
  throw p;        // expected-note {{later used here}}
}
#endif

void through_inline_asm() {
  Node *p;
  {
    Node local;
    p = &local;   // expected-warning {{local variable 'local' does not live long enough}}
  }               // expected-note {{local variable 'local' is destroyed here}}
  asm volatile("" :: "r"(p)); // expected-note {{later used here}}
}

void through_placement_new() {
  Node *p;
  {
    Node local;
    p = &local;          // expected-warning {{local variable 'local' does not live long enough}}
  }                      // expected-note {{local variable 'local' is destroyed here}}
  new (p) Node;          // expected-note {{later used here}}
}

// Unlike `p++` on a raw pointer, a class iterator's operator++ is a call.
void class_iterator_increment_is_a_use() {
  std::vector<int> v;
  auto it = v.begin();
  {
    std::vector<int> local;
    it = local.begin(); // expected-warning {{local variable 'local' does not live long enough}} \
                        // expected-note {{result of call to 'begin' aliases the storage of local variable 'local' because the implicit object parameter is inferred as lifetimebound}}
  }                     // expected-note {{local variable 'local' is destroyed here}}
  it++;                 // expected-note {{later used here}}
}

// Reading the dangling value and then overwriting it is still a use; the read
// happens first.
Node *ident(Node *);
void read_then_overwrite() {
  Node *p;
  {
    Node local;
    p = &local;   // expected-warning {{local variable 'local' does not live long enough}}
  }               // expected-note {{local variable 'local' is destroyed here}}
  p = ident(p);   // expected-note {{later used here}}
}
} // namespace opaque_callees

// Reads with no lvalue-to-rvalue conversion in the AST.
namespace class_reads {
struct Holder { View v; };
struct Base { virtual ~Base(); };
struct Derived : Base {};

void copy_view_from_field() {
  Holder *h;
  {
    Holder local;
    h = &local;   // expected-warning {{local variable 'local' does not live long enough}}
  }               // expected-note {{local variable 'local' is destroyed here}}
  View v = h->v;  // expected-note {{later used here}}
  (void)v;
}

void assign_view_from_deref() {
  View *pv;
  View v;
  {
    View local;
    pv = &local;  // expected-warning {{local variable 'local' does not live long enough}}
  }               // expected-note {{local variable 'local' is destroyed here}}
  v = *pv;        // expected-note {{later used here}}
}

void dynamic_cast_reads_the_object() {
  Base *b;
  {
    Derived local;
    b = &local;   // expected-warning {{local variable 'local' does not live long enough}}
  }               // expected-note {{local variable 'local' is destroyed here}}
  Derived *d = dynamic_cast<Derived *>(b); // expected-note {{later used here}}
  (void)d;
}

void typeid_reads_the_object() {
  Base *b;
  {
    Derived local;
    b = &local;   // expected-warning {{local variable 'local' does not live long enough}}
  }               // expected-note {{local variable 'local' is destroyed here}}
  (void)typeid(*b); // expected-note {{later used here}}
}

void bit_cast_reads_its_operand() {
  __INTPTR_TYPE__ *p;
  {
    __INTPTR_TYPE__ local = 0;
    p = &local;   // expected-warning {{local variable 'local' does not live long enough}}
  }               // expected-note {{local variable 'local' is destroyed here}}
  int *q = __builtin_bit_cast(int *, *p); // expected-note {{later used here}}
  (void)q;
}

void asm_inout_operand_is_read() {
  Node *p;
  {
    Node local;
    p = &local;   // expected-warning {{local variable 'local' does not live long enough}}
  }               // expected-note {{local variable 'local' is destroyed here}}
  asm volatile("" : "+r"(p)); // expected-note {{later used here}}
}
} // namespace class_reads
} // namespace what_is_a_use

namespace DowncastTests {

struct Base {};
struct Derived : Base {};
Derived *DowncastReturnsStackAddress() {
  Derived d;
  Base *b = &d;                     // expected-warning {{stack memory associated with local variable 'd' is returned}}
  return static_cast<Derived *>(b); // expected-note {{returned here}}
}

// A downcast that does not outlive the pointee is fine.
void use(Derived *);
void DowncastWithinScopeIsOk() {
  Derived d;
  Base *b = &d;
  use(static_cast<Derived *>(b)); // ok
}

struct RefBase {};
struct RefDerived : RefBase {};
RefDerived *DowncastReferenceReturnsStackAddress() {
  RefDerived d;
  RefBase &b = d; // expected-warning {{stack memory associated with local variable 'd' is returned}}
  RefDerived &r = static_cast<RefDerived &>(b);
  return &r;      // expected-note {{returned here}}
}

void use(Derived &);
void DowncastReferenceWithinScopeIsOk() {
  Derived d;
  Base &b = d;
  use(static_cast<Derived &>(b)); // ok
}

struct PolyBase { virtual ~PolyBase(); };
struct PolyDerived : PolyBase {};
PolyDerived *DynamicDowncastReturnsStackAddress() {
  PolyDerived d;
  PolyBase *b = &d;                       // expected-warning {{stack memory associated with local variable 'd' is returned}}
  return dynamic_cast<PolyDerived *>(b);  // expected-note {{returned here}}
}

PolyDerived *DynamicDowncastReferenceReturnsStackAddress() {
  PolyDerived d;
  PolyBase &b = d;                        // expected-warning {{stack memory associated with local variable 'd' is returned}}
  return &dynamic_cast<PolyDerived &>(b); // expected-note {{returned here}}
}

void *DynamicCastToVoidReturnsStackAddress() {
  PolyDerived d;
  PolyBase *b = &d;                       // expected-warning {{stack memory associated with local variable 'd' is returned}}
  return dynamic_cast<void *>(b);         // expected-note {{returned here}}
}

void use(PolyDerived *);
void DynamicDowncastUseAfterFree() {
  PolyBase *b = new PolyDerived;          // expected-warning {{allocated object does not live long enough}}
  PolyDerived *d = dynamic_cast<PolyDerived *>(b); // expected-note {{local variable 'b' aliases the storage of allocated object}}
  delete b;                               // expected-note {{allocated object is freed here}}
  use(d);                                 // expected-note {{later used here}}
}

void DynamicDowncastWithinScopeIsOk() {
  PolyDerived d;
  PolyBase *b = &d;
  use(dynamic_cast<PolyDerived *>(b)); // ok
}

struct PolyBase2 { virtual ~PolyBase2(); };
struct PolyBoth : PolyBase, PolyBase2 {};
PolyBase2 *DynamicCrossCastReturnsStackAddress() {
  PolyBoth x;
  PolyBase *b = &x;                      // expected-warning {{stack memory associated with local variable 'x' is returned}}
  return dynamic_cast<PolyBase2 *>(b);   // expected-note {{returned here}}
}

// The origin shapes differ, so the borrow is dropped.
struct [[gsl::Pointer]] PolyView : PolyBase {};
void DynamicCastShapeMismatch(PolyBase *b) {
  (void)dynamic_cast<PolyView *>(b);
}

} // namespace DowncastTests

namespace DifferentOriginShapes {

struct [[gsl::Pointer]] GslBase {};
struct [[gsl::Pointer]] GslDerived : GslBase {};

GslDerived *MatchingAnnotationsStillDetected() {
  GslDerived d;
  GslBase *b = &d;                     // expected-warning {{stack memory associated with local variable 'd' is returned}}
  return static_cast<GslDerived *>(b); // expected-note {{returned here}}
}

// Base is a gsl::Pointer but the derived is not.
// They have different origin shapes, thus the borrow is dropped, thus no dangling is reported.
struct [[gsl::Pointer]] GslOnlyBase {};
struct PlainFromGsl : GslOnlyBase {};

PlainFromGsl *BaseAnnotatedMismatchDropsBorrow() {
  PlainFromGsl d;
  GslOnlyBase *b = &d;                   // FN: See comment above.
  return static_cast<PlainFromGsl *>(b); // no note
}

// Mismatch the other way: derived is a gsl::Pointer, base is not.
// Same outcome.
struct PlainBase2 {};
struct [[gsl::Pointer]] GslOnlyDerived : PlainBase2 {};

GslOnlyDerived *DerivedAnnotatedMismatchDropsBorrow() {
  GslOnlyDerived d;
  PlainBase2 *b = &d;                      // FN: See comment above.
  return static_cast<GslOnlyDerived *>(b); // no note
}
} // namespace DifferentOriginShapes

const int &passthrough(const int &x [[clang::lifetimebound]]);

// A borrow captured into the implicit object via
// [[clang::lifetime_capture_by_this]] that outlives the captured local is
// caught at the capturing method's exit.
struct CaptureByThis {
  int member;
  const int *p;
  void store(const int &x [[clang::lifetime_capture_by_this]]);
  void captures_dangling_local() {
    int local = 0;
    store(local); // expected-warning {{local variable 'local' does not live long enough}}
  }               // expected-note {{local variable 'local' is destroyed here}} expected-note {{later used here}}
  void captures_through_alias_chain() {
    int local = 0;
    const int &r = passthrough(local); // expected-warning {{local variable 'local' does not live long enough}} \
                                       // expected-note {{result of call to 'passthrough' aliases the storage of local variable 'local' because parameter 'x' is marked as lifetimebound}}
    store(passthrough(r));             // expected-note {{result of call to 'passthrough' aliases the storage of local variable 'local'}}
  } // expected-note {{local variable 'local' is destroyed here}} expected-note {{later used here}}
  void captures_in_nested_scope() {
    {
      int local = 0;
      store(local); // expected-warning {{local variable 'local' does not live long enough}}
    }               // expected-note {{local variable 'local' is destroyed here}}
  }                 // expected-note {{later used here}}
  // Negative: capturing a caller-scoped reference into `this` does not dangle.
  void captures_caller_ref(const int &caller_ref) {
    store(caller_ref);
  }
  // Negative: capturing a member (same lifetime as the object) does not dangle.
  void captures_member() {
    store(member);
  }
  // Negative: the object is being destroyed, so nothing outlives the local.
  ~CaptureByThis() {
    int local = 0;
    store(local);
  }
};

// A destructor or cleanup callback run at scope exit may read the borrows the
// object holds.
namespace ScopeExitUse {
struct [[gsl::Pointer]] Ref {
  std::string_view sv;
  Ref() = default;
  Ref &operator=(std::string_view s [[clang::lifetime_capture_by_this]]);
  ~Ref();
};

void dtor_reverse_order() {
  Ref r;
  std::string backing;
  r = backing; // expected-warning {{local variable 'backing' does not live long enough}}
} // expected-note {{local variable 'backing' is destroyed here}} expected-note {{later used by the destructor of 'r' at scope exit}}

void dtor_safe_order() {
  std::string backing;
  Ref r;
  r = backing;
}

struct [[gsl::Pointer]] TrivialRef {
  std::string_view sv;
  TrivialRef &operator=(std::string_view s [[clang::lifetime_capture_by_this]]);
};
void trivial_dtor_no_use() {
  TrivialRef r;
  std::string backing;
  r = backing;
}

void cleanup_ref(Ref *r);
void cleanup_reverse_order() {
  Ref g __attribute__((cleanup(cleanup_ref)));
  std::string backing;
  g = backing; // expected-warning {{local variable 'backing' does not live long enough}}
} // expected-note {{local variable 'backing' is destroyed here}} expected-note {{later used by the cleanup function of 'g' at scope exit}}

void cleanup_safe_order() {
  std::string backing;
  Ref g __attribute__((cleanup(cleanup_ref)));
  g = backing;
}

// The closure is not a gsl::Pointer, but destroying it runs ~Ref().
void closure_dtor_reads_captured_borrow() {
  std::function<void()> fn = [] {};
  std::string backing;
  Ref r;
  r = backing; // expected-warning {{local variable 'backing' does not live long enough}}
  fn = [r] {}; // expected-note {{local variable 'r' aliases the storage of local variable 'backing'}}
} // expected-note {{local variable 'backing' is destroyed here}} expected-note {{later used by the destructor of 'fn' at scope exit}}

// The explicit use and the destructor use of `r` meet after the if.
void explicit_or_destructor_use(bool b) {
  Ref r;
  std::string backing;
  r = backing; // expected-warning {{local variable 'backing' does not live long enough}}
  if (b)
    use(r);
} // expected-note {{local variable 'backing' is destroyed here}} expected-note {{later used by the destructor of 'r' at scope exit}}
} // namespace ScopeExitUse
