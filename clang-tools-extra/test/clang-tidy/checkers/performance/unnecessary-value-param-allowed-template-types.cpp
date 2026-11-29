// RUN: %check_clang_tidy %s performance-unnecessary-value-param %t -- \
// RUN:   -config="{CheckOptions: {performance-unnecessary-value-param.AllowedTypes: 'Allowed<Expensive>;Regexed<.*>;Expensive'}}" --

struct Expensive {
  Expensive();
  Expensive(const Expensive &);
  ~Expensive();
};

struct Other {
  Other();
  Other(const Other &);
  ~Other();
};

template <typename T> struct Allowed { T s; };
template <typename T> struct Regexed { T s; };
template <typename T> struct Guarded { T s; };

// Exact specialization in AllowedTypes: no warning.
void allowedSpecialization(Allowed<Expensive> v) { (void)v.s; }

// Same template, different argument: still warns.
void differentSpecialization(Allowed<Other> v) { (void)v.s; }
// CHECK-MESSAGES: :[[@LINE-1]]:45: warning: the parameter 'v' of type 'Allowed<Other>' is copied for each invocation but only used as a const reference; consider making it a const reference [performance-unnecessary-value-param]
// CHECK-FIXES: void differentSpecialization(const Allowed<Other>& v) { (void)v.s; }

// Regex entry containing template arguments: no warning for either argument.
void regexSpecializationA(Regexed<Expensive> v) { (void)v.s; }
void regexSpecializationB(Regexed<Other> v) { (void)v.s; }

// Regression guard: the bare entry 'Expensive' must not suppress a
// specialization that merely mentions it as an argument.
void guarded(Guarded<Expensive> v) { (void)v.s; }
// CHECK-MESSAGES: :[[@LINE-1]]:33: warning: the parameter 'v' of type 'Guarded<Expensive>' is copied for each invocation but only used as a const reference; consider making it a const reference [performance-unnecessary-value-param]
// CHECK-FIXES: void guarded(const Guarded<Expensive>& v) { (void)v.s; }

