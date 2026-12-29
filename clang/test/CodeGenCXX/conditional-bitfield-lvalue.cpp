// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -std=gnu++17 -fcxx-exceptions -fexceptions -emit-llvm -o - %s | FileCheck %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -std=gnu++17 -fcxx-exceptions -fexceptions -fexperimental-overflow-behavior-types -DUBSAN_OVERFLOW_TYPES -fsanitize=implicit-bitfield-conversion,implicit-signed-integer-truncation,implicit-unsigned-integer-truncation,null -emit-llvm -o - %s | FileCheck %s --check-prefix=UBSAN
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -std=gnu++17 -fcxx-exceptions -fexceptions -O2 -emit-llvm -o - %s | FileCheck %s --check-prefix=OPT
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -std=gnu++17 -fcxx-exceptions -fexceptions -DERRORS -emit-llvm-only -verify %s

struct S {
  int x : 5;
  int y : 9;
  int z : 7;
};
struct Small {
  int x : 5;
  char pad;
};
struct Big { int y : 25; };

extern "C" {
// The pointer alone doesn't identify which bits to replace.
// CHECK-LABEL: define{{.*}} @issue_14181(
// CHECK: %cond.tag = phi i32 [ 0, %cond.true ], [ 1, %cond.false ]
// CHECK: %cond = phi ptr
// CHECK: switch i32 %cond.tag, label %[[Y:.*]] [
// CHECK: i32 0, label %[[X:.*]]
// CHECK: [[X]]:
// CHECK: and i32 %bf.load, -32
// CHECK: or i32 %bf.clear, 4
// CHECK: store i32 %bf.set, ptr %cond
// CHECK: [[Y]]:
// CHECK: and i32 %bf.load{{.*}}, -16353
// CHECK: or i32 %bf.clear{{.*}}, 128
// CHECK: store i32 %bf.set{{.*}}, ptr %cond
void issue_14181(bool c, S &a) { (c ? a.x : a.y) = 4; }

// CHECK-LABEL: define{{.*}} @same_bf(
// CHECK: [[A:%.*]] = load ptr, ptr %a.addr
// CHECK: [[B:%.*]] = load ptr, ptr %b.addr
// CHECK: %cond = phi ptr [ [[A]], %cond.true ], [ [[B]], %cond.false ]
// CHECK: store i32 %bf.set{{.*}}, ptr %cond
void same_bf(bool c, S &a, S &b) { (c ? a.x : b.x) = 4; }

// CHECK-LABEL: define{{.*}} @diff_storage(
// CHECK: load i8, ptr %cond
// CHECK: store i8 %{{.*}}, ptr %cond
// CHECK: load i32, ptr %cond
// CHECK: store i32 %{{.*}}, ptr %cond
void diff_storage(bool c, Small &a, Big &b) { (c ? a.x : b.y) = 4; }

// CHECK-LABEL: define{{.*}} @mixed_bf_simple(
// CHECK: [[V:%.*]] = load i32, ptr %v.addr
// CHECK: store i8 %{{.*}}, ptr %cond
// CHECK: %bf.result.shl = shl i8 %bf.value, 3
// CHECK: %bf.result.ashr = ashr i8 %bf.result.shl, 3
// CHECK: [[FIELD:%.*]] = sext i8 %bf.result.ashr to i32
// CHECK: store i32 [[V]], ptr %cond
// CHECK: [[RESULT:%.*]] = phi i32 [ [[FIELD]], %{{.*}} ], [ [[V]], %{{.*}} ]
// CHECK: ret i32 [[RESULT]]
int mixed_bf_simple(bool c, Small &a, int &b, int v) {
  return (c ? a.x : b) = v;
}

// CHECK-LABEL: define{{.*}} @mixed_volatile(
// CHECK: load volatile i8, ptr %cond
// CHECK: store volatile i8 %{{.*}}, ptr %cond
// CHECK-NOT: load volatile
// CHECK: store volatile i32 4, ptr %cond
// CHECK-NOT: load volatile
// CHECK: ret void
void mixed_volatile(bool c, volatile Small &a, volatile int &b) {
  (c ? a.x : b) = 4;
}

// A used volatile assignment must reload the selected arm after the store.
// CHECK-LABEL: define{{.*}} @volatile_result(
// CHECK: store volatile i8
// CHECK: store volatile i32
// CHECK: load volatile i8
// CHECK: [[FIELD:%.*]] = sext i8 {{.*}} to i32
// CHECK: [[PLAIN:%.*]] = load volatile i32
// CHECK: [[RES:%.*]] = phi i32 [ [[FIELD]], %{{.*}} ], [ [[PLAIN]], %{{.*}} ]
// CHECK: ret i32 [[RES]]
int volatile_result(bool c, volatile Small &a, volatile int &b, int v) {
  return (c ? a.x : b) = v;
}

// Keep the conditions dynamic during CodeGen. After inlining, check the
// expression results and the entire destination, including untouched fields.
static bool nested(bool outer, bool inner, int expected, int x, int y, int z,
                   int plain) {
  S s = {1, 2, 3};
  int n = 4;
  int result = (outer ? (inner ? s.x : s.y) : (inner ? s.z : n)) = 95;
  return result == expected && s.x == x && s.y == y && s.z == z && n == plain;
}

// OPT-LABEL: define{{.*}} @check_nested(
// OPT: ret i1 true
bool check_nested() {
  // 95 becomes -1 in five signed bits and -33 in seven.
  return nested(true, true, -1, -1, 2, 3, 4) &&
         nested(true, false, 95, 1, 95, 3, 4) &&
         nested(false, true, -33, 1, 2, -33, 4) &&
         nested(false, false, 95, 1, 2, 3, 95);
}

static bool updates(bool c) {
  S s = {15, 14, 3};
  int old = (c ? s.x : s.y)++;
  int next = ++(c ? s.x : s.y);
  int sum = (c ? s.x : s.y) += 31;
  if (c)
    return old == 15 && next == -15 && sum == -16 && s.x == -16 && s.y == 14;
  return old == 14 && next == 16 && sum == 47 && s.x == 15 && s.y == 47;
}

// OPT-LABEL: define{{.*}} @check_updates(
// OPT: ret i1 true
bool check_updates() { return updates(true) && updates(false); }

static bool chained(bool c) {
  S s = {7, 8, 9};
  int trace = 0;
  auto record = [&](int digit) {
    trace = 10 * trace + digit;
    return digit;
  };
  // C++17: both right operands precede the condition and only one arm runs.
  (((record(3), c) ? (record(4), s.x) : (record(5), s.y)) = record(2)) +=
      record(1);
  if (c)
    return trace == 1234 && s.x == 3 && s.y == 8;
  return trace == 1235 && s.x == 7 && s.y == 3;
}

// OPT-LABEL: define{{.*}} @check_chained(
// OPT: ret i1 true
bool check_chained() { return chained(true) && chained(false); }

// The GNU common operand is loaded for the test and reused as an lvalue.
static bool elvis(bool c) {
  S s = {0, 2, 3};
  int calls = 0;
  ((++calls, c ? s.x : s.y) ?: s.z) = 4;
  return calls == 1 && s.x == 0 && s.y == (c ? 2 : 4) && s.z == (c ? 4 : 3);
}

// OPT-LABEL: define{{.*}} @check_elvis(
// OPT: ret i1 true
bool check_elvis() { return elvis(true) && elvis(false); }

// A branch out of the statement expression shares a cleanup with the
// assignment. Spilling the address and tag must not split the PHI group.
struct Guard {
  int &count;
  ~Guard() { ++count; }
};
static void assign(bool c, bool skip, S &s, int &count) {
  ((void)Guard{count}, ({ if (skip) return; c; }) ? s.x : s.y) = 5;
}

// OPT-LABEL: define{{.*}} @check_cleanup(
// OPT: ret i1 true
bool check_cleanup() {
  S s = {1, 2, 3};
  int count = 0;
  assign(true, true, s, count);
  if (count != 1 || s.x != 1 || s.y != 2)
    return false;
  assign(false, false, s, count);
  return count == 2 && s.x == 1 && s.y == 5;
}

// CHECK-LABEL: define{{.*}} @with_throw(
// CHECK: call void @__cxa_throw
// CHECK-NOT: %cond.tag
// CHECK: store i32 %bf.set,
void with_throw(bool c, S &a) { (c ? a.x : throw 1) = 4; }

// asm goto inserts indirect-destination stores before an existing branch.
// CHECK-LABEL: define{{.*}} @asm_goto(
// CHECK: callbr { i32, i32 } asm "", "=r,=r,0,!i{{.*}}"(i32 %{{.*}})
// CHECK: to label %asm.fallthrough [label %done.split]
// CHECK: asm.fallthrough:
// CHECK: switch i32 %cond.tag,
// CHECK: done.split:
// CHECK: switch i32 %cond.tag,
// CHECK: store i32 %{{.*}}, ptr %{{.*}}
// CHECK: br label %done
void asm_goto(bool c, S &a, int &out) {
  asm goto("" : "+r"(c ? a.x : a.y), "=r"(out) ::: done);
done:;
}

// Check *p, not the earlier member access through s.
// UBSAN-LABEL: define{{.*}} @ubsan_null(
// UBSAN: switch i32 %cond.tag, label %[[PLAIN:.*]] [
// UBSAN: [[PLAIN]]:
// UBSAN: icmp ne ptr %cond, null
// UBSAN: call void @__ubsan_handle_type_mismatch_v1
// UBSAN: call void @__ubsan_handle_implicit_conversion{{.*}}i64 100, i64 4
void ubsan_null(bool c, S *s, int *p) { (c ? s->x : *p) = 100; }

struct Byte { unsigned char x : 3; };
// UBSAN-LABEL: define{{.*}} @conversions(
// Each operation must check both the three-bit store and the ordinary
// conversion. In particular the original i32 must survive the i8 cast.
// UBSAN: [[SRC:%.*]] = load i32, ptr %v.addr
// UBSAN: [[BYTE:%.*]] = trunc i32 [[SRC]] to i8
// UBSAN: [[BITS:%.*]] = and i8 [[BYTE]], 7
// UBSAN: [[EXT:%.*]] = zext i8 [[BITS]] to i32
// UBSAN: icmp eq i32 [[EXT]], [[SRC]]
// UBSAN: call void @__ubsan_handle_implicit_conversion
// UBSAN-NOT: trunc i32 [[SRC]] to i8
// UBSAN: [[EXT:%.*]] = zext i8 [[BYTE]] to i32
// UBSAN: icmp eq i32 [[EXT]], [[SRC]]
// UBSAN: call void @__ubsan_handle_implicit_conversion
// UBSAN: [[SUM:%.*]] = add nsw i32
// UBSAN: %bf.truncheck{{.*}} = icmp eq i32 {{.*}}, [[SUM]]
// UBSAN: %truncheck{{.*}} = icmp eq i32 {{.*}}, [[SUM]]
// UBSAN: [[INC:%.*]] = add i32 {{.*}}, 1
// UBSAN: %bf.truncheck{{.*}} = icmp eq i32 {{.*}}, [[INC]]
// UBSAN: [[INC:%.*]] = add i32 {{.*}}, 1
// UBSAN: %truncheck{{.*}} = icmp eq i32 {{.*}}, [[INC]]
void conversions(bool c, Byte &a, unsigned char &b, int v) {
  (c ? a.x : b) = v;
  (c ? a.x : b) += v;
  ++(c ? a.x : b);
}

struct Wide { unsigned long long x : 40, y : 41; };
// UBSAN-LABEL: define{{.*}} @wide_shift(
// UBSAN-COUNT-2: call void @__ubsan_handle_implicit_conversion{{.*}}i64 %shl,
void wide_shift(bool c, Wide &a) { (c ? a.x : a.y) <<= 1u; }

#ifdef UBSAN_OVERFLOW_TYPES
// UBSAN-LABEL: define{{.*}} @wrap_conversion(
// UBSAN-COUNT-1: call void @__ubsan_handle_implicit_conversion
// UBSAN-NOT: call void @__ubsan_handle_implicit_conversion
// UBSAN: ret void
void wrap_conversion(bool c, Byte &a, unsigned char &b,
                     int __attribute__((overflow_behavior(wrap))) v) {
  (c ? a.x : b) = v;
}

// The trap conversion already checks the narrowing before arm selection.
// UBSAN-LABEL: define{{.*}} @trap_conversion(
// UBSAN: call void @__ubsan_handle_implicit_conversion
// UBSAN: store i8 %bf.set
// UBSAN: call void @__ubsan_handle_implicit_conversion
// UBSAN-NOT: call void @__ubsan_handle_implicit_conversion
// UBSAN: ret void
void trap_conversion(bool c, Byte &a, unsigned char &b,
                     int __attribute__((overflow_behavior(trap))) v) {
  (c ? a.x : b) = v;
}
#endif

register unsigned long reg asm("rsp");
struct Word { unsigned long x : 5; };
// CHECK-LABEL: define{{.*}} @mixed_register(
// CHECK: phi ptr [ %{{.*}}, %{{.*}} ], [ poison, %{{.*}} ]
// CHECK: store i8
// CHECK: call void @llvm.write_register.i64
void mixed_register(bool c, Word &s, unsigned long v) { (c ? s.x : reg) = v; }

register unsigned long __attribute__((address_space(1))) reg_as1 asm("rsp");
// CHECK-LABEL: define{{.*}} @mixed_register_as1(
// CHECK: phi ptr addrspace(1) [ %{{.*}}, %{{.*}} ], [ poison, %{{.*}} ]
// CHECK: store i8 %{{.*}}, ptr addrspace(1) %cond
// CHECK: call void @llvm.write_register.i64
void mixed_register_as1(bool c, Word __attribute__((address_space(1))) &s,
                        unsigned long v) {
  (c ? s.x : reg_as1) = v;
}

#ifdef ERRORS
unsigned long *address(bool c, unsigned long &n) {
  // expected-error@+1 {{cannot compile this conditional operator yet}}
  return &(c ? reg : n);
}
#endif
}
