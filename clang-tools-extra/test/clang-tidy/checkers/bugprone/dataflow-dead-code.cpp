// RUN: %check_clang_tidy %s bugprone-dataflow-dead-code %t

#define DISABLED(...) \
  do { \
    if (false) { \
      int x = 0; \
    } \
  } while (false)

void foo() {}
void bar() {}

void testSimple(bool x) {
  if (x) {
    foo();
  } else {
    bar();
  }
}

void testConstantCondition() {
  bool x = true;
  if (true == x || false) {
    int a = 1;
  } else {
    int b = 2;
    // CHECK-MESSAGES: :[[@LINE-1]]:5: warning: unreachable code [bugprone-dataflow-dead-code]
  }
}

void testEarlyReturn(bool x) {
  if (x) {
    return;
  }

  if (x) {
    foo();
    // CHECK-MESSAGES: :[[@LINE-1]]:5: warning: unreachable code [bugprone-dataflow-dead-code]
  }
}

void testPathSensitivity(bool x) {
  if (x) {
    x = false;
  }

  if (x) {
    foo();
    // CHECK-MESSAGES: :[[@LINE-1]]:5: warning: unreachable code [bugprone-dataflow-dead-code]
  } else {
    bar();
  }
}

void testCorrelatedVariables(bool x, bool y) {
  if (x) {
    y = true;
  } else {
    y = false;
  }

  if (x && !y) {
    foo();
    // CHECK-MESSAGES: :[[@LINE-1]]:5: warning: unreachable code [bugprone-dataflow-dead-code]
  } else {
    bar();
  }
}

void testPointerModification() {
  bool flag = true;
  bool *ptr = &flag;
  *ptr = false;
  if (flag) {
    foo();
    // CHECK-MESSAGES: :[[@LINE-1]]:5: warning: unreachable code [bugprone-dataflow-dead-code]
  }
}

void testMacro() {
  DISABLED("macro");
  // CHECK-MESSAGES: :[[@LINE-1]]:3: warning: unreachable code [bugprone-dataflow-dead-code]
}

int testNoCompoundStmt() {
  bool x = true;
  if (x)
    return 1;
  else
    return 2;
  // CHECK-MESSAGES: :[[@LINE-1]]:5: warning: unreachable code [bugprone-dataflow-dead-code]
}

void testConditionalModificationAnd(bool x, bool y) {
  if (x && y) {
    x = false;
  }

  if (x && y) {
    foo();
    // CHECK-MESSAGES: :[[@LINE-1]]:5: warning: unreachable code [bugprone-dataflow-dead-code]
  } else {
    bar();
  }
}

void testConditionalModificationOr(bool x, bool y) {
  if (x || y) {
    x = false;
  }

  if (x && y) {
    foo();
    // CHECK-MESSAGES: :[[@LINE-1]]:5: warning: unreachable code [bugprone-dataflow-dead-code]
  } else {
    bar();
  }
}

void testBranchInversionNoWarning(bool x) {
  if (x) {
    x = false;
  } else {
    x = true;
  }

  if (x) {
    foo();
  } else {
    bar();
  }
}

void testInfiniteLoopAndDoWhile(bool cond) {
  do {
    foo();
  } while (false);

  for (;;) {
    if (cond) {
      return;
    }
  }
}
