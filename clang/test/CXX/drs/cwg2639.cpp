// cwg2639: 24
// RUN: split-file %s %t
// RUN: %python %t/generate.py < %t/input > %t.cpp
// RUN: cat %t/checks >> %t.cpp
// RUN: %clang_cc1 -std=c++23 -fsyntax-only -verify %t.cpp
// RUN: %clang_cc1 -std=c++23 -DCHECK_REDEF -fsyntax-only -verify=redef %t.cpp
// RUN: %clang_cc1 -std=c++23 -E %t.cpp -o %t.ii
// RUN: %python %t/check.py < %t.ii
// RUN: %clang_cc1 -std=c++23 -fsyntax-only -Werror %t.ii

//--- generate.py
import sys

data = sys.stdin.buffer.read()
sys.stdout.buffer.write(data.replace(br"\r", b"\r").replace(br"\n", b"\n"))

//--- check.py
import sys

# Check for standalone \r before reparsing normalizes it to \n.
data = sys.stdin.buffer.read()
assert b"\r" not in data.replace(b"\r\n", b"\n")

//--- input
// expected-no-diagnostics

constexpr int line_splice_lfcr() { // comment\\n\r  return 1;
  return 0;
}
static_assert(line_splice_lfcr() == 1);

constexpr int line_splice_crlf() { // comment\\r\n  return 1;
  return 0;
}
static_assert(line_splice_crlf() == 0);

/* block comment does not end at *\\n\r/ still in comment */

constexpr const char *s_crlf = R"(\r\n)";
constexpr const char *s_cr = R"(\r)";
constexpr int line_before = __builtin_LINE();
constexpr const char *s_lfcr = R"(\n\r)";
constexpr int line_after = __builtin_LINE();
static_assert(line_after - line_before == 4);
constexpr const char *s_crcrlf = R"(\r\r\n)";

#define STR(x) #x
constexpr const char *str_lfcr = STR(R"(\n\r)");

#define M R"(a\rb)"
#define M R"(a\r\nb)"
#define M R"(a\nb)"
#define M2 R"(a\n\rb)"
#define M2 R"(a\n\nb)"

#ifdef CHECK_REDEF
// redef-note@+1 {{previous definition is here}}
#define M3 R"(a\n\rb)"
// redef-warning@+1 {{'M3' macro redefined}}
#define M3 R"(a\nb)"
#endif

//--- checks
static_assert(s_crlf[0] == '\n' && s_crlf[1] == '\0');
static_assert(s_cr[0] == '\n' && s_cr[1] == '\0');
static_assert(s_lfcr[0] == '\n' && s_lfcr[1] == '\n' && s_lfcr[2] == '\0');
static_assert(s_crcrlf[0] == '\n' && s_crcrlf[1] == '\n' && s_crcrlf[2] == '\0');
static_assert(str_lfcr[3] == '\n' && str_lfcr[4] == '\n' && str_lfcr[5] == ')');
