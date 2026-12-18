// RUN: %clang_cc1 -std=c++11 -fsyntax-only -verify=expected,sema %s
// RUN: %clang_cc1 -std=c++23 -fsyntax-only -verify=expected,sema %s
// RUN: %clang_cc1 -std=c++23 -E -verify=expected %s
// RUN: %clang_cc1 -std=c++26 -E -verify=expected %s
// RUN: %clang_cc1 -std=c++26 -fsyntax-only -verify=expected,sema %s
// RUN: %clang_cc1 -std=c++23 -x assembler-with-cpp -E -verify=asm %s

// A C++ standard can be selected while preprocessing assembly.
// asm-no-diagnostics

// P2621R2 (DR): Invalid escape sequences and UCNs in character and string
// literals prevent them from forming preprocessing tokens in phase 3, making
// the leading quote a stray single-character preprocessing token (ill-formed),
// even inside unused macros or macro arguments that are only stringified.

// Unused macros with invalid character literals.
#define CHAR_N '\N'          // expected-error {{expected '{' after '\N' escape sequence}}
#define CHAR_N_EMPTY '\N{}'  // expected-error {{delimited escape sequence cannot be empty}}
#define CHAR_N_UNCLOSED '\N{LOTUS' // expected-error {{incomplete universal character name}}
#define CHAR_O '\o'          // expected-error {{expected '{' after '\o' escape sequence}}
#define CHAR_O_EMPTY '\o{}'  // expected-error {{delimited escape sequence cannot be empty}}
#define CHAR_O_UNCLOSED '\o{12' // expected-error {{expected '}'}}
#define CHAR_O_INVALID '\o{8}'  // expected-error {{invalid digit '8' in escape sequence}}
#define CHAR_X '\x'          // expected-error {{\x used with no following hex digits}}
#define CHAR_X_EMPTY '\x{}'  // expected-error {{delimited escape sequence cannot be empty}}
#define CHAR_X_UNCLOSED '\x{12' // expected-error {{expected '}'}}
#define CHAR_X_INVALID '\x{g}'  // expected-error {{invalid digit 'g' in escape sequence}}
#define CHAR_U4_NONE '\u'    // expected-error {{\u used with no following hex digits}}
#define CHAR_U4_SHORT '\u12' // expected-error {{incomplete universal character name}}
#define CHAR_U4_EMPTY '\u{}' // expected-error {{delimited escape sequence cannot be empty}}
#define CHAR_U4_UNCLOSED '\u{12' // expected-error {{expected '}'}}
#define CHAR_U4_INVALID '\u{g}'  // expected-error {{invalid digit 'g' in escape sequence}}
#define CHAR_U8_NONE '\U'    // expected-error {{\U used with no following hex digits}}
#define CHAR_U8_SHORT '\U000123' // expected-error {{incomplete universal character name}}
#define CHAR_NON_BASIC '\é'  // expected-warning {{unknown escape sequence '\xC3'}}

// Unused macros with invalid string literals (including prefixes and ud-suffix).
#define STR_N "\N"           // expected-error {{expected '{' after '\N' escape sequence}}
#define STR_O u8"\o"         // expected-error {{expected '{' after '\o' escape sequence}}
#define STR_X L"\x"          // expected-error {{\x used with no following hex digits}}
#define STR_U u"\u12"        // expected-error {{incomplete universal character name}}
#define STR_U8 U"\U1234"     // expected-error {{incomplete universal character name}}
#define STR_UD "\N"_s        // expected-error {{expected '{' after '\N' escape sequence}}
#define STR_NON_BASIC "\🤡" // expected-warning {{unknown escape sequence '\xF0'}}

// Escaped newline splitting an invalid escape sequence.
#define STR_SPLICE_BAD "\u\
12" // expected-error@-1 {{incomplete universal character name}}

// Escaped newline splitting a valid escape sequence.
#define STR_SPLICE_OK "\u00\
41"
#define STR_SPLICE_NAMED "\N{\
LATIN CAPITAL LETTER A}"

// Valid escapes, UCNs, conditional-escape-sequences, and raw strings in unused
// macros must not be diagnosed in phase 3.
#define VALID_SIMPLE "\'\"\?\\\a\b\f\n\r\t\v"
#define VALID_OCTAL "\0\12\377"
#define VALID_HEX "\x41\x{41}"
#define VALID_DELIM_OCTAL "\o{101}"
#define VALID_UCN "\u0041\u{41}\U00000041\N{LATIN CAPITAL LETTER A}"
#define VALID_CONDITIONAL "\e\z\m\%\8\9"
#define VALID_RAW R"(\N \o \x \u \U \🤡)"

// Clang applies P2558R2 in all C++ modes.
#define CONDITIONAL_ESCAPES "\$\@\`"
const char *escapes = CONDITIONAL_ESCAPES; // sema-warning {{unknown escape sequence '\$'}}
                                          // sema-warning@-1 {{unknown escape sequence '\@'}}
                                          // sema-warning@-2 {{unknown escape sequence '\`'}}

// Stringified macro argument is still lexed in phase 3.
#define STRINGIFY(x) #x
const char *stringified = STRINGIFY('\N'); // expected-error {{expected '{' after '\N' escape sequence}}

#ifndef __ASSEMBLER__
// FIXME: Diagnose the invalid escape only once. _Pragma lexes its operand
// again after destringizing it.
#define PRAGMA(X) _Pragma(#X)
PRAGMA(message("\N{}")) // expected-error 2 {{delimited escape sequence cannot be empty}}

// Evaluating a #if expression must not repeat the lexer's diagnostic.
#if '\x' // expected-error {{\x used with no following hex digits}}
#endif

// FIXME: Diagnose invalid escapes in skipped conditional groups.
#if 0
"\x"
#endif
#endif

// Expanded macro with invalid escape must be diagnosed only once (at phase 3).
#define USED_INVALID '\N' // expected-error {{expected '{' after '\N' escape sequence}}
#define USED_INVALID_STR "\o" // expected-error {{expected '{' after '\o' escape sequence}}

void test_used() {
  char c = USED_INVALID;
  const char *s = USED_INVALID_STR;
  // The lexer diagnoses \N and the literal parser warns about \z, each once.
  const char *mixed = "\N\z"; // expected-error {{expected '{' after '\N' escape sequence}}
                              // sema-warning@-1 {{unknown escape sequence '\z'}}
  (void)c;
  (void)s;
  (void)mixed;
}

// Token pasting with an already-diagnosed invalid literal must not emit
// duplicate diagnostics when the pasted literal is evaluated.
#define CAT(a, b) a##b
#define CAT3(a, b, c) a##b##c
int operator""_s(const char *, __SIZE_TYPE__);
int operator""_s(const wchar_t *, __SIZE_TYPE__);
void test_paste() {
  const wchar_t *p = CAT(L, "\x"); // expected-error {{\x used with no following hex digits}}
  wchar_t ch = CAT(L, '\x');       // expected-error {{\x used with no following hex digits}}
  int ud = CAT("\x", _s);          // expected-error {{\x used with no following hex digits}}
  ud = CAT3(L, "\x", _s);          // expected-error {{\x used with no following hex digits}}
  (void)p;
  (void)ch;
  (void)ud;
}

int main() {}
