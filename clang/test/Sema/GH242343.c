// RUN: %clang_cc1 -triple x86_64-pc-linux -fsyntax-only -verify %s

// The weakref argument below is one raw 0x01 byte; escapes are not allowed here.
extern void B(void);
static __typeof(B) A __attribute__((__weakref__(""))); // expected-error {{'__weakref__' attribute requires a non-empty symbol name}}

static __typeof(B) a1 __attribute__((weakref(""))); // expected-error {{'weakref' attribute requires a non-empty symbol name}}
void a2(void) __attribute__((alias(""))); // expected-error {{'alias' attribute requires a non-empty symbol name}}
void a3(void) __attribute__((ifunc(""))); // expected-error {{'ifunc' attribute requires a non-empty symbol name}}
static __typeof(B) a4 __attribute__((weakref("B")));
