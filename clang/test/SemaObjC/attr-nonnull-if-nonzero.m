// RUN: %clang_cc1 -fblocks -fsyntax-only -verify -Wno-objc-root-class %s

@interface Buffer
- (void)append:(const void *)bytes length:(unsigned long)length __attribute__((nonnull_if_nonzero(1, 2)));
+ (void)fill:(int)count with:(Buffer *)object __attribute__((nonnull_if_nonzero(2, 1)));
- (void)read:(void *)items size:(unsigned long)size count:(unsigned long)count __attribute__((nonnull_if_nonzero(1, 2, 3)));
- (void)bounds:(const void *)bytes __attribute__((nonnull_if_nonzero(1, 2))); // expected-error {{'nonnull_if_nonzero' attribute parameter 2 is out of bounds}}
- (void)bounds:(void *)items size:(unsigned long)size __attribute__((nonnull_if_nonzero(1, 2, 3))); // expected-error {{'nonnull_if_nonzero' attribute parameter 3 is out of bounds}}
- (void)notPointer:(int)bytes length:(unsigned long)length __attribute__((nonnull_if_nonzero(1, 2))); // expected-error {{'nonnull_if_nonzero' attribute only applies to pointer arguments}}
@end

void with_block(void (^block)(void), int count) __attribute__((nonnull_if_nonzero(1, 2)));

void test(Buffer *buffer, const void *bytes,
          void (^callback)(void *p, int n) __attribute__((nonnull_if_nonzero(1, 2)))) {
  [buffer append:0 length:0];
  [buffer append:0 length:8]; // expected-warning {{null passed to a callee that requires a non-null argument}}
  [buffer append:bytes length:8];
  [Buffer fill:0 with:0];
  [Buffer fill:1 with:0]; // expected-warning {{null passed to a callee that requires a non-null argument}}
  [Buffer fill:1 with:buffer];
  [buffer read:0 size:0 count:8];
  [buffer read:0 size:4 count:0];
  [buffer read:0 size:4 count:8]; // expected-warning {{null passed to a callee that requires a non-null argument}}

  with_block(0, 0);
  with_block(0, 1); // expected-warning {{null passed to a callee that requires a non-null argument}}
  callback(0, 0);
  callback(0, 1); // expected-warning {{null passed to a callee that requires a non-null argument}}
}
