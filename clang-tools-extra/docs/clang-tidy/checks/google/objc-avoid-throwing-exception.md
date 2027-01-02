```{title} clang-tidy - google-objc-avoid-throwing-exception
```

# google-objc-avoid-throwing-exception

Finds `@throw` statements in Objective-C files.

For the same reason as in the Google C++ Style Guide section
[Exceptions](https://google.github.io/styleguide/cppguide.html#Exceptions),
we prefer not throwing exceptions from Objective-C code.

Instead, prefer passing in `NSError **` and return `BOOL` to indicate
success or failure.

A counterexample:

```objc
- (void)readFile {
  if ([self isError]) {
    @throw [NSException exceptionWithName:...];
  }
}
```

Instead, returning an error via `NSError **` is preferred:

```objc
- (BOOL)readFileWithError:(NSError **)error {
  if ([self isError]) {
    *error = [NSError errorWithDomain:...];
    return NO;
  }
  return YES;
}
```

This check corresponds to the Google Objective-C Style Guide section
[Avoid Throwing Exceptions](https://google.github.io/styleguide/objcguide.html#avoid-throwing-exceptions).
