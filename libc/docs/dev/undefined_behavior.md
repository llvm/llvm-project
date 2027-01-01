(undefined_behavior)=

# Defining Undefined Behavior

The C standard leaves behavior undefined or implementation defined in many
places. Undefined behavior is behavior for which the standard imposes no
requirements, and implementation-defined behavior is behavior that each
implementation chooses and documents. As an implementation, LLVM's libc must
provide a result for any input, including inputs for which the result is
undefined. This page provides examples of how these situations are handled in
existing code, followed by guidelines to help determine the right approach for
new situations.

## Guidelines

Most undefined behavior is outside the scope of normal use. Follow these
guidelines and the resulting code should behave predictably even in unexpected
situations.

1. Follow the standards.
   1. If there is no standard, first ask yourself if this implementation is necessary (are there users who need this functionality?). If it truly is, then match existing implementations. Creating competing designs just causes confusion (see the history of qsort_r).
2. Avoid giving an incorrect answer.
   1. In general, correct answer > correct answer (wrong format) > no answer > crash the program >>>>>>> incorrect answer.
   2. The C library is called frequently in performance critical situations, and so can't afford to do thorough error checking and correction.
   3. It also cannot give the incorrect answer for any reasonable input, since it is so foundational.
   4. This leaves crashing or address space corruption as a probable option for a libc function in an ambiguous state.
3. Don't overcomplicate undefined situations.
   1. It's better to have a slightly confusing result for an undefined input than 100 extra lines of code that are never used for a well defined input.
   2. LLVM's libc is also used for embedded systems that care a lot about code size.
   3. Unreasonable inputs can have unreasonable outputs.
4. Match other implementations when it makes sense.
   1. Every libc has to make these choices, and sometimes others have already found the right choice.
   2. Be careful, just because there is a consensus doesn't make that consensus right.
5. LLVM's libc should be consistent with itself.
   1. Similar inputs to the same function should yield similar results, even when the inputs are undefined.
   2. The same input to similar functions should also yield similar results.
   3. The same input to the same function on different platforms should yield the same result, unless there's a specific reason not to (e.g. 64 bit long vs 32 bit long).
6. Write down the decision.
   1. Every libc has to make a decision on how to handle undefined inputs. Users should be able to find what LLVM's libc does.
   2. While users shouldn't rely on undefined behavior, it shouldn't surprise them.

## Approaches

### Matching Behavior Against Existing Implementations

Existing implementations have already chosen how to handle undefined situations, and sometimes there are benefits to matching those decisions, such as in the case of atoi. The C Standard defines atoi as being equivalent to a call to strtol, with the result cast from long to int. The standard also clarifies that any input that cannot be represented as an int causes undefined behavior. For the strtol function, the standard instead defines inputs that cannot be represented in a long int as returning LONG_MAX or LONG_MIN, according to their sign. The decision of whether to cast the result from strtol or to handle integer overflow like strtol does is left to the implementation. LLVM's libc performs the raw cast, since the atoi function is fuzz tested against the implementation from glibc. By matching a known good implementation, LLVM's libc can more effectively be checked for correctness in this case.

### Simplifying Handling Invalid Inputs

When handling invalid inputs, the output should be simple to code, and simple for the user to understand. An example of this is how the printf function handles invalid conversion specifiers. A conversion specifier is a segment of the format string that starts with a %. At the end of a conversion specifier is the character that determines the behavior for the conversion, called the conversion name. As an example, the conversion specifier %d has the conversion name of d which represents an integer conversion. If the conversion name is instead an invalid character such as ? then the behavior is undefined. When passed an invalid conversion specifier like %? LLVM's libc defines the output as the raw text of the conversion specifier. This simplifies the algorithm and makes the result obvious and predictable for the user.

### Conforming to Existing Practice

There are some behaviors that are technically undefined, but are otherwise consistent across implementations, such as how printf handles length modifiers on inappropriate conversions. For each conversion name there is a list of length modifiers that can apply to it. If a length modifier is applied to a conversion specifier that it doesn't apply to, then the behavior is undefined. For most conversions, LLVM's libc ignores any length modifier that doesn't apply. As an example, a conversion of %hf would be read as an f float conversion with the h length modifier. The h length modifier doesn't apply to floating point conversions and so %hf is the same as %f. There is one exception, which is the L length modifier on integer conversions. Many libcs handle the L length modifier like the ll length modifier when applied to integer conversions, despite L only applying to float conversions in the standard. LLVM's libc follows this convention because it is a useful feature that is simple to implement and has a predictable outcome for the user.

### Interpreting the Standard's Reasoning

Often the standard will imply an intended behavior through what it states is undefined, such as in the case of printf's handling of the %% conversion. The %% conversion is used to write a % character, since it's used as the start of a conversion specifier. The standard specifies that %% must be the complete conversion specifier, and any options would make the conversion undefined. The conversion specifier %10% can therefore be interpreted as a % conversion with a width of 10, but the standard implies that this is not necessary. By making the options undefined, the standard implies a desired behavior for %% with options. The implied behavior is to ignore all options and always print %. This still leaves the behavior of `%*%` ambiguous, since the star normally consumes an argument to be used as the width. Since % conversions ignore the width, it would be reasonable to not read the argument in this case, but it would add additional complexity to the parsing logic. For that reason, the implementation in LLVM's libc will consume an argument for `%*%`, although the value is ignored. Adding additional logic for unreasonable edge cases, such as this one, is unnecessary.

### Ignoring Bug-For-Bug Compatibility

Any long running implementations will have bugs and deviations from the standard. Hyrum's Law states that “all observable behaviors of your system will be depended on by somebody” which includes these bugs. An example of a long-standing bug is glibc's scanf float parsing behavior. The behavior is specifically defined in the standard, but it isn't adhered to by all libc implementations. There is a longstanding bug in glibc where it incorrectly parses the string 100er and this caused the C standard to add that specific example to the definition for scanf. The intended behavior is for scanf, when parsing a float, to parse the longest possibly valid prefix and then accept it if and only if that complete parsed value is a float. In the case of 100er the longest possibly valid prefix is 100e but the float parsed from that string is only 100. Since there is no number after the e it shouldn't be included in the float, so scanf should return a parsing error. For LLVM's libc it was decided to follow the standard, even though glibc's version is slightly simpler to implement and this edge case is rare. Following the standard must be the first priority, since that's the goal of the library. If there is no standard, then matching another implementation (even bug-for-bug) may be necessary, but before you implement an unstandardized function first consider if anyone will actually use it at all.

## Design Decisions

### Resizable Tables for hsearch

The POSIX.1 standard does not delineate the behavior consequent to invoking hsearch or hdestroy without prior initialization of the hash table via hcreate. Furthermore, the standard does not specify the outcomes of successive invocations of hsearch absent intervening hdestroy calls. Libraries such as MUSL and Glibc do not apply checks to these scenarios, potentially leading to memory corruption or leakage. Conversely, FreeBSD's libc and Bionic automatically initialize the hash table to a minimal size if it is found uninitialized, and proceeding to destroy the table only if initialization has occurred. This approach also avoids redundant table allocation if an initialized hash table is already present. Given that the hash table starts with a minimal size, resizing becomes necessary to accommodate additional user insertions. LLVM's libc mirrors the approach of FreeBSD's libc and Bionic, owing to its enhanced robustness and user-friendliness. Notably, such resizing behavior itself aligns with POSIX.1 standards, which explicitly permit implementations to modify the capacity of the hash table.

### Path without Leading Slashs in shm_open

POSIX.1 leaves that when the name of a shared memory object does not begin with a slash, the behavior is implementation defined. In such cases, the shm_open in LLVM libc is implemented to behave as if the name began with a slash.

### Handling of NULL arguments to the 's' and 'n' format specifiers

The C standard does not specify behavior for `printf("%s", NULL)` or
`printf("%n", NULL)`. For LLVM-libc, see
{ref}`LIBC_COPT_PRINTF_NO_NULLPTR_CHECKS <printf_no_nullptr_checks>` for details.

### Unknown Math Rounding Direction

The C23 standard states that if the value of the `rnd` argument of the
`fromfp`, `ufromfp`, `fromfpx` and `ufromfpx` functions is not equal to
the value of a math rounding direction macro, the direction of rounding is
unspecified. LLVM's libc chooses to use the `FP_INT_TONEAREST` rounding
direction in this case.

### Non-const Constant Return Values

Some libc functions, like `dlerror()`, return `char *` instead of `const char *` and then tell the caller they promise not to modify this value. Any modification of this value is undefined behavior.

### Unrecognized `clockid_t` values for `pthread_rwlock_clock*` APIs

POSIX.1-2024 only demands support for `CLOCK_REALTIME` and `CLOCK_MONOTONIC`. Currently,
as in LLVM libc, if other clock ids are used, they will be treated as monotonic clocks.

### Invalid condition variable attributes for `pthread_cond_init`

POSIX.1-2024 specifies that `pthread_cond_init` returns an error number on
failure, but it does not specify the behavior when the provided
`pthread_condattr_t` contains an unsupported clock value or an unrecognized
process-shared flag. LLVM's libc returns `EINVAL` for unsupported clock values
and for process-shared flags other than `PTHREAD_PROCESS_PRIVATE` and
`PTHREAD_PROCESS_SHARED`. This returns the error number directly and does not
set `errno`.

### PThread SpinLock Destroy

POSIX.1 Issue 7 updates the spinlock destroy behavior description such that the return code for
uninitialized spinlock and invalid spinlock is left undefined. We follow the recommendation as in
POSIX.1-2024, where EINVAL is returned if the spinlock is invalid (here we only check for null pointers) or
EBUSY is returned if the spinlock is currently locked. The lock is poisoned after a successful destroy. That is,
subsequent operations on the lock object without any reinitialization will return EINVAL.

### PThread Mutex Destroy

POSIX.1 Issue 7 (2018) removed the requirement to return `EBUSY` from
`pthread_mutex_destroy`: an implementation may detect a locked mutex, and the
detection is best effort. We return `EBUSY` and leave the mutex untouched when
the futex word shows it held. The check can miss a mutex that another thread
takes right afterwards and can report one that is being released, so it only
catches a mutex that is held when the call starts. A robust mutex is destroyed
regardless, since its owner may have exited.

### Strftime

In the C Standard, it provides a list of modifiers, and the conversions these
are valid on. It also says that a modifier on an unspecified conversion is
undefined. For LLVM-libc, the conversion is treated as if the modifier isn't
there.

If a struct tm with values out of the normal range is passed, the standard says
the result is undefined. For LLVM-libc, the result may be either the normalized
value (e.g. weekday % 7) or the actual, out of range value. For any numeric
conversion where the result is just printing a value out of the struct
(e.g. "%w" prints the day of the week), no normalization occurs ("%w" on a
tm_wday of 32 prints "32"). For any numeric conversion where the value is
calculated (e.g. "%u" prints the day of the week, starting on monday), the
value is normalized (e.g. "%u" on a tm_wday of 32 prints "4"). For conversions
that result in strings, passing an out of range value will result in "?".

Posix adds padding support to strftime, but says "the default padding character
is unspecified." For LLVM-libc, the default padding character is ' ' (space)
for all string-type conversions and '0' for integer-type conversions. Composite
conversions pass the padding to the first (leftmost) conversion. In practice
this is always a numeric conversion, so it pads with '0'. For the purposes of
padding, composite conversions also assume the non-leading conversions have
valid inputs and output their expected number of characters. For %c this means
that the padding will be off if the year is outside of the range -999 to 9999.

The %e conversion is padded with spaces by default, but pads with 0s if the '0'
flag is set.

Posix also adds flags and a minimum field width, but leaves unspecified what
happens for most combinations of these. For LLVM-libc:
An unspecified minimum field width defaults to 0.
More specific flags take precedence over less specific flags (i.e. '+' takes precedence over '0')
Any conversion with a minimum width is padded with the padding character until it is at least as long as the minimum width.
Modifiers are applied, then the result is padded if necessary.
Any composite conversion will pass along all flags to the component conversions.

### a64l and l64a

These functions convert to and from a posix-specified base64 encoding. There are
a few cases left undefined. For a64l, the behavior is undefined if the input
pointer (s) is a null pointer. For LLVM-libc this will cause a null pointer
dereference. It's also undefined if the input pointer to a64l wasn't generated
by l64a. For LLVM-libc, if the user passes a valid base 64 string, it will be
parsed as normal. For l64a it's unspecified what happens if the input value is
negative. For LLVM-libc, all inputs to l64a are treated as unsigned 32 bit ints.
Additionally, the return of l64a is in a thread-local buffer that's overwritten
on each call.

### `inet_aton` and Non-Standard Binary Integers

The current implementation of the `inet_aton` function utilizes the same code
as `strtol` to parse IPv4 numbers-and-dots notations. This approach may permit
the use of binary integers (prefixed with 0b), which is not supported by the
standard.

### `tdelete` on Non-existent Key

The return value of `tdelete` is unspecified if the key is not found in the tree.
For LLVM-libc, `tdelete` returns bit-casted `uintptr_t`'s maximum value.

### `twalk/twalk_r/tdestroy` with Null Function Pointer

The standard requires that `twalk`, `twalk_r`, and `tdestroy`
to be used with a valid function pointer. LLVM-libc's behavior for a null
function pointer is configured via the `LIBC_ADD_NULL_CHECKS` option.

### Invalid Thread Joining Behavior

POSIX standard does not demand accurate deadlock detection and leaves
repeated/concurrent joining as undefined behavior. In the following,
we discuss the related behaviors explicitly.

Self joining is always rejected with `EDEADLK`.

At least one of the two threads in a mutual joining will detect the deadlock and
return `EDEADLK`. If joining requester gets `EDEADLK`, the joining target is
recovered to joinable state. However, the joining target may already be waiting
if it does not see `EDEADLK`.

Cyclic joining with more than two threads is not detected.

Concurrent and repeated joinings on the same thread are faulty behaviors, because
target thread's TLS may already be torn down. `EINVAL` may be returned if
multiple joinings occur on the same thread but it is not guaranteed to observe.

### `prctl` with Fewer Optional Arguments than It Reads

The Linux `prctl` function is declared variadic, and many options use fewer than
four optional arguments. Reading a variadic argument that the caller did not pass
is undefined behavior. LLVM's libc always reads four `unsigned long` arguments and
passes them to the syscall, matching glibc and musl. This avoids a per-option
argument table that would need to track the kernel, including options added later.
Arguments the caller did not pass reach the kernel with arbitrary values. Many
options reject nonzero unused arguments with `EINVAL` (for example, `PR_GET_NO_NEW_PRIVS`), 
so callers should pass explicit zeros.

### Calling `setvbuf` or `setbuf` After I/O

ISO C17 §7.21.5.6p2 permits `setvbuf` (and `setbuf`) only after a stream has
been associated with a file and before any other operation is performed on the
stream; calling them after I/O is undefined behavior. LLVM-libc acquires the
stream lock and flushes the stream before replacing or freeing the existing
buffer—writing pending buffered output and rewinding unread buffered input via
`seek`. If flushing output or rewinding unread input fails (for example,
`ESPIPE` on a non-seekable stream with unread buffered bytes), the existing
buffer, buffered data, and mode are left intact and `setvbuf` returns the
error.
