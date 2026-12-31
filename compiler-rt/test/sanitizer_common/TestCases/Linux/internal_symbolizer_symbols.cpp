// Check that the internal symbolizer has exactly the expected global symbols.
// New undefined symbols can be functions intercepted by sanitizers. If some are
// not needed anymore, remove them from the list.

// All runtimes contain the same object, so it is enough to check one of them.
// REQUIRES: internal_symbolizer, asan

// Older versions do not have __isoc23_* functions.
// REQUIRES: glibc-2.38

// RUN: rm -rf %t && split-file %s %t
// RUN: %clang -print-runtime-dir | tr -d '\n' > %t/dir
// RUN: llvm-nm -f posix -g %{readfile:%t/dir}/libclang_rt.asan.a > %t/nm
// RUN: sed -n '/^RTSanitizerCommonSymbolizerInternal/,/^$/p' %t/nm > %t/object
// RUN: grep ' ' %t/object | cut -f 1,2 -d ' ' > %t/symbols
// RUN: %if target-is-x86_64 %{ diff %t/expected %t/symbols %}
// FIXME: Make it exact on AArch64.
// RUN: %if target-is-aarch64 %{ not grep -vxFf %t/expected %t/symbols %}

// clang-format off
//--- expected
_ZN11__sanitizer13internal_mmapEPvmiiiy U
_ZN11__sanitizer13internal_openEPKcij U
_ZN11__sanitizer13internal_statEPKcPv U
_ZN11__sanitizer14internal_closeEi U
_ZN11__sanitizer14internal_fstatEiPv U
_ZN11__sanitizer14internal_lstatEPKcPv U
_ZN11__sanitizer15internal_strlenEPKc U
_ZN11__sanitizer16internal_iserrorEmPi U
_ZN11__sanitizer17internal_snprintfEPcmPKcz U
__ctype_b_loc U
__ctype_get_mb_cur_max U
__errno_location U
__interceptor_pread w
__interceptor_pthread_cond_broadcast w
__interceptor_pthread_cond_wait w
__interceptor_pthread_mutex_destroy w
__interceptor_pthread_mutex_init w
__interceptor_pthread_mutex_lock w
__interceptor_pthread_mutex_unlock w
__interceptor_pthread_mutexattr_destroy w
__interceptor_pthread_mutexattr_init w
__interceptor_pthread_mutexattr_settype w
__interceptor_read w
__interceptor_realpath w
__isoc23_sscanf U
__isoc23_strtol U
__isoc23_strtoll U
__isoc23_strtoull U
__sanitizer_internal_memcpy U
__sanitizer_internal_memmove U
__sanitizer_internal_memset U
__sanitizer_symbolize_code T
__sanitizer_symbolize_data T
__sanitizer_symbolize_demangle T
__sanitizer_symbolize_flush T
__sanitizer_symbolize_frame T
__sanitizer_symbolize_set_demangle T
__sanitizer_symbolize_set_inline_frames T
abort U
access U
arc4random U
bcmp U
calloc U
catclose U
catgets U
catopen U
dl_iterate_phdr U
dlsym U
environ U
exit U
fflush U
fputc U
fputwc U
fread U
free U
freelocale U
fwrite U
getauxval U
getc U
getcwd U
getenv U
getwc U
isalnum U
isalpha U
isatty U
isxdigit U
log10 U
lseek U
madvise U
malloc U
mbrlen U
mbrtowc U
mbsnrtowcs U
mbsrtowcs U
mbtowc U
memchr U
memcmp U
modf U
munmap U
newlocale U
posix_madvise U
posix_spawn U
posix_spawn_file_actions_adddup2 U
posix_spawn_file_actions_addopen U
posix_spawn_file_actions_destroy U
posix_spawn_file_actions_init U
printf U
putchar U
qsort U
readlink U
realloc U
remove U
sigfillset U
sigprocmask U
snprintf U
stderr U
stdin U
stdout U
strcmp U
strerror_r U
strftime_l U
strncmp U
strtod U
strtod_l U
strtof U
strtof_l U
strtold_l U
syscall U
tolower U
toupper U
ungetc U
ungetwc U
unlink U
uselocale U
vasprintf U
vfprintf U
vsnprintf U
wait4 U
wcrtomb U
wcslen U
wcsnrtombs U
wmemchr U
write U
