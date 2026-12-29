#include "InstrProfilingCompression.h"

#include <stdint.h>
#include <stdlib.h>

#define Z_OK 0
#define Z_DEFAULT_COMPRESSION -1

// Type aliases to match zlib ABI
typedef unsigned long z_uLong;
typedef unsigned long z_uLongf;

typedef z_uLong (*z_compressBound_fn)(z_uLong);
typedef int (*z_compress2_fn)(unsigned char *dest, z_uLongf *destLen,
                              const unsigned char *source, z_uLong sourceLen,
                              int level);

static z_compressBound_fn p_compressBound = NULL;
static z_compress2_fn p_compress2 = NULL;

extern z_uLong compressBound(z_uLong) __attribute__((weak));
extern int compress2(unsigned char *dest, z_uLongf *destLen,
                     const unsigned char *source, z_uLong sourceLen, int level)
    __attribute__((weak));

static void init_zlib_if_needed() {
  static int zlib_available = -1; // -1: not initialized, 0: no, 1: yes

  // return if it is already initialized
  if (zlib_available != -1) {
    return;
  }

  zlib_available = 0;
  // Try to find linked libz (ZLIB)
  if (compressBound && compress2) {
    p_compressBound = compressBound;
    p_compress2 = compress2;
    zlib_available = 1;
  }
}

static int compress_with_zlib(const unsigned char *src, uint32_t src_size,
                              unsigned char **dst, uint32_t *dst_size) {
  if (!src || !src_size || !dst || !dst_size) {
    return -1;
  }

  // Calculate maximum memory required after compression (approximation, upper
  // bound)
  z_uLong bound = p_compressBound((z_uLong)src_size);
  unsigned char *out = (unsigned char *)malloc(bound);
  if (!out) {
    return -2;
  }
  z_uLongf out_len = bound;

  // Compress and get the real size of compressed data
  int res =
      p_compress2(out, &out_len, src, (z_uLong)src_size, Z_DEFAULT_COMPRESSION);

  if (res != Z_OK) {
    free(out);
    return res;
  }

  *dst = out;
  *dst_size = (uint32_t)out_len;
  return 0;
}

int compress_buffer(const unsigned char *src, uint32_t src_size,
                    unsigned char **dst, uint32_t *dst_size) {
  if (!src || !src_size || !dst || !dst_size) {
    return -1;
  }

  init_zlib_if_needed();
  if (!p_compressBound || !p_compress2) {
    return -1;
  }

  return compress_with_zlib(src, src_size, dst, dst_size);
}
