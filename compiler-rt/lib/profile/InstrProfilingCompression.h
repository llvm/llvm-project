#ifndef PROFILE_INSTRPROFILING_COMPRESSION_H
#define PROFILE_INSTRPROFILING_COMPRESSION_H

#include <stdint.h>

int compress_buffer(const unsigned char *src, uint32_t src_size,
                    unsigned char **dst, uint32_t *dst_size);

#endif /* PROFILE_INSTRPROFILING_COMPRESSION_H */
