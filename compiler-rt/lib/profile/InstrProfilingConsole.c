#include "InstrProfilingConsole.h"

#include <errno.h>
#include <limits.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>

#include "InstrProfiling.h"
#include "InstrProfilingCompression.h"
#include "InstrProfilingPort.h"

static pthread_t gSnapshotThread;
static atomic_bool gSnapshotStarted = false;
static atomic_bool gSnapshotStopped = false;
static pthread_mutex_t gSnapshotMutex = PTHREAD_MUTEX_INITIALIZER;

typedef struct ByteBuffer {
  unsigned char *data;
  size_t size;
  size_t capacity;
} ByteBuffer;

#define BYTE_BUFFER_INITIAL_CAPACITY 256

static int byte_buffer_init_once(ByteBuffer *b, size_t buffer_size) {
  if (b->data) {
    return 0;
  }
  // Allocate size of profile file + header of max possible size:
  // 2 bytes for offset_len and size_len,
  // 2 * max possible size (size_t) for offset and payload_size
  size_t actual_size = buffer_size + 2 * sizeof(size_t) + 2;
  b->data = (unsigned char *)malloc(actual_size);
  if (!b->data) {
    return -ENOMEM;
  }
  b->size = 0;
  b->capacity = actual_size;
  return 0;
}

static int byte_buffer_reserve(ByteBuffer *b, size_t need) {
  if (need <= b->capacity) {
    return 0;
  }

  size_t newCap = b->capacity ? b->capacity : BYTE_BUFFER_INITIAL_CAPACITY;
  while (newCap < need) {
    newCap *= 2;
  }

  unsigned char *newData = (unsigned char *)realloc(b->data, newCap);
  if (!newData) {
    return -ENOMEM;
  }

  b->data = newData;
  b->capacity = newCap;
  return 0;
}

static int byte_buffer_append(ByteBuffer *b, const void *data, size_t len) {
  if (len == 0) {
    return 0;
  }

  size_t newSize = b->size + len;
  int ret = byte_buffer_reserve(b, newSize);
  if (ret) {
    return ret;
  }

  memcpy(b->data + b->size, data, len);
  b->size = newSize;
  return 0;
}

// Calculate the minimal number of bytes required to store a value
// Example:
//   bytes_needed(0x8f)   -> 1
//   bytes_needed(0x1234) -> 2
static unsigned char bytes_needed(size_t v) {
  unsigned char n = 1;
  // Delete 1 byte from a value while it is still a value
  while (n < sizeof(v) && (v >> (n * 8)) != 0) {
    ++n;
  }
  return n;
}

// We store and print it as sequnce of records in format:
// 1 byte -- offset_len
// 1 byte -- size_len
// <offset_len> bytes - offset
// <size_len> bytes - payload_size
// <payload_size> bytes - payload
static int append_patch_record(ByteBuffer *b, size_t offset,
                               const unsigned char *data, size_t size) {
  unsigned char offset_len = bytes_needed(offset);
  unsigned char size_len = bytes_needed(size);

  int ret = byte_buffer_append(b, &offset_len, sizeof(offset_len));
  if (ret) {
    return ret;
  }
  ret = byte_buffer_append(b, &size_len, sizeof(size_len));
  if (ret) {
    return ret;
  }

  ret = byte_buffer_append(b, &offset, offset_len);
  if (ret) {
    return ret;
  }
  ret = byte_buffer_append(b, &size, size_len);
  if (ret) {
    return ret;
  }
  return byte_buffer_append(b, data, (size_t)size);
}

static void byte_buffer_reset(ByteBuffer *b) { b->size = 0; }

#define SERIAL_CONSOLE_BUFFER_SIZE PIPE_BUF

// Emit buffer (buffer_size bytes) to the console in hex format,
// splitting it into chunks that are printed one by one.
//
// seq_num is the sequence number to emit. It also selects the
// output mode, which determines the header printed before each
// chunk (built from output_name):
//
// standard mode (seq_num == 0):
// [<output_name>:<chunk_offset>:zlib]
// continuous mode (seq_num != 0):
// [<output_name>:<chunk_offset>:con:<chunk_number>/<total_chunks_number>:zlib]
//
// ":zlib" is printed in either header only when compressed is
// non-zero, i.e. when the buffer was compressed.
//
// Returns 0 on success, or a negative error code on failure.
static int console_output_sequence(const char *output_name, size_t seq_num,
                                   unsigned char *buffer, size_t buffer_size,
                                   int compressed) {
  static const char Hex[] = "0123456789abcdef";

  size_t pos = 0;
  size_t end = buffer_size;

  size_t output_name_size = strlen(output_name);
  size_t constants_size =
      16 /*pos*/ + 5 /*brackets, colons, new line*/ + 16 /*chunks (:%zu/%zu)*/;

  long long max_data_len =
      SERIAL_CONSOLE_BUFFER_SIZE - output_name_size - constants_size;
  char seq_str[14] = {0};
  if (seq_num > 0) {
    int n = snprintf(seq_str, sizeof(seq_str), ":con:%zu", seq_num);
    if (n < 0) {
      return -EINVAL;
    }
    max_data_len -= n;
  }
  char compression_str[6] = {0};
  if (compressed) {
    int n = snprintf(compression_str, sizeof(compression_str), ":zlib");
    if (n < 0) {
      return -EINVAL;
    }
    max_data_len -= n;
  }

  // 1 byte for \0; 2 chars per byte
  max_data_len = (max_data_len - 1) / 2;
  if (max_data_len <= 0) {
    return -EINVAL;
  }

  size_t chunks =
      (buffer_size / max_data_len) + ((buffer_size % max_data_len) ? 1 : 0);
  size_t cur_chunk = 1;

  while (pos < end) {
    char buf_out[SERIAL_CONSOLE_BUFFER_SIZE] = {0};
    size_t line_bytes = 0;

    char chunks_buf[16] = {0};
    if (seq_num > 0) {
      if (snprintf(chunks_buf, sizeof(chunks_buf), ":%zu/%zu", cur_chunk++,
                   chunks) < 0) {
        return -EINVAL;
      }
    }
    // Calculate buffer offset to start write data after the header
    int off = snprintf(buf_out, sizeof(buf_out), "[%s:%zx%s%s%s]:", output_name,
                       pos, seq_str, chunks_buf, compression_str);
    if (off < 0) {
      return -EINVAL;
    }

    while (pos < end && line_bytes < max_data_len) {
      unsigned char byte = buffer[pos];
      if ((size_t)off > sizeof(buf_out) - 2) {
        return -EINVAL;
      }

      buf_out[off++] = Hex[byte >> 4];
      buf_out[off++] = Hex[byte & 0x0F];

      ++pos;
      ++line_bytes;
    }

    buf_out[off++] = '\n';
    size_t written = 0;
    while (written < (size_t)off) {
      ssize_t n = write(STDERR_FILENO, buf_out + written, off - written);
      if (n < 0 && errno == EINTR)
        continue;
      if (n <= 0) {
        int err = n < 0 ? errno : EIO;
        PROF_ERR("Failed to write coverage buffer to serial console for "
                 "\"%s\": %s\n",
                 output_name, strerror(err));
        return -err;
      }
      written += (size_t)n;
    }
  }
  return 0;
}

COMPILER_RT_VISIBILITY
int __llvm_profile_console_output(const char *output_name,
                                  unsigned char *buffer, size_t buffer_size,
                                  int compressed) {
  return console_output_sequence(output_name, 0, buffer, buffer_size,
                                 compressed);
}

// Serialize the current in-memory profile state and emit it to the
// console.
//
// The first successful call emits a full profile file (snapshot);
// subsequent calls (in continuous console mode) emit only a patch
// relative to the last state that was successfully emitted. That
// state is advanced only after the output succeeds, so a failed call
// leaves it untouched and the next call retries from the same
// baseline.
//
// filename is the output name associated with the profile data.
// Returns 0 on success, or a negative error code on failure.
static int write_console(char *filename) {
  static unsigned char *gProfBuf = NULL;
  static unsigned char *gPrevProfBuf = NULL;
  static size_t gProfBufSz = 0;
  static size_t gSeq = 0;
  static ByteBuffer gPayloadBuf = {0};

  int ret = 0;

  if (!gProfBuf) {
    gProfBufSz = (size_t)__llvm_profile_get_size_for_buffer();
    if (gProfBufSz == 0) {
      return 0;
    }
    /* The padding of the profile is not written by __llvm_profile_write_buffer,
     * so the buffer must be zero filled from the start. */
    gProfBuf = (unsigned char *)calloc(1, gProfBufSz);
    if (!gProfBuf) {
      PROF_ERR("Failed to initialize profile file buffer for \"%s\"\n",
               filename);
      return -ENOMEM;
    }
  }

  if (byte_buffer_init_once(&gPayloadBuf, gProfBufSz) < 0) {
    PROF_ERR("Failed to initiailize ByteBuffer for \"%s\"\n", filename);
  }

  // Write freshly updated instrumentation data to buffer
  if (__llvm_profile_write_buffer(gProfBuf) != 0) {
    PROF_ERR("Failed to write profile buffer for \"%s\"\n", filename);
    return -EINVAL;
  }

  if (!gPrevProfBuf) {
    /* Zero filled for the same reason as gProfBuf: padding bytes are compared
     * as a part of the buffer. */
    gPrevProfBuf = (unsigned char *)calloc(1, gProfBufSz);
    if (!gPrevProfBuf) {
      PROF_ERR("Failed to initialize profile difference buffer for \"%s\"\n",
               filename);
      return -ENOMEM;
    }
  }

  size_t SeqToPrint = gSeq + 1;

  if (gSeq == 0) {
    ret = append_patch_record(&gPayloadBuf, 0, gProfBuf, gProfBufSz);
    if (ret) {
      byte_buffer_reset(&gPayloadBuf);
      PROF_ERR("Failed to write the snapshot for \"%s\"\n", filename);
      return ret;
    }
  } else {
    size_t idx = 0;
    const size_t maxGapToMerge = 4;

    while (idx < gProfBufSz) {
      if (gProfBuf[idx] == gPrevProfBuf[idx]) {
        idx++;
        continue;
      }

      // Start of the current diff block
      size_t diffStart = idx;
      // Last byte that is different
      size_t lastDiff = idx;

      ++idx;

      while (idx < gProfBufSz) {
        // Extend current diff block while bytes differ
        if (gProfBuf[idx] != gPrevProfBuf[idx]) {
          lastDiff = idx++;
          continue;
        }

        // Measure the gap of equal bytes
        size_t gapStart = idx;

        while (idx < gProfBufSz && gProfBuf[idx] == gPrevProfBuf[idx]) {
          ++idx;
        }

        // If the gap is small enough and diffs continue after it,
        // merge everything into one diff block
        if (idx < gProfBufSz && (idx - gapStart) <= maxGapToMerge) {
          lastDiff = idx++;
          continue;
        }

        // End of the current diff block
        break;
      }

      // diff range is [diffStart, lastDiff]
      ret = append_patch_record(&gPayloadBuf, diffStart, gProfBuf + diffStart,
                                (lastDiff + 1) - diffStart);
      if (ret) {
        byte_buffer_reset(&gPayloadBuf);
        PROF_ERR("Failed to write a patch for \"%s\"; seq_num=%zu\n", filename,
                 SeqToPrint);
        return ret;
      }
    }

    // Nothing to print (no changes)
    if (gPayloadBuf.size == 0) {
      return 0;
    }
  }

  unsigned char *out_data = gPayloadBuf.data;
  uint32_t out_size = gPayloadBuf.size;
  // Try to compress buffer
  // If it was compressed, out_data and out_size are updated.
  // Otherwise, they have uncompressed data and size;
  int compress_rc =
      compress_buffer(gPayloadBuf.data, gPayloadBuf.size, &out_data, &out_size);

  ret = console_output_sequence(filename, SeqToPrint, out_data, out_size,
                                compress_rc == 0);

  if (ret == 0) {
    unsigned char *tmp = gPrevProfBuf;
    gPrevProfBuf = gProfBuf;
    gProfBuf = tmp;
    gSeq = SeqToPrint;
  } else {
    PROF_ERR("Failed to print data for \"%s\"; seq_no=%zu\n", filename,
             SeqToPrint);
  }

  byte_buffer_reset(&gPayloadBuf);
  return ret;
}

// write_console can take a few milliseconds for small diffs and
// tens (or even more) milliseconds for larger diffs.
// If there are no diffs, the function executes in microseconds.
// Pause for 1 ms after every call, printed or not. Without diffs it keeps the
// thread from polling the counters in a tight loop and loading the CPU; with
// a diff it limits the rate of the sequences printed to the console.
// When a stop is requested, one final pass captures the counters updated while
// the last pass was still printing.
static void *profile_worker(void *arg) {
  char *filename = (char *)arg;

  while (!atomic_load(&gSnapshotStopped)) {
    (void)write_console(filename);
    usleep(1000);
  }

  (void)write_console(filename);

  free(filename);
  return NULL;
}

COMPILER_RT_VISIBILITY
int __llvm_profile_start_console_thread(char *filename, bool is_delayed_mode) {
  pthread_mutex_lock(&gSnapshotMutex);

  // Allow retries only until a snapshot is written or the worker starts.
  if (atomic_load(&gSnapshotStarted)) {
    pthread_mutex_unlock(&gSnapshotMutex);
    return 0;
  }

  char *filename_copy = strdup(filename);
  if (!filename_copy) {
    PROF_ERR("Failed to copy profile filename \"%s\"\n", filename);
    pthread_mutex_unlock(&gSnapshotMutex);
    return -1;
  }

  if (is_delayed_mode) {
    PROF_NOTE("%s\n", "Continuous coverage snapshot mode: delayed");
    if (write_console(filename_copy) < 0) {
      PROF_WARN("Failed to write the snapshot for \"%s\" in delayed mode."
                " Switching to parallel mode.\n",
                filename_copy);
    } else {
      atomic_store(&gSnapshotStarted, true);
    }
  } else {
    PROF_NOTE("%s\n", "Continuous coverage snapshot mode: parallel");
  }

  if (pthread_create(&gSnapshotThread, NULL, profile_worker, filename_copy) !=
      0) {
    PROF_ERR("Continuous coverage worker thread for \"%s\" failed to start\n",
             filename_copy);
    free(filename_copy);
    if (atomic_load(&gSnapshotStarted)) {
      // The snapshot was written, but there is no worker to join.
      atomic_store(&gSnapshotStopped, true);
    }
    pthread_mutex_unlock(&gSnapshotMutex);
    return -1;
  }

  atomic_store(&gSnapshotStarted, true);
  pthread_mutex_unlock(&gSnapshotMutex);
  return 0;
}

COMPILER_RT_VISIBILITY
void __llvm_profile_stop_console_thread() {
  pthread_mutex_lock(&gSnapshotMutex);
  if (atomic_load(&gSnapshotStarted)) {
    if (!atomic_exchange(&gSnapshotStopped, true)) {
      pthread_join(gSnapshotThread, NULL);
    }
  }
  pthread_mutex_unlock(&gSnapshotMutex);
}
