#ifndef PROFILE_INSTRPROFILING_CONSOLE_H
#define PROFILE_INSTRPROFILING_CONSOLE_H

#include <stdbool.h>
#include <stddef.h>

/*!
 * \brief Helper function to print in standard mode output.
 * It calls the internal console output function with seq_num equal to 0,
 * i.e. emits the data as a single standard-mode sequence.
 *
 * \param output_name
 *     Output name associated with the emitted data.
 * \param buffer
 *     Data to emit.
 * \param buffer_size
 *     Size of \p buffer in bytes.
 * \param compressed
 *     A flag indicating that the buffer was compressed.
 *
 * \return
 *     0 on success, or a negative error code on failure.
 */
int __llvm_profile_console_output(const char *output_name,
                                  unsigned char *buffer, size_t buffer_size,
                                  int compressed);

/*!
 * \brief Start the background thread responsible for periodic console profile
 * dumps.
 *
 * The thread repeatedly emits console profile diffs until it is explicitly
 * stopped. The initial full snapshot is emitted synchronously by this
 * function in delayed mode (\p is_delayed_mode is true), or by the thread
 * itself in parallel mode. The thread can be started only once: repeated
 * calls, even after the thread was stopped, do nothing and return 0.
 *
 * \param filename
 *     Output name associated with the profile data.
 * \param is_delayed_mode
 *     If true, the first snapshot is written before creating the thread,
 *     making the main program wait for the snapshot output; if it fails, the
 *     thread is still created and retries the snapshot in the background, as
 *     in parallel mode.
 *     If false, the first snapshot is written by the worker thread, making
 *     the snapshot output parallel with the main program execution.
 *
 * \return
 *     0 on success, or a negative error code on failure.
 */
int __llvm_profile_start_console_thread(char *filename, bool is_delayed_mode);

/*!
 * \brief Stop the background console snapshot thread.
 *
 * This function signals the periodic console dump thread to terminate and
 * waits for it to finish, if it is currently running. It is intended to be
 * used during orderly shutdown of the console continuous profiling backend.
 */
void __llvm_profile_stop_console_thread();

#endif /* PROFILE_INSTRPROFILING_CONSOLE_H */
