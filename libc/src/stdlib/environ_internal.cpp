//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Implementation of internal environment management utilities.
///
//===----------------------------------------------------------------------===//

#include "src/stdlib/environ_internal.h"
#include "config/app.h"
#include "hdr/stdint_proxy.h"
#include "hdr/types/size_t.h"
#include "src/__support/CPP/new.h"
#include "src/__support/CPP/optional.h"
#include "src/__support/CPP/string_view.h"
#include "src/__support/checked_ptr.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/config.h"
#include "src/string/memory_utils/inline_memcpy.h"
#include "src/string/memory_utils/inline_strcmp.h"
#ifdef LIBC_COPT_SUPPORT_ENVIRON
#include "src/unistd/environ.h"
#endif

namespace LIBC_NAMESPACE_DECL {
namespace internal {

// Minimum initial capacity for the environment array when first allocated.
// This avoids frequent reallocations for small environments.
constexpr size_t MIN_ENVIRON_CAPACITY = 32;

// Growth factor for environment array capacity when expanding.
// When capacity is exceeded, new_capacity = old_capacity *
// ENVIRON_GROWTH_FACTOR.
constexpr size_t ENVIRON_GROWTH_FACTOR = 2;

static char **active_array() {
#ifdef LIBC_COPT_SUPPORT_ENVIRON
  return LIBC_NAMESPACE::environ;
#else
  return reinterpret_cast<char **>(app.env_ptr);
#endif
}

static void set_active_array(char **env_array) {
  app.env_ptr = reinterpret_cast<uintptr_t *>(env_array);
#ifdef LIBC_COPT_SUPPORT_ENVIRON
  LIBC_NAMESPACE::environ = env_array;
#endif
}

static constexpr size_t count_env_entries(const char *const *env_array) {
  if (env_array == nullptr)
    return 0;
  size_t c = 0;
  while (env_array[c] != nullptr)
    ++c;
  return c;
}

EnvironmentManager &EnvironmentManager::get_instance() {
  LIBC_CONSTINIT static EnvironmentManager mgr;
  return mgr;
}

EnvironmentManager::iterator EnvironmentManager::begin() const {
  return active_array();
}

EnvironmentManager::iterator EnvironmentManager::end() const {
  char **env_array = active_array();
  return env_array ? env_array + count_env_entries(env_array) : nullptr;
}

size_t EnvironmentManager::size() const {
  return count_env_entries(active_array());
}

char *EnvironmentManager::get(cpp::string_view name) const {
  cpp::optional<size_t> idx = find_var(name);
  if (!idx.has_value())
    return nullptr;
  return active_array()[*idx] + name.size() + 1;
}

cpp::optional<size_t>
EnvironmentManager::find_var(cpp::string_view name) const {
  char **env_array = active_array();
  if (!env_array)
    return cpp::nullopt;

  auto comp = [](char l, char r) -> int {
    return static_cast<unsigned char>(l) - static_cast<unsigned char>(r);
  };

  // Empty names, supported by putenv, match entries starting with '='.
  const char first = name.empty() ? '=' : name.front();
  if (first == '\0')
    return cpp::nullopt;
  const size_t start = name.empty() ? 0 : 1;

  for (size_t i = 0; env_array[i] != nullptr; ++i) {
    const char *entry = env_array[i];
    if (entry[0] != first)
      continue;

    if (inline_strncmp(entry + start, name.data() + start, name.size() - start,
                       comp) == 0 &&
        entry[name.size()] == '=')
      return i;
  }

  return cpp::nullopt;
}

bool EnvironmentManager::ensure_capacity(size_t count, size_t needed) {
  char **env_array = active_array();
  bool is_ours = storage != nullptr && env_array == storage;
  // Nothing to do if we already own an array that is large enough.
  if (is_ours && needed <= capacity)
    return true;

  // Either transition from an external environ to our own managed storage,
  // which allows us to track ownership of strings and safely expand the array,
  // or grow the array we already own. We avoid realloc to ensure that failures
  // don't leave the manager in an inconsistent state.
  size_t new_capacity = (!is_ours && needed < MIN_ENVIRON_CAPACITY)
                            ? MIN_ENVIRON_CAPACITY
                            : needed * ENVIRON_GROWTH_FACTOR;

  auto new_storage = make_unique_for_overwrite<char *[]>(new_capacity + 1);
  if (!new_storage)
    return false;
  // All ownership entries start out as not-owned.
  auto new_ownership = make_unique<EnvStringOwnership[]>(new_capacity + 1);
  if (!new_ownership)
    return false;

  for (size_t i = 0; i < count; ++i) {
    new_storage[i] = env_array[i];
    if (is_ours && i < capacity)
      new_ownership[i] = ownership[i];
  }
  new_storage[count] = nullptr;

  delete[] storage;
  delete[] ownership;
  storage = new_storage.release();
  ownership = new_ownership.release();
  capacity = new_capacity;
  set_active_array(storage);

  return true;
}

int EnvironmentManager::set(cpp::string_view name, cpp::string_view value,
                            bool overwrite) {
  cpp::optional<size_t> idx = find_var(name);

  // If the variable exists and we're not overwriting, do nothing.
  if (idx.has_value() && !overwrite)
    return 0;

  // Ensure we have capacity. If the variable doesn't exist, we need one
  // more slot.
  size_t count = count_env_entries(active_array());
  size_t needed = idx.has_value() ? count : count + 1;
  if (!ensure_capacity(count, needed))
    return -1;

  // Build the "name=value" string.
  size_t name_len = name.size();
  size_t value_len = value.size();
  size_t total_len = name_len + 1 + value_len + 1; // name + '=' + value + '\0'

  auto new_string = make_unique_for_overwrite<char[]>(total_len);
  if (!new_string)
    return -1;

  inline_memcpy(new_string.get(), name.data(), name_len);
  new_string[name_len] = '=';
  inline_memcpy(new_string.get() + name_len + 1, value.data(), value_len);
  new_string[name_len + 1 + value_len] = '\0';

  if (idx.has_value()) {
    // Replace existing variable. Free old string if we own it.
    if (ownership[*idx].can_free())
      delete[] storage[*idx];

    storage[*idx] = new_string.release();
    ownership[*idx].allocated_by_us = true;
  } else {
    // Add new variable at the end.
    storage[count] = new_string.release();
    ownership[count].allocated_by_us = true;
    storage[count + 1] = nullptr; // Maintain null terminator.
  }

  return 0;
}

int EnvironmentManager::unset(cpp::string_view name) {
  cpp::optional<size_t> idx = find_var(name);
  if (!idx.has_value())
    return 0; // Variable not found; POSIX defines this as success.

  // Transition to managed storage so we can modify the array and track
  // ownership correctly.
  size_t count = count_env_entries(active_array());
  if (!ensure_capacity(count, count))
    return -1;

  // Loop to remove all instances of the variable (e.g. duplicates from execve).
  while (idx.has_value()) {
    size_t i = *idx;
    if (ownership[i].can_free())
      delete[] storage[i];

    // Compact: shift remaining entries left to fill the gap.
    // Shifting elements preserves the order of environment variables, which is
    // desirable to maintain consistency with getenv resolution order and
    // typical environ iteration behavior.
    for (size_t j = i; j < count - 1; j++) {
      storage[j] = storage[j + 1];
      ownership[j] = ownership[j + 1];
    }
    count--;
    storage[count] = nullptr;
    ownership[count].allocated_by_us = false;

    idx = find_var(name);
  }

  return 0;
}

int EnvironmentManager::put(char *string) {
  cpp::string_view sv(string);
  size_t eq_pos = sv.find_first_of('=');

  // No '=' found: treat as unset (POSIX behavior).
  if (eq_pos == cpp::string_view::npos)
    return unset(sv);

  cpp::string_view name = sv.substr(0, eq_pos);

  cpp::optional<size_t> idx = find_var(name);

  size_t count = count_env_entries(active_array());
  size_t needed = idx.has_value() ? count : count + 1;
  if (!ensure_capacity(count, needed))
    return -1;

  if (idx.has_value()) {
    // Replace existing variable. Free old string if we own it.
    if (ownership[*idx].can_free())
      delete[] storage[*idx];

    storage[*idx] = string;
    ownership[*idx].allocated_by_us = false; // Caller owns this string.
  } else {
    // Add new variable at the end.
    storage[count] = string;
    ownership[count].allocated_by_us = false;
    storage[count + 1] = nullptr;
  }

  return 0;
}

int EnvironmentManager::clear() {
  // Free the pointer array, but leave the string buffers intact so that
  // existing getenv pointers remain valid.
  delete[] storage;
  delete[] ownership;
  storage = nullptr;
  ownership = nullptr;
  capacity = 0;
  set_active_array(nullptr);

  return 0;
}

} // namespace internal
} // namespace LIBC_NAMESPACE_DECL
