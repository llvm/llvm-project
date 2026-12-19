//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Validation and byte transfer for concrete register storage mappings.
///
//===----------------------------------------------------------------------===//

#include "lldb/Register/RegisterLayout.h"
#include "lldb/Utility/Status.h"
#include "llvm/ADT/STLExtras.h"
#include <algorithm>
#include <cstring>

using namespace lldb_private;

void RegisterLayoutBuilder::AddBuffer(RegisterBufferID id, uint64_t size) {
  if (!size ||
      !m_layout.m_buffers.try_emplace(id, RegisterBufferSpec{id, size}).second)
    m_invalid_buffer = true;
}

void RegisterLayoutBuilder::AddLocation(RegisterID id,
                                        RegisterLocation location) {
  auto index =
      m_layout.m_schema ? m_layout.m_schema->GetIndex(id) : std::nullopt;
  if (!index || m_layout.m_locations[*index]) {
    m_invalid_location = true;
    return;
  }
  m_layout.m_locations[*index] = std::move(location);
}

void RegisterLayoutBuilder::AddRegisterLocations(
    llvm::function_ref<
        std::optional<RegisterLocation>(const RegisterDescriptor &)>
        get_location) {
  if (m_layout.m_schema)
    for (const auto &reg : m_layout.m_schema->GetRegisters())
      if (auto location = get_location(reg))
        AddLocation(reg.id, std::move(*location));
}

const RegisterLocation *RegisterLayout::Find(RegisterID id) const {
  auto index = m_schema ? m_schema->GetIndex(id) : std::nullopt;
  return index ? FindAtIndex(*index) : nullptr;
}

const RegisterBufferSpec *
RegisterLayout::FindBuffer(RegisterBufferID id) const {
  auto it = m_buffers.find(id);
  return it == m_buffers.end() ? nullptr : &it->second;
}

llvm::Error RegisterLayout::Validate() const {
  for (auto [index, slot] : llvm::enumerate(m_locations)) {
    if (!slot)
      continue;
    const auto &location = *slot;
    const auto *reg = m_schema->GetRegisterAtIndex(index);
    if (location.IsUnavailable())
      continue;
    if (const auto *bytes = location.GetConstant()) {
      if (bytes->size() != reg->byte_size)
        return llvm::createStringError("invalid constant register size");
      continue;
    }

    if (const auto *conversion = location.GetConversion()) {
      if (location.GetRequiredRanges().empty() || !conversion->read ||
          !conversion->write || conversion->byte_size != reg->byte_size)
        return llvm::createStringError("invalid register conversion");

      for (const auto &input : location.GetRequiredRanges()) {
        const auto *buffer = FindBuffer(input.buffer);
        if (!buffer || !input.byte_size || input.value_offset ||
            input.byte_offset > buffer->byte_size ||
            input.byte_size > buffer->byte_size - input.byte_offset)
          return llvm::createStringError(
              "register conversion input out of bounds");
      }

      continue;
    }

    std::vector<bool> covered(reg->byte_size, false);

    for (const auto &mapping : location.GetMappings()) {
      const auto *buffer = FindBuffer(mapping.buffer);
      if (!buffer || !mapping.byte_size ||
          mapping.byte_offset > buffer->byte_size ||
          mapping.byte_size > buffer->byte_size - mapping.byte_offset ||
          mapping.value_offset > reg->byte_size ||
          mapping.byte_size > reg->byte_size - mapping.value_offset)
        return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                       "register mapping out of bounds");

      for (uint32_t i = 0; i != mapping.byte_size; ++i) {
        if (covered[mapping.value_offset + i])
          return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                         "overlapping register mappings");

        covered[mapping.value_offset + i] = true;
      }
    }

    if (!location.IsZeroFilled() &&
        std::find(covered.begin(), covered.end(), false) != covered.end())
      return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                     "incomplete register storage mapping");
  }

  return llvm::Error::success();
}

llvm::Expected<RegisterLayout>
RegisterLayout::WithSchema(RegisterSchema::SP schema) const {
  // Descriptor order can change. Rebind by ID, never by the old position.
  RegisterLayoutBuilder builder(std::move(schema), m_byte_order);
  for (const auto &[id, buffer] : m_buffers)
    builder.AddBuffer(id, buffer.byte_size);
  for (auto [index, slot] : llvm::enumerate(m_locations))
    if (slot)
      builder.AddLocation(m_schema->GetRegisterAtIndex(index)->id, *slot);
  return std::move(builder).Build();
}

llvm::Error RegisterLayout::ResolveAliases() {
  if (auto error = Validate())
    return error;

  // Resolve architecture aliases from explicit parent storage. Repeat only
  // while new locations are found, so chains are independent of catalog order.
  bool changed;
  do {
    changed = false;

    for (auto [index, reg] : llvm::enumerate(m_schema->GetRegisters())) {
      if (m_locations[index] || reg.value_registers.size() != 1)
        continue;

      const auto *parent = m_schema->Find(reg.value_registers.front());
      const auto *storage = Find(reg.value_registers.front());
      if (!parent || !storage || !storage->IsStored() ||
          storage->GetConversion() ||
          reg.value_byte_offset > parent->byte_size ||
          reg.byte_size > parent->byte_size - reg.value_byte_offset)
        continue;

      uint32_t start =
          m_byte_order == lldb::eByteOrderLittle
              ? reg.value_byte_offset
              : parent->byte_size - reg.value_byte_offset - reg.byte_size;
      uint32_t end = start + reg.byte_size;
      std::vector<RegisterByteMapping> ranges;
      for (const auto &mapping : storage->GetMappings()) {
        uint32_t first = std::max(start, mapping.value_offset);
        uint32_t last = std::min(end, mapping.value_offset + mapping.byte_size);
        if (first < last)
          ranges.push_back({mapping.buffer,
                            mapping.byte_offset + first - mapping.value_offset,
                            last - first, first - start});
      }

      m_locations[index] =
          RegisterLocation::Split(std::move(ranges), storage->IsZeroFilled());
      changed = true;
    }
  } while (changed);

  return Validate();
}

namespace {
/// Validate the supplied buffer views before copying any mappings. Read and
/// write paths share these checks so a missing or short buffer is reported
/// before the layout starts modifying caller-owned bytes.
template <typename Buffer>
llvm::Error CheckBuffers(const RegisterLayout &layout,
                         const RegisterLocation &location,
                         llvm::ArrayRef<Buffer> buffers) {
  for (size_t i = 0; i != buffers.size(); ++i) {
    for (size_t j = 0; j != i; ++j)
      if (buffers[i].buffer == buffers[j].buffer)
        return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                       "duplicate register buffer data");

    const auto *format = layout.FindBuffer(buffers[i].buffer);
    if (!format)
      return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                     "truncated or unknown register buffer");
  }

  auto required = location.GetRequiredRanges();

  for (const auto &mapping : required) {
    auto buffer =
        std::find_if(buffers.begin(), buffers.end(), [&](const Buffer &buffer) {
          return buffer.buffer == mapping.buffer;
        });
    if (buffer == buffers.end())
      return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                     "missing register buffer");

    if (mapping.byte_offset > buffer->bytes.size() ||
        mapping.byte_size > buffer->bytes.size() - mapping.byte_offset)
      return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                     "truncated register buffer");
  }

  return llvm::Error::success();
}

// CheckBuffers has already validated every range. A single full mapping
// can be decoded or encoded directly in the caller's buffer.
template <typename Buffer>
auto DirectBytes(const RegisterLocation &location, uint32_t size,
                 llvm::ArrayRef<Buffer> buffers)
    -> decltype(buffers.front().bytes) {
  auto mappings = location.GetMappings();
  if (mappings.size() != 1 || mappings.front().byte_size != size)
    return {};
  const auto &mapping = mappings.front();
  for (const auto &buffer : buffers)
    if (buffer.buffer == mapping.buffer)
      return buffer.bytes.slice(mapping.byte_offset, size);
  llvm_unreachable("missing validated register buffer");
}

llvm::Error CheckInactiveLanes(const RegisterLocation &location,
                               llvm::ArrayRef<uint8_t> bytes) {
  if (!location.IsZeroFilled())
    return llvm::Error::success();

  llvm::SmallVector<uint8_t, 32> stored(bytes.size(), 0);
  for (const auto &mapping : location.GetMappings())
    std::fill_n(stored.begin() + mapping.value_offset, mapping.byte_size, 1);
  for (size_t i = 0; i < stored.size(); ++i)
    if (!stored[i] && bytes[i])
      return llvm::createStringError("cannot enable inactive register lanes");
  return llvm::Error::success();
}

llvm::Error StoreBytes(const RegisterLocation &location,
                       llvm::ArrayRef<uint8_t> bytes, lldb::ByteOrder order,
                       llvm::ArrayRef<MutableRegisterBuffer> buffers) {
  if (const auto *conversion = location.GetConversion())
    return conversion->write(bytes, order, buffers);
  for (const auto &mapping : location.GetMappings())
    for (const auto &buffer : buffers)
      if (buffer.buffer == mapping.buffer)
        std::memcpy(buffer.bytes.data() + mapping.byte_offset,
                    bytes.data() + mapping.value_offset, mapping.byte_size);
  return llvm::Error::success();
}

} // namespace

llvm::Expected<llvm::SmallVector<RegisterBufferID, 2>>
RegisterLayout::GetRequiredBuffers(RegisterID id, Access access) const {
  const bool writing = access == Access::Write;
  if (!m_schema)
    return llvm::createStringError("register layout was not finalized");

  auto index = m_schema->GetIndex(id);
  if (!index)
    return llvm::createStringError("unknown register");

  const auto *reg = m_schema->GetRegisterAtIndex(*index);
  llvm::SmallVector<RegisterBufferID, 2> buffers;
  if (!reg->constant_value.empty()) {
    if (writing)
      return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                     "register is read-only");

    return buffers;
  }

  const auto *location =
      writing && reg->zero_extend_parent != RegisterID::Invalid
          ? Find(reg->zero_extend_parent)
          : FindAtIndex(*index);
  if (!location || location->IsUnavailable())
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                   "register has no storage location");

  if (writing && location->GetConstant())
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                   "register is read-only");

  auto required = location->GetRequiredRanges();

  for (const auto &mapping : required)
    if (std::find(buffers.begin(), buffers.end(), mapping.buffer) ==
        buffers.end())
      buffers.push_back(mapping.buffer);

  return buffers;
}

llvm::Expected<RegisterValue>
RegisterLayout::Read(RegisterID id,
                     llvm::ArrayRef<RegisterBuffer> buffers) const {
  if (!m_schema)
    return llvm::createStringError("register layout was not finalized");

  const auto &description = *m_schema;
  auto index = description.GetIndex(id);
  if (!index)
    return llvm::createStringError("unknown register");
  const auto *reg = description.GetRegisterAtIndex(*index);
  const auto *location = FindAtIndex(*index);
  if (reg->constant_value.empty() && (!location || location->IsUnavailable()))
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                   "register is unavailable");

  llvm::SmallVector<uint8_t, 32> scratch;
  llvm::ArrayRef<uint8_t> bytes;
  if (!reg->constant_value.empty()) {
    bytes = reg->constant_value;
    if (m_byte_order == lldb::eByteOrderBig) {
      scratch.assign(bytes.rbegin(), bytes.rend());
      bytes = scratch;
    }
  } else if (const auto *constant = location->GetConstant()) {
    bytes = *constant;
  } else {
    if (auto error = CheckBuffers(*this, *location, buffers))
      return std::move(error);

    bytes = DirectBytes(*location, reg->byte_size, buffers);
    if (bytes.empty()) {
      scratch.resize(reg->byte_size);
      if (const auto *conversion = location->GetConversion()) {
        if (auto error = conversion->read(buffers, m_byte_order, scratch))
          return std::move(error);
      } else {
        for (const auto &mapping : location->GetMappings())
          for (const auto &buffer : buffers)
            if (buffer.buffer == mapping.buffer)
              std::memcpy(scratch.data() + mapping.value_offset,
                          buffer.bytes.data() + mapping.byte_offset,
                          mapping.byte_size);
      }
      bytes = scratch;
    }
  }

  RegisterValue result;
  Status error;
  result.SetFromMemoryData(reg->encoding, reg->byte_size, bytes.data(),
                           bytes.size(), m_byte_order, error, reg->name);
  if (error.Fail())
    return llvm::createStringError(llvm::inconvertibleErrorCode(), "%s",
                                   error.AsCString());

  return result;
}

llvm::Error RegisterLayout::StoreRegisterBytes(
    RegisterID id, llvm::ArrayRef<uint8_t> bytes,
    llvm::ArrayRef<MutableRegisterBuffer> buffers) const {
  auto index = m_schema->GetIndex(id);
  if (!index)
    return llvm::createStringError("unknown register");
  const auto *reg = m_schema->GetRegisterAtIndex(*index);
  const auto *location = FindAtIndex(*index);
  if (!location || !location->IsStored() || !reg->constant_value.empty() ||
      bytes.size() != reg->byte_size)
    return llvm::createStringError("invalid register image data");
  if (auto error = CheckBuffers(*this, *location, buffers))
    return error;
  if (auto error = CheckInactiveLanes(*location, bytes))
    return error;
  return StoreBytes(*location, bytes, m_byte_order, buffers);
}

llvm::Error
RegisterLayout::Write(RegisterID id, const RegisterValue &value,
                      llvm::ArrayRef<MutableRegisterBuffer> buffers) const {
  if (!m_schema)
    return llvm::createStringError("register layout was not finalized");

  const auto &description = *m_schema;
  auto index = description.GetIndex(id);
  if (!index)
    return llvm::createStringError("unknown register");
  const auto *reg = description.GetRegisterAtIndex(*index);
  const auto *location = FindAtIndex(*index);
  if (!reg->constant_value.empty() || !location || !location->IsStored())
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                   "register is unavailable or read-only");

  const auto encode = [&](llvm::MutableArrayRef<uint8_t> bytes) -> llvm::Error {
    Status error;
    if (value.GetAsMemoryData(reg->byte_size, bytes.data(), bytes.size(),
                              m_byte_order, error, reg->name) != bytes.size())
      return llvm::createStringError(llvm::inconvertibleErrorCode(), "%s",
                                     error.AsCString());
    return llvm::Error::success();
  };

  // A zero-extending write only requires the parent's storage. Encode into
  // the low bytes of the zero-initialized parent in the target byte order.
  const auto *target = location;
  uint32_t size = reg->byte_size;
  if (reg->zero_extend_parent != RegisterID::Invalid) {
    target = Find(reg->zero_extend_parent);
    if (!target || !target->IsStored())
      return llvm::createStringError("zero-extension parent is unavailable");
    size = description.Find(reg->zero_extend_parent)->byte_size;
  }
  if (auto error = CheckBuffers(*this, *target, buffers))
    return error;

  if (target == location && value.GetByteSize() == size) {
    auto direct = DirectBytes(*target, size, buffers);
    if (!direct.empty())
      return encode(direct);
  }

  llvm::SmallVector<uint8_t, 32> bytes(size, 0);
  const size_t offset =
      m_byte_order == lldb::eByteOrderBig ? size - reg->byte_size : 0;
  auto part = llvm::MutableArrayRef(bytes).slice(offset, reg->byte_size);
  if (auto error = encode(part))
    return error;
  if (auto error = CheckInactiveLanes(*location, part))
    return error;
  return StoreBytes(*target, bytes, m_byte_order, buffers);
}

bool RegisterLayout::HasSameStorage(const RegisterLayout &other) const {
  if (!m_schema || !other.m_schema || m_byte_order != other.m_byte_order ||
      m_buffers.size() != other.m_buffers.size() ||
      m_locations.size() != other.m_locations.size() ||
      m_schema->GetRegisters().size() != other.m_schema->GetRegisters().size())
    return false;

  for (const auto &[id, buffer] : m_buffers) {
    const auto *rhs = other.FindBuffer(id);
    if (!rhs || buffer.byte_size != rhs->byte_size)
      return false;
  }

  for (const auto &reg : m_schema->GetRegisters()) {
    const auto *rhs = other.m_schema->Find(reg.id);
    if (!rhs || reg.name != rhs->name || reg.byte_size != rhs->byte_size ||
        reg.encoding != rhs->encoding || reg.numbers != rhs->numbers ||
        reg.constant_value != rhs->constant_value ||
        reg.value_registers != rhs->value_registers ||
        reg.value_byte_offset != rhs->value_byte_offset ||
        reg.zero_extend_parent != rhs->zero_extend_parent)
      return false;
  }

  for (auto [i, slot] : llvm::enumerate(m_locations)) {
    const auto *rhs = other.Find(m_schema->GetRegisterAtIndex(i)->id);
    if (slot.has_value() != (rhs != nullptr))
      return false;
    if (!slot)
      continue;
    const auto &location = *slot;
    if (location.IsUnavailable() != rhs->IsUnavailable() ||
        location.IsZeroFilled() != rhs->IsZeroFilled() ||
        location.GetConversion() != rhs->GetConversion() ||
        bool(location.GetConstant()) != bool(rhs->GetConstant()) ||
        (location.GetConstant() &&
         *location.GetConstant() != *rhs->GetConstant()))
      return false;
    auto ranges = location.GetRequiredRanges();
    auto other_ranges = rhs->GetRequiredRanges();
    if (ranges.size() != other_ranges.size())
      return false;
    for (size_t index = 0; index < ranges.size(); ++index) {
      const auto &a = ranges[index];
      const auto &b = other_ranges[index];
      if (a.buffer != b.buffer || a.byte_offset != b.byte_offset ||
          a.byte_size != b.byte_size || a.value_offset != b.value_offset)
        return false;
    }
  }

  return true;
}

using namespace lldb;

void RegisterLayoutBuilder::Map(RegisterID id, RegisterBufferID buffer,
                                uint32_t offset) {
  auto *reg = m_layout.m_schema ? m_layout.m_schema->Find(id) : nullptr;
  MapBytes(id, {buffer, offset, reg ? reg->byte_size : 0, 0});
}

void RegisterLayoutBuilder::MapBytes(RegisterID id,
                                     RegisterByteMapping mapping) {
  m_mappings[id].push_back(mapping);
}

llvm::Expected<RegisterLayout> RegisterLayoutBuilder::Build() && {
  const auto &schema = m_layout.m_schema;
  const auto order = m_layout.m_byte_order;
  if (!schema || (order != eByteOrderLittle && order != eByteOrderBig))
    return llvm::createStringError("invalid register layout");
  if (m_invalid_buffer)
    return llvm::createStringError("empty or duplicate register buffer");

  auto &mappings = m_mappings;
  for (auto &[id, ranges] : mappings) {
    const auto *reg = schema->Find(id);
    if (!reg || !reg->constant_value.empty() ||
        reg->value_registers.size() == 1)
      return llvm::createStringError("invalid storage for register");
    llvm::sort(ranges, [](const auto &a, const auto &b) {
      return a.value_offset < b.value_offset;
    });
    uint32_t end = 0;
    for (const auto &[index, range] : llvm::enumerate(ranges)) {
      auto *buffer = m_layout.FindBuffer(range.buffer);
      if (!buffer || range.byte_offset > buffer->byte_size ||
          range.byte_size > buffer->byte_size - range.byte_offset)
        return llvm::createStringError("register exceeds buffer");
      if (!range.byte_size || range.value_offset != end ||
          range.byte_size > reg->byte_size - end)
        return llvm::createStringError("invalid byte mapping for '%s'",
                                       reg->name.c_str());
      // Different registers can overlap. Within one value, two writes to
      // the same destination bytes would silently lose part of that value.
      for (const auto &other : llvm::ArrayRef(ranges).take_front(index))
        if (range.buffer == other.buffer &&
            range.byte_offset < other.byte_offset + other.byte_size &&
            other.byte_offset < range.byte_offset + range.byte_size)
          return llvm::createStringError("overlapping register destinations");
      end += range.byte_size;
    }
    if (end != reg->byte_size)
      return llvm::createStringError("incomplete register mapping");
  }

  for (auto &[id, ranges] : mappings) {
    if (order == eByteOrderBig) {
      uint32_t size = schema->Find(id)->byte_size;
      for (auto &range : ranges)
        range.value_offset = size - range.value_offset - range.byte_size;
    }
    AddLocation(id, RegisterLocation::Split(std::move(ranges)));
  }
  if (m_invalid_location)
    return llvm::createStringError("invalid or duplicate register location");
  if (auto error = m_layout.ResolveAliases())
    return std::move(error);
  return std::move(m_layout);
}
