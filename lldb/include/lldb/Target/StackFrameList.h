//===-- StackFrameList.h ----------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_TARGET_STACKFRAMELIST_H
#define LLDB_TARGET_STACKFRAMELIST_H

#include <memory>
#include <mutex>
#include <vector>

#include "lldb/Target/StackFrame.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/RWMutex.h"

namespace lldb_private {

class ScriptedThread;

/// A sequence of stack frames, some possibly null, that finds a frame by
/// StackID without a linear search.
class StackFrameCollection {
public:
  using const_iterator = std::vector<lldb::StackFrameSP>::const_iterator;

  size_t size() const { return m_frames.size(); }
  bool empty() const { return m_frames.empty(); }
  const lldb::StackFrameSP &operator[](size_t idx) const {
    return m_frames[idx];
  }
  const lldb::StackFrameSP &front() const { return m_frames.front(); }
  const lldb::StackFrameSP &back() const { return m_frames.back(); }
  const_iterator begin() const { return m_frames.begin(); }
  const_iterator end() const { return m_frames.end(); }

  void push_back(lldb::StackFrameSP frame_sp);
  void resize(size_t size);
  void clear();
  void Replace(uint32_t idx, lldb::StackFrameSP frame_sp);

  /// Returns the frame with the lowest index whose StackID is \p stack_id, or
  /// nullptr.
  lldb::StackFrameSP Find(const StackID &stack_id) const;

private:
  void AddToIndex(uint32_t idx);
  void RemoveFromIndex(uint32_t idx);

  std::vector<lldb::StackFrameSP> m_frames;

  /// Maps the call frame address of each non-null frame to the indices of the
  /// frames with that address, in increasing order.
  llvm::DenseMap<lldb::addr_t, llvm::SmallVector<uint32_t, 2>> m_indices_by_cfa;
};

class StackFrameList : public std::enable_shared_from_this<StackFrameList> {
public:
  // Constructors and Destructors
  StackFrameList(Thread &thread, const lldb::StackFrameListSP &prev_frames_sp,
                 bool show_inline_frames,
                 lldb::frame_list_id_t provider_id = 0);

  virtual ~StackFrameList();

  /// Get the number of visible frames. Frames may be created if \p can_create
  /// is true. Synthetic (inline) frames expanded from the concrete frame #0
  /// (aka invisible frames) are not included in this count.
  uint32_t GetNumFrames(bool can_create = true);

  /// Get the frame at index \p idx. Invisible frames cannot be indexed.
  lldb::StackFrameSP GetFrameAtIndex(uint32_t idx);

  /// Get the first visible frame whose concrete frame index is \p unwind_idx,
  /// or nullptr if there is none. Unlike \ref GetFrameAtIndex, this cannot
  /// return the artificial frame of a tail call.
  lldb::StackFrameSP GetFrameWithConcreteFrameIndex(uint32_t unwind_idx);

  /// Retrieve the stack frame with the given ID \p stack_id.
  lldb::StackFrameSP GetFrameWithStackID(const StackID &stack_id);

  /// Mark a stack frame as the currently selected frame and return its index.
  uint32_t SetSelectedFrame(lldb_private::StackFrame *frame);

  /// Resets the selected frame index of this object.
  void ClearSelectedFrameIndex();

  /// Returns \p true if the next frame is hidden.
  bool IsNextFrameHidden(lldb_private::StackFrame &frame);

  /// Returns \p true if the previous frame is hidden.
  bool IsPreviousFrameHidden(lldb_private::StackFrame &frame);

  /// Returns the stack frame marker depending on if \p frame_sp:
  /// @li is selected: *
  /// @li is the first non hidden frame: ﹍
  /// @li is the last non hidden frame: ﹉
  ///
  /// If the terminal does not support Unicode rendering, the hidden frame
  /// markers are replaced with whitespaces.
  std::string GetFrameMarker(lldb::StackFrameSP frame_sp,
                             lldb::StackFrameSP selected_frame_sp,
                             bool show_hidden_marker);

  /// Get the currently selected frame index.
  /// We should only call SelectMostRelevantFrame if (a) the user hasn't already
  /// selected a frame, and (b) if this really is a user facing
  /// "GetSelectedFrame".  SMRF runs the frame recognizers which can do
  /// arbitrary work that ends up being dangerous to do internally.  Also,
  /// for most internal uses we don't actually want the frame changed by the
  /// SMRF logic.  So unless this is in a command or SB API, you should
  /// pass false here.
  uint32_t
  GetSelectedFrameIndex(SelectMostRelevant select_most_relevant_frame);

  /// Get the index of the concrete frame the selected frame belongs to, which
  /// is 0 until a frame is selected. A concrete frame can have inlined frames
  /// above it, so this is not the index \ref GetSelectedFrameIndex returns.
  /// Unlike the other ways of looking at the selection, this neither builds the
  /// frames nor waits for the frame list, so it can be called while frames are
  /// being fetched, from code that is run by the unwinder.
  uint32_t GetSelectedConcreteFrameIndex();

  /// Mark a stack frame as the currently selected frame using the frame index
  /// \p idx. Like \ref GetFrameAtIndex, invisible frames cannot be selected.
  bool SetSelectedFrameByIndex(uint32_t idx);

  /// If the current inline depth (i.e the number of invisible frames) is valid,
  /// subtract it from \p idx. Otherwise simply return \p idx.
  uint32_t GetVisibleStackFrameIndex(uint32_t idx) {
    if (m_current_inlined_depth < UINT32_MAX)
      return idx - m_current_inlined_depth;
    else
      return idx;
  }

  /// Calculate and set the current inline depth. This may be used to update
  /// the StackFrameList's set of inline frames when execution stops, e.g when
  /// a breakpoint is hit.
  void CalculateCurrentInlinedDepth();

  /// If the currently selected frame comes from the currently selected thread,
  /// point the default file and line of the thread's target to the location
  /// specified by the frame.
  void SetDefaultFileAndLineToSelectedFrame();

  /// Clear the cache of frames.
  void Clear();

  void Dump(Stream *s);

  /// If \p stack_frame_ptr is contained in this StackFrameList, return its
  /// wrapping shared pointer.
  lldb::StackFrameSP
  GetStackFrameSPForStackFramePtr(StackFrame *stack_frame_ptr);

  size_t GetStatus(Stream &strm, uint32_t first_frame, uint32_t num_frames,
                   bool show_frame_info, uint32_t num_frames_with_source,
                   bool show_unique = false, bool show_hidden = false,
                   bool show_hidden_marker = true,
                   bool show_selected_frame = false);

  /// Returns whether we have currently fetched all the frames of a stack.
  bool WereAllFramesFetched() const;

  /// Get the thread associated with this frame list.
  Thread &GetThread() const { return m_thread; }

  /// Get the unique identifier for this frame list.
  lldb::frame_list_id_t GetIdentifier() const { return m_identifier; }

protected:
  friend class Thread;
  friend class ScriptedFrameProvider;
  friend class ScriptedThread;

  /// Use this API to build a stack frame list (used for scripted threads, for
  /// instance.)  This API is not meant for StackFrameLists that have unwinders
  /// and partake in lazy stack filling (using GetFramesUpTo).  Rather if you
  /// are building StackFrameLists with this API, you should build the entire
  /// list before making it available for use.
  bool SetFrameAtIndex(uint32_t idx, lldb::StackFrameSP &frame_sp);

  /// Ensures that frames up to (and including) `end_idx` are realized in the
  /// StackFrameList.  `end_idx` can be larger than the actual number of frames,
  /// in which case all the frames will be fetched.  Acquires the writer end of
  /// the list mutex.
  /// Returns true if the function was interrupted, false otherwise.
  /// Callers should first check (under the shared mutex) whether we need to
  /// fetch frames or not.
  bool GetFramesUpTo(uint32_t end_idx, InterruptionControl allow_interrupt);

  // This should be called with either the reader or writer end of the list
  // mutex held:
  bool GetAllFramesFetched() const {
    return m_concrete_frames_fetched == UINT32_MAX;
  }

  // This should be called with the writer end of the list mutex held.
  void SetAllFramesFetched() { m_concrete_frames_fetched = UINT32_MAX; }

  bool DecrementCurrentInlinedDepth();

  void ResetCurrentInlinedDepth();

  uint32_t GetCurrentInlinedDepth();

  void SetCurrentInlinedDepth(uint32_t new_depth);

  /// Calls into the stack frame recognizers and stop info to set the most
  /// relevant frame.  This can call out to arbitrary user code so it can't
  /// hold the StackFrameList mutex.
  void SelectMostRelevantFrame();

  using const_iterator = StackFrameCollection::const_iterator;

  /// The thread this frame list describes.
  Thread &m_thread;

  /// The old stack frame list.
  // TODO: The old stack frame list is used to fill in missing frame info
  // heuristically when it's otherwise unavailable (say, because the unwinder
  // fails). We should have stronger checks to make sure that this is a valid
  // source of information.
  lldb::StackFrameListSP m_prev_frames_sp;

  /// A mutex for this frame list.  The only public API that requires the
  /// unique lock is Clear.  All other clients take the shared lock, though
  /// if we need more frames we may swap shared for unique to fulfill that
  /// requirement.
  mutable llvm::sys::RWMutex m_list_mutex;

  // Setting the inlined depth should be protected against other attempts to
  // change it, but since it doesn't mutate the list itself, we can limit the
  // critical regions it produces by having a separate mutex.
  mutable std::mutex m_inlined_depth_mutex;

  /// A cache of frames. This may need to be updated when the program counter
  /// changes.
  StackFrameCollection m_frames;

  /// The currently selected frame. An optional is used to record whether anyone
  /// has set the selected frame on this stack yet. We only let recognizers
  /// change the frame if this is the first time GetSelectedFrame is called.
  ///
  /// Thread-safety:
  /// This member is not protected by a mutex.
  /// LLDB really only should have an opinion about the selected frame index
  /// when a process stops, before control gets handed back to the user.
  /// After that, it's up to them to change it whenever they feel like it.
  /// If two parts of lldb decided they wanted to be in control of the selected
  /// frame index on stop the right way to fix it would need to be some explicit
  /// negotiation for who gets to control this.
  std::optional<uint32_t> m_selected_frame_idx;

  /// The concrete frame index of the selected frame, which is where it is
  /// unwound from. It is set and reset together with m_selected_frame_idx.
  uint32_t m_selected_concrete_frame_idx = 0;

  /// Protect access to m_selected_frame_idx and m_selected_concrete_frame_idx.
  /// Always acquire after m_list_mutex to avoid lock inversion. A recursive
  /// mutex because GetSelectedFrameIndex may indirectly call SetSelectedFrame.
  std::recursive_mutex m_selected_frame_mutex;

  /// The number of concrete frames fetched while filling the frame list. This
  /// is only used when synthetic frames are enabled.
  uint32_t m_concrete_frames_fetched;

  /// The number of synthetic function activations (invisible frames) expanded
  /// from the concrete frame #0 activation.
  // TODO: Use an optional instead of UINT32_MAX to denote invalid values.
  uint32_t m_current_inlined_depth;

  /// The program counter value at the currently selected synthetic activation.
  /// This is only valid if m_current_inlined_depth is valid.
  // TODO: Use an optional instead of UINT32_MAX to denote invalid values.
  lldb::addr_t m_current_inlined_pc;

  /// Whether or not to show synthetic (inline) frames. Immutable.
  const bool m_show_inlined_frames;

  /// Unique identifier for this frame list instance.
  lldb::frame_list_id_t m_identifier = 0;

  /// Returns true if fetching frames was interrupted, false otherwise.
  virtual bool FetchFramesUpTo(uint32_t end_idx,
                               InterruptionControl allow_interrupt);

private:
  uint32_t SetSelectedFrameNoLock(lldb_private::StackFrame *frame);
  lldb::StackFrameSP GetFrameAtIndexNoLock(uint32_t idx,
                                           llvm::sys::ScopedReader &guard);

  /// @{
  /// These two Fetch frames APIs and SynthesizeTailCallFrames are called in
  /// GetFramesUpTo, they are the ones that actually add frames.  They must be
  /// called with the writer end of the list mutex held.
  ///
  /// Not currently interruptible so returns void.
  /// }@
  void FetchOnlyConcreteFramesUpTo(uint32_t end_idx);
  void SynthesizeTailCallFrames(StackFrame &next_frame);

  /// Synthesize inline frames for \p frame_sp by walking the inlined
  /// scope chain via GetParentOfInlinedScope and appending frames to the
  /// list. Returns the number of inline frames created.
  uint32_t SynthesizeInlineFrames(lldb::StackFrameSP frame_sp,
                                  lldb::addr_t cfa);

  StackFrameList(const StackFrameList &) = delete;
  const StackFrameList &operator=(const StackFrameList &) = delete;
};

/// A StackFrameList that wraps another StackFrameList and uses a
/// SyntheticFrameProvider to lazily provide frames from either the provider
/// or the underlying real stack frame list.
class SyntheticStackFrameList : public StackFrameList {
public:
  SyntheticStackFrameList(Thread &thread, lldb::StackFrameListSP input_frames,
                          const lldb::StackFrameListSP &prev_frames_sp,
                          bool show_inline_frames,
                          lldb::SyntheticFrameProviderSP provider_sp,
                          uint64_t provider_id);

protected:
  /// Override FetchFramesUpTo to lazily return frames from the provider
  /// or from the actual stack frame list.
  bool FetchFramesUpTo(uint32_t end_idx,
                       InterruptionControl allow_interrupt) override;

private:
  /// The input stack frame list that the provider transforms.
  /// This could be a real StackFrameList or another SyntheticStackFrameList.
  lldb::StackFrameListSP m_input_frames;

  /// The provider that transforms the input frames.
  lldb::SyntheticFrameProviderSP m_provider;
};

} // namespace lldb_private

#endif // LLDB_TARGET_STACKFRAMELIST_H
