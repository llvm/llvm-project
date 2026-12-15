//===--- OptimizedStructLayout.cpp - Optimal data layout algorithm ----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements the performOptimizedStructLayout interface.
//
//===----------------------------------------------------------------------===//

#include "llvm/Support/OptimizedStructLayout.h"
#include <optional>

using namespace llvm;

using Field = OptimizedStructLayoutField;

#ifndef NDEBUG
static void checkValidLayout(
    ArrayRef<Field> Fields, uint64_t Size, Align MaxAlign,
    function_ref<bool(const Field *A, const Field *B)> lifetimeOverlaps) {
  // Iterate from the start of the struct to the end.
  uint64_t LastOffset = 0;
  uint64_t LastEnd = 0;
  Align ComputedMaxAlign;
  // Fields intersecting the current offset, only used when lifetimeOverlaps is
  // set. Used to check that fields with overlapping storage are not live at the
  // same time.
  SmallVector<const Field *> LiveFields;
  for (auto &Field : Fields) {
    assert(Field.hasFixedOffset() &&
           "didn't assign a fixed offset to field");
    assert(isAligned(Field.Alignment, Field.Offset) &&
           "didn't assign a correctly-aligned offset to field");
    if (!lifetimeOverlaps) {
      assert(Field.Offset >= LastEnd &&
             "didn't assign offsets in ascending order");
    } else {
      assert(Field.Offset >= LastOffset &&
             "didn't assign offsets in ascending order");
      // Check for overlapping lifetimes
      llvm::erase_if(LiveFields, [&](const ::Field *F) {
        return F->getEndOffset() <= Field.Offset;
      });
      for (auto *Live : LiveFields) {
        assert(!lifetimeOverlaps(&Field, Live) &&
               "fields that are live at the same time overlap");
      }
      LiveFields.push_back(&Field);
    }
    LastEnd = std::max(LastEnd, Field.getEndOffset());
    LastOffset = Field.Offset;
    assert(Field.Alignment <= MaxAlign &&
           "didn't compute MaxAlign correctly");
    ComputedMaxAlign = std::max(Field.Alignment, MaxAlign);
  }
  assert(LastEnd == Size && "didn't compute LastEnd correctly");
  assert(ComputedMaxAlign == MaxAlign && "didn't compute MaxAlign correctly");
}
#endif

std::pair<uint64_t, Align> llvm::performOptimizedStructLayout(
    MutableArrayRef<Field> Fields,
    function_ref<bool(const Field *A, const Field *B)> lifetimeOverlaps) {
#ifndef NDEBUG
  // Do some simple precondition checks.
  {
    bool InFixedPrefix = true;
    size_t LastEnd = 0;
    for (auto &Field : Fields) {
      assert(Field.Size > 0 && "field of zero size");
      if (Field.hasFixedOffset()) {
        assert(InFixedPrefix &&
               "fixed-offset fields are not a strict prefix of array");
        assert(LastEnd <= Field.Offset &&
               "fixed-offset fields overlap or are not in order");
        LastEnd = Field.getEndOffset();
        assert(LastEnd > Field.Offset &&
               "overflow in fixed-offset end offset");
      } else {
        InFixedPrefix = false;
      }
    }
  }
#endif

  // Do an initial pass over the fields.
  Align MaxAlign;

  // Find the first flexible-offset field, tracking MaxAlign.
  auto FirstFlexible = Fields.begin(), E = Fields.end();
  while (FirstFlexible != E && FirstFlexible->hasFixedOffset()) {
    MaxAlign = std::max(MaxAlign, FirstFlexible->Alignment);
    ++FirstFlexible;
  }

  // If there are no flexible fields, we're done.
  if (FirstFlexible == E) {
    uint64_t Size = 0;
    if (!Fields.empty())
      Size = Fields.back().getEndOffset();

#ifndef NDEBUG
    checkValidLayout(Fields, Size, MaxAlign, lifetimeOverlaps);
#endif
    return {Size, MaxAlign};
  }

  // Walk over the flexible-offset fields, tracking MaxAlign and
  // assigning them a unique number in order of their appearance.
  // We'll use this unique number in the comparison below so that
  // we can use array_pod_sort, which isn't stable.  We won't use it
  // past that point.
  {
    uintptr_t UniqueNumber = 0;
    for (auto I = FirstFlexible; I != E; ++I) {
      I->Scratch = reinterpret_cast<void*>(UniqueNumber++);
      MaxAlign = std::max(MaxAlign, I->Alignment);
    }
  }

  // Sort the flexible elements in order of decreasing alignment,
  // then decreasing size, and then the original order as recorded
  // in Scratch.  The decreasing-size aspect of this is only really
  // important if we get into the gap-filling stage below, but it
  // doesn't hurt here.
  array_pod_sort(FirstFlexible, E,
                 [](const Field *lhs, const Field *rhs) -> int {
    // Decreasing alignment.
    if (lhs->Alignment != rhs->Alignment)
      return (lhs->Alignment < rhs->Alignment ? 1 : -1);

    // Decreasing size.
    if (lhs->Size != rhs->Size)
      return (lhs->Size < rhs->Size ? 1 : -1);

    // Original order.
    auto lhsNumber = reinterpret_cast<uintptr_t>(lhs->Scratch);
    auto rhsNumber = reinterpret_cast<uintptr_t>(rhs->Scratch);
    if (lhsNumber != rhsNumber)
      return (lhsNumber < rhsNumber ? -1 : 1);

    return 0;
  });

  // Do a quick check for whether that sort alone has given us a perfect
  // layout with no interior padding.  This is very common: if the
  // fixed-layout fields have no interior padding, and they end at a
  // sufficiently-aligned offset for all the flexible-layout fields,
  // and the flexible-layout fields all have sizes that are multiples
  // of their alignment, then this will reliably trigger.
  // Lifetime optimizations happen below. Skip if we need to do them.
  if (!lifetimeOverlaps) {
    bool HasPadding = false;
    uint64_t LastEnd = 0;

    // Walk the fixed-offset fields.
    for (auto I = Fields.begin(); I != FirstFlexible; ++I) {
      assert(I->hasFixedOffset());
      if (LastEnd != I->Offset) {
        HasPadding = true;
        break;
      }
      LastEnd = I->getEndOffset();
    }

    // Walk the flexible-offset fields, optimistically assigning fixed
    // offsets.  Note that we maintain a strict division between the
    // fixed-offset and flexible-offset fields, so if we end up
    // discovering padding later in this loop, we can just abandon this
    // work and we'll ignore the offsets we already assigned.
    if (!HasPadding) {
      for (auto I = FirstFlexible; I != E; ++I) {
        auto Offset = alignTo(LastEnd, I->Alignment);
        if (LastEnd != Offset) {
          HasPadding = true;
          break;
        }
        I->Offset = Offset;
        LastEnd = I->getEndOffset();
      }
    }

    // If we already have a perfect layout, we're done.
    if (!HasPadding) {
#ifndef NDEBUG
      checkValidLayout(Fields, LastEnd, MaxAlign, lifetimeOverlaps);
#endif
      return {LastEnd, MaxAlign};
    }
  }

  // The algorithm sketch at this point is as follows.
  //
  // Starting at offset 0, we iterate over potential offsets to place
  // fields, greedily trying to fit as much as possible.  Find the
  // "best" flexible-offset field according to the criteria below.  If
  // no such field exists, proceed to the next offset.  Otherwise, add
  // the field and repeat until all fields are placed.
  //
  // If we have lifetime information for fields available, we want
  // fields to share memory if possible.  In the worst case, if all
  // lifetimes overlap, we want to end up with the same layout as if
  // there were no lifetime information.
  //
  // The "best" field is chosen by the following criteria, considered
  // strictly in order:
  //
  // - A field is preferred if it fits at an earlier offset.
  // - A field is preferred if it is more aligned.
  // - A field is preferred if it is larger.
  // - A field is preferred if it appeared earlier in the initial order.
  //
  // Minimizing leading padding is a greedy attempt to avoid padding
  // entirely.  Preferring more-aligned fields is an attempt to eliminate
  // stricter constraints earlier, with the idea that weaker alignment
  // constraints may be resolvable with less padding elsewhere.  These
  // These two rules are sufficient to ensure that we get the optimal
  // layout in the "C-style" case.  Preferring larger fields tends to take
  // better advantage of large gaps and may be more likely to have a size
  // that's a multiple of a useful alignment.  Preferring the initial
  // order may help somewhat with locality but is mostly just a way of
  // ensuring deterministic output.
  //
  // Note that this algorithm does not guarantee a minimal layout.  Picking
  // a larger object greedily may leave a gap that cannot be filled as
  // efficiently.  Unfortunately, solving this perfectly is an NP-complete
  // problem (by reduction from bin-packing: let B_i be the bin sizes and
  // O_j be the object sizes; add fixed-offset fields such that the gaps
  // between them have size B_i, and add flexible-offset fields with
  // alignment 1 and size O_j; if the layout size is equal to the end of
  // the last fixed-layout field, the objects fit in the bins; note that
  // this doesn't even require the complexity of alignment).

  // The implementation below is essentially just an optimized version of
  // scanning the list of remaining fields looking for the best, which
  // would be O(n^2).  In the worst case, it doesn't improve on that.
  // However, in practice it'll just scan the array of alignment bins
  // and consider the first few elements from one or two bins.  The
  // number of bins is bounded by a small constant: alignments are powers
  // of two that are vanishingly unlikely to be over 64 and fairly unlikely
  // to be over 8.  And multiple elements only need to be considered when
  // filling a gap between fixed-offset fields, which doesn't happen very
  // often.  We could use a data structure within bins that optimizes for
  // finding the best-sized match, but it would require allocating memory
  // and copying data, so it's unlikely to be worthwhile.


  // Start by organizing the flexible-offset fields into bins according to
  // their alignment.  We expect a small enough number of bins that we
  // don't care about the asymptotic costs of walking this.
  struct AlignmentQueue {
    /// The minimum size of anything currently in this queue.
    uint64_t MinSize;

    /// The head of the queue.  A singly-linked list.  The order here should
    /// be consistent with the earlier sort, i.e. the elements should be
    /// monotonically descending in size and otherwise in the original order.
    ///
    /// We remove the queue from the array as soon as this is empty.
    OptimizedStructLayoutField *Head;

    /// The alignment requirement of the queue.
    Align Alignment;

    static Field *getNext(Field *Cur) {
      return static_cast<Field *>(Cur->Scratch);
    }
  };

  // Iterator over fields in alignment queues, handling the switching to the
  // next queue. Also allows removing an element and continuing to iterate.
  struct AlignmentQueueIterator {
    AlignmentQueue *CurQueue = nullptr;
    AlignmentQueue *EndQueue = nullptr;
    Field *Cur = nullptr;
    Field *Last = nullptr;

    AlignmentQueueIterator(AlignmentQueue *Queue, AlignmentQueue *End)
        : CurQueue(Queue), EndQueue(End) {
      Cur = Queue->Head;
    }

    void next() {
      assert(Cur != nullptr);
      assert(CurQueue != EndQueue);

      Last = Cur;
      Cur = CurQueue->getNext(Cur);
      if (!Cur) {
        // Switch to next queue
        ++CurQueue;
        if (CurQueue != EndQueue) {
          Last = nullptr;
          Cur = CurQueue->Head;
        }
      }
    }

    // If the iterator is valid or at the end.
    explicit operator bool() const { return CurQueue != EndQueue; }
  };

  SmallVector<AlignmentQueue, 8> FlexibleFieldsByAlignment;
  for (auto I = FirstFlexible; I != E; ) {
    auto Head = I;
    auto Alignment = I->Alignment;

    uint64_t MinSize = I->Size;
    auto LastInQueue = I;
    for (++I; I != E && I->Alignment == Alignment; ++I) {
      LastInQueue->Scratch = I;
      LastInQueue = I;
      MinSize = std::min(MinSize, I->Size);
    }
    LastInQueue->Scratch = nullptr;

    FlexibleFieldsByAlignment.push_back({MinSize, Head, Alignment});
  }

#ifndef NDEBUG
  // Verify that we set the queues up correctly.
  auto checkQueues = [&]{
    bool FirstQueue = true;
    Align LastQueueAlignment;
    for (auto &Queue : FlexibleFieldsByAlignment) {
      assert((FirstQueue || Queue.Alignment < LastQueueAlignment) &&
             "bins not in order of descending alignment");
      LastQueueAlignment = Queue.Alignment;
      FirstQueue = false;

      assert(Queue.Head && "queue was empty");
      uint64_t LastSize = ~(uint64_t)0;
      for (auto I = Queue.Head; I; I = Queue.getNext(I)) {
        assert(I->Alignment == Queue.Alignment && "bad field in queue");
        assert(I->Size <= LastSize && "queue not in descending size order");
        LastSize = I->Size;
      }
    }
  };
  checkQueues();
#endif

  /// Helper function to remove a field from a queue.
  auto spliceFromQueue = [&](AlignmentQueue *Queue, Field *Last, Field *Cur) {
    assert(Last ? Queue->getNext(Last) == Cur : Queue->Head == Cur);

    // If we're removing Cur from a non-initial position, splice it out
    // of the linked list.
    if (Last) {
      Last->Scratch = Cur->Scratch;

      // If Cur was the last field in the list, we need to update MinSize.
      // We can just use the last field's size because the list is in
      // descending order of size.
      if (!Cur->Scratch)
        Queue->MinSize = Last->Size;

    // Otherwise, replace the head.
    } else {
      if (auto NewHead = Queue->getNext(Cur))
        Queue->Head = NewHead;

      // If we just emptied the queue, destroy its bin.
      else
        FlexibleFieldsByAlignment.erase(Queue);
    }
  };

  // Erase an element and return the iterator pointing to the next field.
  auto eraseIterator = [&](AlignmentQueueIterator It) {
    bool FirstInQueue = It.CurQueue->Head == It.Cur;
    Field *Next = It.CurQueue->getNext(It.Cur);
    spliceFromQueue(It.CurQueue, It.Last, It.Cur);
    if (Next == nullptr) {
      // Move to next queue
      if (FirstInQueue) {
        // Queue got deleted. The CurQueue pointer stays the same because
        // the next queue was moved in-place.
        // The end pointer changed, so update it.
        It.EndQueue = FlexibleFieldsByAlignment.end();
      } else {
        // Move to next queue
        ++It.CurQueue;
      }
      // Initialize for next queue if it exists
      if (It.CurQueue != It.EndQueue) {
        It.Last = nullptr;
        It.Cur = It.CurQueue->Head;
      }
    } else {
      // Update Cur, Last stays the same
      It.Cur = Next;
    }
    return It;
  };

  // Do layout into a local array.  Doing this in-place on Fields is
  // not really feasible.
  SmallVector<Field, 16> Layout;
  Layout.reserve(Fields.size());

  // The struct size with all placed fields.
  uint64_t LastEnd = 0;

  // Points to the first fixed field after the currently tried offset.
  auto *FixedI = Fields.begin();

  // Iterate over the queues with ToTry and return the first field that does
  // not overlap with anything already allocated.
  // LiveFields are already placed fields intersect Offset.
  // Updates NewOffset with offsets to try next.
  auto findFirstFitting = [&](AlignmentQueueIterator ToTry,
                              ArrayRef<Field *> LiveFields, uint64_t Offset,
                              uint64_t *NewOffset) {
    while (ToTry) {
      // Check that field does not overlay with already placed fields at Offset.
      bool Fits = true;
      for (auto *F : LiveFields) {
        if (!lifetimeOverlaps || lifetimeOverlaps(ToTry.Cur, F)) {
          Fits = false;
          *NewOffset = std::min(
              *NewOffset, alignTo(F->getEndOffset(), ToTry.Cur->Alignment));
          break;
        }
      }
      if (Fits && ToTry.Cur->Size > 1) {
        // Check that field does not overlap with further fixed fields until
        // Offset+Size.
        uint64_t OffsetEnd = Offset + ToTry.Cur->Size;
        for (auto *F = FixedI; F != FirstFlexible && F->Offset < OffsetEnd;
             ++F) {
          if (!lifetimeOverlaps || lifetimeOverlaps(ToTry.Cur, F)) {
            Fits = false;
            *NewOffset = std::min(
                *NewOffset, alignTo(F->getEndOffset(), ToTry.Cur->Alignment));
            break;
          }
        }
      }

      if (Fits)
        return ToTry;
      ToTry.next();
    }
    // Found nothing, return the empty iterator.
    return ToTry;
  };

  // Current offset where we try to place a field.
  uint64_t Offset = 0;

  // Iterator over all fields that need to be allocated.
  AlignmentQueueIterator ToTry(FlexibleFieldsByAlignment.begin(),
                               FlexibleFieldsByAlignment.end());
  // Fields intersecting Offset.
  SmallVector<Field *> LiveFields;
  while (!FlexibleFieldsByAlignment.empty()) {
    // Add fixed fields that got in range to LiveFields.
    for (; FixedI != FirstFlexible && FixedI->Offset <= Offset; ++FixedI) {
      Layout.push_back(*FixedI);
      LastEnd = std::max(LastEnd, FixedI->getEndOffset());
      if (FixedI->getEndOffset() > Offset)
        LiveFields.push_back(FixedI);
    }

    // Find the next potentially viable offset while iterating over fields.
    // We start with the maximum and lower it whenever we find an earlier
    // opportunity.
    uint64_t NewOffset = UINT64_MAX;
    // Fields that require a larger alignment than the current offset can be
    // an option.
    if (FlexibleFieldsByAlignment.begin() != ToTry.CurQueue)
      NewOffset = alignTo(Offset + 1, (ToTry.CurQueue - 1)->Alignment);

    // Allocate all possible fields at this offset.
    while ((ToTry = findFirstFitting(ToTry, LiveFields, Offset, &NewOffset))) {
      // Field fits, add to layout, LiveFields and erase from Queue.
      ToTry.Cur->Offset = Offset;
      Layout.push_back(*ToTry.Cur);
      LiveFields.push_back(ToTry.Cur);
      LastEnd = std::max(LastEnd, ToTry.Cur->getEndOffset());
      ToTry = eraseIterator(ToTry);
    }
    if (FlexibleFieldsByAlignment.empty())
      break;
    assert(NewOffset != UINT64_MAX);
    Offset = NewOffset;

    // Reset the ToTry iterator.
    // Find first queue where the alignment allows this offset.
    auto *ToTryQueue = FlexibleFieldsByAlignment.begin();
    for (; ToTryQueue != FlexibleFieldsByAlignment.end(); ++ToTryQueue) {
      if (isAligned(ToTryQueue->Alignment, Offset))
        break;
    }
    assert(ToTryQueue != FlexibleFieldsByAlignment.end());
    ToTry = AlignmentQueueIterator(ToTryQueue, FlexibleFieldsByAlignment.end());

    // Update LiveFields.
    // Remove objects out of range for NextOffset.
    llvm::erase_if(LiveFields,
                   [&](const Field *F) { return F->getEndOffset() <= Offset; });
  }

  // Add leftover static objects if there are any.
  for (; FixedI != FirstFlexible; ++FixedI) {
    Layout.push_back(*FixedI);
    LastEnd = std::max(LastEnd, FixedI->getEndOffset());
  }

#ifndef NDEBUG
  checkQueues();
#endif

  // Copy the layout back into place.
  assert(Layout.size() == Fields.size());
  memcpy(Fields.data(), Layout.data(),
         Fields.size() * sizeof(OptimizedStructLayoutField));

#ifndef NDEBUG
  // Make a final check that the layout is valid.
  checkValidLayout(Fields, LastEnd, MaxAlign, lifetimeOverlaps);
#endif

  return {LastEnd, MaxAlign};
}
