#pragma once

#include <cstddef>
#include <stdexcept>

namespace mininumpy {

// Starter-only diagnostic. The part number identifies the unfinished milestone.
class NotImplemented : public std::logic_error {
public:
    NotImplemented(int milestone, const char* operation)
        : std::logic_error(operation), part(milestone) {}
    const int part;
};

class Storage {
public:
    // Own count FP32 elements. Zero is invalid_argument. A byte count that
    // cannot fit in size_t is overflow_error. Allocation failure is bad_alloc.
    // Write a value before its first read.
    explicit Storage(std::size_t count);
    // Construct an independent owner containing other's values.
    Storage(const Storage& other);
    // Replace this owner's values with an independent copy. Self-copy preserves values.
    // Return *this. Allocation failure is bad_alloc.
    Storage& operator=(const Storage& other);
    // Transfer other's values. The source remains safely destructible.
    Storage(Storage&& other);
    // Replace this owner's contents by transfer. Return *this. Source may be destroyed.
    Storage& operator=(Storage&& other);
    // End ownership and release resources, including after a move.
    ~Storage() noexcept;

    // Return the number of FP32 elements in this live owner.
    std::size_t size() const;
    // Borrow one live element for writing or reading. Invalid index is out_of_range.
    // A reference is valid until replacement, move, or destruction of the owner.
    float& at(std::size_t index);
    const float& at(std::size_t index) const;

private:
    // TODO Part 1: supply your private design.
};

} // namespace mininumpy
