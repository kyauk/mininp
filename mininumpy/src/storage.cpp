#include "storage.hpp"

namespace mininumpy {

// Construct an owner of the requested size.
Storage::Storage(std::size_t) {
    // TODO Part 1
    throw NotImplemented(1, "Storage::Storage");
}

// Copy the source's values.
Storage::Storage(const Storage&) {
    // TODO Part 1
    throw NotImplemented(1, "Storage::Storage");
}

// Replace contents by copy.
Storage& Storage::operator=(const Storage&) {
    // TODO Part 1
    throw NotImplemented(1, "Storage::operator=");
}

// Transfer the source's contents.
Storage::Storage(Storage&&) {
    // TODO Part 1
    throw NotImplemented(1, "Storage::Storage");
}

// Replace contents by transfer.
Storage& Storage::operator=(Storage&&) {
    // TODO Part 1
    throw NotImplemented(1, "Storage::operator=");
}

// TODO Part 1: release owned resources safely, including after a move.
Storage::~Storage() noexcept = default;

// Return the element count.
std::size_t Storage::size() const {
    // TODO Part 1
    throw NotImplemented(1, "Storage::size");
}

// Return a checked element reference.
float& Storage::at(std::size_t) {
    // TODO Part 1
    throw NotImplemented(1, "Storage::at");
}

// Return a checked element reference.
const float& Storage::at(std::size_t) const {
    // TODO Part 1
    throw NotImplemented(1, "Storage::at");
}

} // namespace mininumpy
