#include "tensor.hpp"

namespace mininumpy {

// Construct an owner of the requested shape.
Tensor::Tensor(const Shape&) {
    // TODO Part 2
    throw NotImplemented(2, "Tensor::Tensor");
}

// Initialize from logical row-major values.
Tensor::Tensor(const Shape&, const std::vector<float>&) {
    // TODO Part 2
    throw NotImplemented(2, "Tensor::Tensor");
}

// Copy the source's values.
Tensor::Tensor(const Tensor&) {
    // TODO Part 2
    throw NotImplemented(2, "Tensor::Tensor");
}

// Replace contents by copy.
Tensor& Tensor::operator=(const Tensor&) {
    // TODO Part 2
    throw NotImplemented(2, "Tensor::operator=");
}

// Transfer the source's contents.
Tensor::Tensor(Tensor&&) {
    // TODO Part 2
    throw NotImplemented(2, "Tensor::Tensor");
}

// Replace contents by transfer.
Tensor& Tensor::operator=(Tensor&&) {
    // TODO Part 2
    throw NotImplemented(2, "Tensor::operator=");
}

// TODO Part 2: release owned resources safely, including after a move.
Tensor::~Tensor() noexcept = default;

// Return the logical shape.
Shape Tensor::shape() const {
    // TODO Part 2
    throw NotImplemented(2, "Tensor::shape");
}

// Return the rank.
std::size_t Tensor::rank() const {
    // TODO Part 2
    throw NotImplemented(2, "Tensor::rank");
}

// Return the element count.
std::size_t Tensor::size() const {
    // TODO Part 2
    throw NotImplemented(2, "Tensor::size");
}

// Return a checked element reference.
float& Tensor::at(const Shape&) {
    // TODO Part 2
    throw NotImplemented(2, "Tensor::at");
}

// Return a checked element reference.
const float& Tensor::at(const Shape&) const {
    // TODO Part 2
    throw NotImplemented(2, "Tensor::at");
}

} // namespace mininumpy
