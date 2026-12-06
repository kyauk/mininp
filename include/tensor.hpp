#pragma once

#include "storage.hpp"
#include <vector>

namespace mininumpy {

// Public argument and return types. These do not specify a private representation.
using Shape = std::vector<std::size_t>;

class Tensor {
public:
    // Create an owning FP32 array. Rank and extents must be positive
    // (invalid_argument). Unrepresentable element or byte counts are overflow_error.
    // Allocation failure is bad_alloc. Write each element before its first read.
    explicit Tensor(const Shape& shape);
    // Same shape rules. Copy values in logical row-major order. A count mismatch
    // is invalid_argument. Neither input needs to outlive the constructed tensor.
    Tensor(const Shape& shape, const std::vector<float>& values);
    // Copy the logical values. Copies of owning arrays are independent.
    Tensor(const Tensor& other);
    // Replace contents by copy, returning *this. Self-copy preserves values.
    Tensor& operator=(const Tensor& other);
    // Transfer the array, leaving other safely destructible.
    Tensor(Tensor&& other);
    // Replace contents by transfer and return *this. The source may be destroyed.
    Tensor& operator=(Tensor&& other);
    // Relinquish this tensor's resources, including after a move.
    ~Tensor() noexcept;

    // Return a shape by value, its rank, or its element count respectively.
    Shape shape() const;
    std::size_t rank() const;
    std::size_t size() const;
    // Borrow an element of this live tensor. Wrong index rank is invalid_argument.
    // A coordinate outside its dimension is out_of_range. References may expire
    // on replacement, move or destruction. The const overload permits reads only.
    float& at(const Shape& index);
    const float& at(const Shape& index) const;

    // Return the same logical sequence with new_shape. Constructor shape rules
    // apply. A different element count is invalid_argument.
    Tensor reshape(const Shape& new_shape) const;
    // Return a rank-two tensor with exchanged axes. Other ranks are invalid_argument.
    Tensor transpose() const;
    // Return the logical row-major sequence as a rank-one tensor.
    Tensor flatten() const;
    // Each transform may copy or share values. Document each choice. Every
    // result remains usable after its source is destroyed. Inputs retain shape.

private:
    // TODO Part 2: supply your private design.
};

} // namespace mininumpy
