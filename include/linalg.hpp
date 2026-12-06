#pragma once

#include "tensor.hpp"

namespace mininumpy {

// Return the matrix product of left (m by k) and right (k by n) as a new
// m by n tensor that can outlive either operand. Preserve both inputs.
// Throw invalid_argument for non-matrices or unequal inner dimensions.
Tensor matmul(const Tensor& left, const Tensor& right);
// Same contract as matmul. Provide and measure one independent optimization.
Tensor matmul_optimized(const Tensor& left, const Tensor& right);

} // namespace mininumpy
