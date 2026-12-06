#pragma once

#include "tensor.hpp"

namespace mininumpy {

// Binary operations return a new result and preserve the operands. Require
// equal shapes (invalid_argument on mismatch), with the addition exception below.
// Scalar overloads use the scalar as the right operand and preserve tensor shape.
// Results can outlive the operands. Document the policy for zero divisors.
// Add corresponding values. Also accept a matrix plus a final-dimension vector.
Tensor add(const Tensor& left, const Tensor& right);
// Add the scalar to each value.
Tensor add(const Tensor& left, float right);

// Subtract right from left at each position.
Tensor subtract(const Tensor& left, const Tensor& right);
// Subtract the scalar from each value.
Tensor subtract(const Tensor& left, float right);

// Multiply corresponding values.
Tensor multiply(const Tensor& left, const Tensor& right);
// Multiply each value by the scalar.
Tensor multiply(const Tensor& left, float right);

// Divide left by right at each position.
Tensor divide(const Tensor& left, const Tensor& right);
// Divide each value by the scalar.
Tensor divide(const Tensor& left, float right);

// Return the FP32 sum, arithmetic mean or greatest value over all elements,
// respectively. Accept any live, positive-sized tensor and preserve its values.
float sum(const Tensor& input);
float mean(const Tensor& input);
float maximum(const Tensor& input);

} // namespace mininumpy
