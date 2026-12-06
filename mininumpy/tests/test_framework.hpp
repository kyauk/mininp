#pragma once

#include "test_core.hpp"
#include "tensor.hpp"

namespace check {
inline void vector_values(const mininumpy::Tensor& actual, std::initializer_list<float> expected) {
    check::equal(actual.shape(), mininumpy::Shape{expected.size()}, "vector shape");
    std::size_t i = 0;
    for (float v : expected) {
        near(actual.at({i}), v, "index " + show(i));
        ++i;
    }
}
inline void matrix(const mininumpy::Tensor& actual,
                   std::initializer_list<std::initializer_list<float>> expected) {
    check::equal(actual.shape(), mininumpy::Shape{expected.size(), expected.begin()->size()}, "matrix shape");
    std::size_t row = 0;
    for (const auto& values : expected) {
        std::size_t col = 0;
        for (float v : values) {
            mininumpy::Shape index{row, col++};
            near(actual.at(index), v, "index " + show(index));
        }
        ++row;
    }
}
} // namespace check
