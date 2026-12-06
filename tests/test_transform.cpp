#include "test_framework.hpp"

using namespace mininumpy;

namespace {
Tensor sample() { return Tensor({2,3}, {1,2,3,4,5,6}); }

// Observe the declared freedom to copy or share. In either case, reads,
// writes and destruction must agree on the lifetime of the returned values.
template<class Transform>
void ownership(Transform transform, Shape result_index) {
    Tensor result = [&] {
        Tensor source = sample();
        Tensor changed = transform(source);
        source.at({1,2}) = 8;
        const float observed = changed.at(result_index);
        const bool shared = observed == 8;
        check::near(observed, shared ? 8 : 6, "after source write");
        changed.at(result_index) = -9;
        check::near(source.at({1,2}), shared ? -9 : 8, "after result write");
        return changed;
    }();
    check::near(result.at(result_index), -9, "after source destruction");
    result.at(result_index) = 17;
    check::near(result.at(result_index), 17, "write after source destruction");
}
} // namespace

TEST("transform.reshape", 3, "Reshape preserves logical sequence", "(2,3) with 1..6 to (3,2)") {
    const Tensor a = sample();
    check::matrix(a.reshape({3,2}), {{1,2},{3,4},{5,6}});
    check::equal(a.shape(), Shape{2,3}, "source shape");
}

TEST("transform.transpose", 3, "Transpose exchanges axes and is reversible", "(2,3) with 1..6") {
    const Tensor a = sample();
    const Tensor t = a.transpose();
    check::matrix(t, {{1,4},{2,5},{3,6}});
    check::matrix(t.transpose(), {{1,2,3},{4,5,6}});
}

TEST("transform.flatten", 3, "Flatten follows the current logical order", "(2,3) with 1..6, before and after transpose") {
    const Tensor a = sample();
    check::vector_values(a.flatten(), {1,2,3,4,5,6});
    check::vector_values(a.transpose().flatten(), {1,4,2,5,3,6});
}

TEST("transform.invalid_reshape", 3, "Reject different element counts and invalid target shapes", "(2,3) to (2,4), (), (0,6)") {
    const Tensor a = sample();
    REJECTS(std::invalid_argument, a.reshape({2,4}));
    REJECTS(std::invalid_argument, a.reshape({}));
    REJECTS(std::invalid_argument, a.reshape({0,6}));
}

TEST("transform.invalid_transpose", 3, "Transpose requires exactly two axes", "shapes (2) and (1,2,1)") {
    REJECTS(std::invalid_argument, Tensor({2}, {1,2}).transpose());
    REJECTS(std::invalid_argument, Tensor({1,2,1}, {1,2}).transpose());
}

TEST("transform.reshape_lifetime", 3, "The reshape result survives its source", "1..6, write 8 then -9 at corresponding final coordinates") {
    ownership([](const Tensor& a) { return a.reshape({3,2}); }, {2,1});
}

TEST("transform.transpose_lifetime", 3, "The transpose result survives its source", "1..6, write 8 then -9 at corresponding final coordinates") {
    ownership([](const Tensor& a) { return a.transpose(); }, {2,1});
}

TEST("transform.flatten_lifetime", 3, "The flatten result survives its source", "1..6, write 8 then -9 at corresponding final coordinates") {
    ownership([](const Tensor& a) { return a.flatten(); }, {5});
}
