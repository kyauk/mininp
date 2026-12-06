#include "test_framework.hpp"
#include "operations.hpp"
#include <array>

using namespace mininumpy;

namespace {
const Shape cube_shape{2,2,2};
const std::vector<float> left_values{-4,0,1.5f,8,6,-3,2,0.5f};
const std::vector<float> right_values{2,-1,0.5f,4,-2,3,-4,0.25f};
constexpr auto cube_inputs = "shape (2,2,2), left=[-4,0,1.5,8,6,-3,2,0.5], "
                             "right=[2,-1,0.5,4,-2,3,-4,0.25] or scalar 2";

void check_cube(const Tensor& actual, const std::array<float,8>& expected,
                const std::string& operation) {
    check::equal(actual.shape(), cube_shape, operation + " shape");
    const std::array<Shape,8> coordinates{{
        {0,0,0}, {0,0,1}, {0,1,0}, {0,1,1},
        {1,0,0}, {1,0,1}, {1,1,0}, {1,1,1}
    }};
    for (std::size_t i = 0; i < coordinates.size(); ++i) {
        check::near(actual.at(coordinates[i]), expected[i],
                    operation + " at " + check::show(coordinates[i]));
    }
}
} // namespace

TEST("operations.add_3d", 4, "Rank-three addition preserves each coordinate", cube_inputs) {
    const Tensor a(cube_shape, left_values), b(cube_shape, right_values);
    check_cube(add(a,b), {-2,-1,2,12,4,0,-2,0.75f}, "a+b");
    check_cube(add(a,2), {-2,2,3.5f,10,8,-1,4,2.5f}, "a+2");
}

TEST("operations.subtract_3d", 4, "Rank-three subtraction preserves operand order", cube_inputs) {
    const Tensor a(cube_shape, left_values), b(cube_shape, right_values);
    check_cube(subtract(a,b), {-6,1,1,4,8,-6,6,0.25f}, "a-b");
    check_cube(subtract(a,2), {-6,-2,-0.5f,6,4,-5,0,-1.5f}, "a-2");
}

TEST("operations.multiply_3d", 4, "Rank-three multiplication preserves each coordinate", cube_inputs) {
    const Tensor a(cube_shape, left_values), b(cube_shape, right_values);
    check_cube(multiply(a,b), {-8,0,0.75f,32,-12,-9,-8,0.125f}, "a*b");
    check_cube(multiply(a,2), {-8,0,3,16,12,-6,4,1}, "a*2");
}

TEST("operations.divide_3d", 4, "Rank-three division preserves operand order", cube_inputs) {
    const Tensor a(cube_shape, left_values), b(cube_shape, right_values);
    check_cube(divide(a,b), {-2,0,3,2,-3,-1,-0.5f,2}, "a/b");
    check_cube(divide(a,2), {-2,0,0.75f,4,3,-1.5f,1,0.25f}, "a/2");
}

TEST("operations.reductions_3d", 4, "Reductions include both planes of a rank-three tensor",
     "shape (2,2,2), values=[-4,0,1.5,8,6,-3,2,0.5]") {
    const Tensor a(cube_shape, left_values);
    check::near(sum(a), 11, "sum");
    check::near(mean(a), 1.375f, "mean");
    check::near(maximum(a), 8, "maximum");
}

TEST("operations.add", 4, "Apply add to equal shapes and a scalar", "left=[[-2,0,4],[3,-2,0.5]], right=[[1,2,2],[-1,-1,2.5]] or 2") {
    const Tensor a({2,3}, {-2,0,4,3,-2,0.5f}), b({2,3}, {1,2,2,-1,-1,2.5f});
    check::matrix(add(a,b), {{-1,2,6},{2,-3,3}});
    check::matrix(add(a,2), {{0,2,6},{5,0,2.5f}});
    check::matrix(a, {{-2,0,4},{3,-2,0.5f}});
}

TEST("operations.subtract", 4, "Apply subtract to equal shapes and a scalar", "left=[[-2,0,4],[3,-2,0.5]], right=[[1,2,2],[-1,-1,2.5]] or 2") {
    const Tensor a({2,3}, {-2,0,4,3,-2,0.5f}), b({2,3}, {1,2,2,-1,-1,2.5f});
    check::matrix(subtract(a,b), {{-3,-2,2},{4,-1,-2}});
    check::matrix(subtract(a,2), {{-4,-2,2},{1,-4,-1.5f}});
    check::matrix(a, {{-2,0,4},{3,-2,0.5f}});
}

TEST("operations.multiply", 4, "Apply multiply to equal shapes and a scalar", "left=[[-2,0,4],[3,-2,0.5]], right=[[1,2,2],[-1,-1,2.5]] or 2") {
    const Tensor a({2,3}, {-2,0,4,3,-2,0.5f}), b({2,3}, {1,2,2,-1,-1,2.5f});
    check::matrix(multiply(a,b), {{-2,0,8},{-3,2,1.25f}});
    check::matrix(multiply(a,2), {{-4,0,8},{6,-4,1}});
    check::matrix(a, {{-2,0,4},{3,-2,0.5f}});
}

TEST("operations.divide", 4, "Apply divide to equal shapes and a scalar", "left=[[-2,0,4],[3,-2,0.5]], right=[[1,2,2],[-1,-1,2.5]] or 2") {
    const Tensor a({2,3}, {-2,0,4,3,-2,0.5f}), b({2,3}, {1,2,2,-1,-1,2.5f});
    check::matrix(divide(a,b), {{-2,0,2},{-3,2,0.2f}});
    check::matrix(divide(a,2), {{-1,0,2},{1.5f,-1,0.25f}});
    check::matrix(a, {{-2,0,4},{3,-2,0.5f}});
}

TEST("operations.add_examples", 4, "Add the acceptance matrix to itself and to 2", "A=[[1,2,3],[4,5,6]]") {
    const Tensor a({2,3}, {1,2,3,4,5,6});
    check::matrix(add(a,a), {{2,4,6},{8,10,12}});
    check::matrix(add(a,2), {{3,4,5},{6,7,8}});
}

TEST("operations.reductions", 4, "Reduce the full logical array to a scalar", "A=[[1,2,3],[4,5,6]], v=[-2.5,-1,-4]") {
    const Tensor a({2,3}, {1,2,3,4,5,6}), v({3}, {-2.5f,-1,-4});
    check::near(sum(a), 21, "sum(A)");
    check::near(mean(a), 3.5f, "mean(A)");
    check::near(maximum(a), 6, "maximum(A)");
    check::near(maximum(v), -1, "maximum(v)");
    check::near(mean(v), -2.5f, "mean(v)");
}

TEST("operations.broadcast", 4, "Add a vector across a rectangular matrix", "A=[[1,2,3],[4,5,6]], v=[10,20,30]") {
    const Tensor a({2,3}, {1,2,3,4,5,6}), v({3}, {10,20,30});
    check::matrix(add(a,v), {{11,22,33},{14,25,36}});
}

TEST("operations.incompatible", 4, "Reject incompatible logical dimensions", "left (2,3), right (3,2) or vector (2)") {
    const Tensor a({2,3}, {1,2,3,4,5,6}), b({3,2}, {1,2,3,4,5,6});
    REJECTS(std::invalid_argument, add(a, Tensor({2}, {1,2})));
    REJECTS(std::invalid_argument, add(a,b));
    REJECTS(std::invalid_argument, subtract(a,b));
    REJECTS(std::invalid_argument, multiply(a,b));
    REJECTS(std::invalid_argument, divide(a,b));
}
