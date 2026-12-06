#include "test_framework.hpp"
#include <limits>

using namespace mininumpy;

TEST("tensor.matrix", 2, "Read the shape, rank, size and last value of a matrix", "(2,3) with 1 through 6") {
    const Tensor a({2,3}, {1,2,3,4,5,6});
    check::equal(a.shape(), Shape{2,3}, "shape");
    check::equal(a.rank(), std::size_t{2}, "rank");
    check::equal(a.size(), std::size_t{6}, "size");
    check::near(a.at({1,2}), 6, "index (1,2)");
}

TEST("tensor.vector", 2, "Mutable writes are visible through const rank-one access", "(2), writes 0 and -0.5") {
    Tensor a({2});
    a.at({0}) = 0;
    a.at({1}) = -0.5f;
    check::vector_values(a, {0,-0.5f});
}

TEST("tensor.indexing_3d", 2, "Rank-three coordinates distinguish all three axes", "(2,3,4) initialized to 0 through 23") {
    Tensor a({2,3,4}, {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23});
    check::equal(a.rank(), std::size_t{3}, "rank");
    check::equal(a.size(), std::size_t{24}, "size");
    check::near(a.at({0,1,2}), 6, "index (0,1,2)");
    check::near(a.at({1,0,3}), 15, "index (1,0,3)");
    a.at({1,2,0}) = -8;
    check::near(std::as_const(a).at({1,2,0}), -8, "written coordinate");
    check::near(a.at({1,2,1}), 21, "neighbor");
}

TEST("tensor.high_rank", 2, "Singleton axes work above rank three", "(1,2,1,1,1) with 3 and 9") {
    const Tensor a({1,2,1,1,1}, {3,9});
    check::equal(a.rank(), std::size_t{5}, "rank");
    check::near(a.at({0,1,0,0,0}), 9, "second value");
}

TEST("tensor.ownership", 2, "Copies outlive their owners and moves preserve contents", "(2) with 5,6 copied and moved") {
    Tensor dest({1}, {0});
    {
        Tensor src({2}, {5,6});
        Tensor copy(src);
        dest = copy;
        copy.at({0}) = 0;
        src.at({1}) = 7;
        check::near(copy.at({1}), 6, "copy after source write");
    }
    Tensor moved(std::move(dest));
    Tensor final({1}, {8});
    final = std::move(moved);
    check::vector_values(final, {5,6});
}

TEST("tensor.index_errors", 2, "Reject wrong index ranks and invalid coordinates", "shape (2,3), indices (1), (0,1,2), (2,0), (0,3)") {
    Tensor a({2,3});
    REJECTS(std::invalid_argument, a.at({1}));
    REJECTS(std::invalid_argument, std::as_const(a).at({0,1,2}));
    REJECTS(std::out_of_range, a.at({2,0}));
    REJECTS(std::out_of_range, std::as_const(a).at({0,3}));
}

TEST("tensor.invalid_shapes", 2, "Reject invalid shapes and initializer lengths", "(), (2,0), or (2) with one value") {
    REJECTS(std::invalid_argument, Tensor(Shape{}));
    REJECTS(std::invalid_argument, Tensor({2,0}));
    REJECTS(std::invalid_argument, Tensor({2}, {5}));
}

TEST("tensor.overflow", 2, "Reject unrepresentable element and byte counts", "(SIZE_MAX/2+1,2) and (SIZE_MAX)") {
    const auto limit = std::numeric_limits<std::size_t>::max();
    REJECTS(std::overflow_error, Tensor({limit / 2 + 1,2}));
    REJECTS(std::overflow_error, Tensor({limit}));
}
