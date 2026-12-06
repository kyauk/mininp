#include "test_framework.hpp"
#include "linalg.hpp"
#include <random>

using namespace mininumpy;

TEST("linalg.matmul_product", 5, "matmul gives the required product", "A=[[1,2,3],[4,5,6]], B=[[7,8],[9,10],[11,12]]") {
    const Tensor a({2,3}, {1,2,3,4,5,6}), b({3,2}, {7,8,9,10,11,12});
    check::matrix(matmul(a,b), {{58,64},{139,154}});
}

TEST("linalg.matmul_identity", 5, "matmul respects a square identity on both sides", "A=[[0,-3],[1.5,2]], I=2D identity of size 2") {
    const Tensor a({2,2}, {0,-3,1.5f,2}), identity({2,2}, {1,0,0,1});
    check::matrix(matmul(a,identity), {{0,-3},{1.5f,2}});
    check::matrix(matmul(identity,a), {{0,-3},{1.5f,2}});
}

TEST("linalg.matmul_narrow", 5, "matmul accepts single rows and columns", "row=[2,-1,3], column=[4,1,-2] and first two entries of column") {
    const Tensor row({1,3}, {2,-1,3}), col({3,1}, {4,1,-2}), short_col({2,1}, {4,1});
    check::matrix(matmul(row,col), {{1}});
    check::matrix(matmul(short_col,row), {{8,-4,12},{2,-1,3}});
}

TEST("linalg.matmul_invalid", 5, "matmul rejects wrong ranks and unequal inner dimensions", "two (2,3) matrices, a rank-one vector and a (1,2,1) tensor") {
    const Tensor a({2,3}, {1,2,3,4,5,6}), v({2}, {1,2}), b({1,2,1}, {1,2});
    REJECTS(std::invalid_argument, matmul(a,a));
    REJECTS(std::invalid_argument, matmul(v,a));
    REJECTS(std::invalid_argument, matmul(a,b));
}

TEST("linalg.matmul_optimized_product", 5, "matmul_optimized gives the required product", "A=[[1,2,3],[4,5,6]], B=[[7,8],[9,10],[11,12]]") {
    const Tensor a({2,3}, {1,2,3,4,5,6}), b({3,2}, {7,8,9,10,11,12});
    check::matrix(matmul_optimized(a,b), {{58,64},{139,154}});
}

TEST("linalg.matmul_optimized_identity", 5, "matmul_optimized respects a square identity on both sides", "A=[[0,-3],[1.5,2]], I=2D identity of size 2") {
    const Tensor a({2,2}, {0,-3,1.5f,2}), identity({2,2}, {1,0,0,1});
    check::matrix(matmul_optimized(a,identity), {{0,-3},{1.5f,2}});
    check::matrix(matmul_optimized(identity,a), {{0,-3},{1.5f,2}});
}

TEST("linalg.matmul_optimized_narrow", 5, "matmul_optimized accepts single rows and columns", "row=[2,-1,3], column=[4,1,-2] and first two entries of column") {
    const Tensor row({1,3}, {2,-1,3}), col({3,1}, {4,1,-2}), short_col({2,1}, {4,1});
    check::matrix(matmul_optimized(row,col), {{1}});
    check::matrix(matmul_optimized(short_col,row), {{8,-4,12},{2,-1,3}});
}

TEST("linalg.matmul_optimized_invalid", 5, "matmul_optimized rejects wrong ranks and unequal inner dimensions", "two (2,3) matrices, a rank-one vector and a (1,2,1) tensor") {
    const Tensor a({2,3}, {1,2,3,4,5,6}), v({2}, {1,2}), b({1,2,1}, {1,2});
    REJECTS(std::invalid_argument, matmul_optimized(a,a));
    REJECTS(std::invalid_argument, matmul_optimized(v,a));
    REJECTS(std::invalid_argument, matmul_optimized(a,b));
}

TEST("linalg.equivalence", 5, "Both products agree at every output coordinate", "(5,7) by (7,4), mt19937 seed 107, signed quarter-integers") {
    std::mt19937 rng(107);
    auto draw = [&] { return (static_cast<int>(rng() % 17) - 8) * 0.25f; };
    std::vector<float> left(35), right(28);
    std::generate(left.begin(), left.end(), draw);
    std::generate(right.begin(), right.end(), draw);
    const Tensor a({5,7}, left), b({7,4}, right);
    const Tensor baseline = matmul(a,b), optimized = matmul_optimized(a,b);
    check::equal(baseline.shape(), Shape{5,4}, "baseline shape");
    check::equal(optimized.shape(), Shape{5,4}, "optimized shape");
    for (std::size_t r = 0; r < 5; ++r)
        for (std::size_t c = 0; c < 4; ++c)
            check::near(optimized.at({r,c}), baseline.at({r,c}), "coordinate " + check::show(Shape{r,c}));
}
