#include "test_framework.hpp"
#include "operations.hpp"
#include "linalg.hpp"

using namespace mininumpy;

TEST("integration.pipeline", 6, "Broadcast, transpose, matrix product and reduction compose", "A=[[1,2,3],[4,5,6]], bias=[10,20,30], column=[[1],[1]]") {
    const Tensor a({2,3}, {1,2,3,4,5,6}), bias({3}, {10,20,30}), ones({2,1}, {1,1});
    auto run = [&](const Tensor& input) {
        const Tensor scores = add(input,bias).transpose();
        const Tensor product = matmul(scores,ones);
        check::matrix(product, {{25},{47},{69}});
        check::near(sum(product), 141, "pipeline sum");
    };
    run(a);
    Tensor copy(a);
    run(copy);
    copy.at({0,1}) = -5;
    check::matrix(a, {{1,2,3},{4,5,6}});
}

TEST("integration.reshape_product", 6, "Reshaped data feeds an optimized product and reduction", "v=[1,-2,3,0], column=[[2],[1]], scale=0.5") {
    const Tensor v({4}, {1,-2,3,0}), column({2,1}, {2,1});
    const Tensor result = multiply(matmul_optimized(v.reshape({2,2}), column), 0.5f);
    check::matrix(result, {{0},{3}});
    check::near(mean(result), 1.5f, "mean of scaled product");
}
