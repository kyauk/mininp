#pragma once

#include "storage.hpp"
#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace check {

struct Case {
    std::string id;
    int part;
    std::string name;
    std::string input;
    void (*run)();
};
inline std::vector<Case>& registry() {
    static std::vector<Case> cases;
    return cases;
}
struct Register {
    explicit Register(Case test) { registry().push_back(std::move(test)); }
};
inline unsigned assertions = 0;

template<class T>
std::string show(const T& value) {
    std::ostringstream out;
    out.precision(9);
    out << value;
    return out.str();
}
inline std::string show(const std::vector<std::size_t>& shape) {
    std::string text = "(";
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (i) text += ",";
        text += std::to_string(shape[i]);
    }
    return text + ")";
}
[[noreturn]] inline void mismatch(const std::string& label, const std::string& expected,
                                   const std::string& actual) {
    throw std::runtime_error(label + " | expected " + expected + " | actual " + actual);
}
template<class T, class U>
void equal(const T& actual, const U& expected, const std::string& label) {
    ++assertions;
    if (!(actual == expected)) check::mismatch(label, show(expected), show(actual));
}
inline void near(float actual, float expected, const std::string& label) {
    ++assertions;
    if (actual == expected) return;
    const double a = actual, b = expected;
    const double tolerance = 1e-5 + 1e-5 * std::max(std::abs(a), std::abs(b));
    if (!std::isfinite(a) || !std::isfinite(b) || std::abs(a - b) > tolerance)
        check::mismatch(label, show(expected), show(actual));
}
template<class E, class F>
void rejects(F action, const char* expected, const char* label) {
    ++assertions;
    try {
        action();
    } catch (const mininumpy::NotImplemented&) {
        throw;
    } catch (const E&) {
        return;
    } catch (const std::exception& ex) {
        check::mismatch(label, expected, std::string("exception: ") + ex.what());
    }
    check::mismatch(label, expected, "normal return");
}
} // namespace check

#define MINI_JOIN_IMPL(a, b) a##b
#define MINI_JOIN(a, b) MINI_JOIN_IMPL(a, b)
// A scoped custom suite lists every registration for manifest validation.
// Instantiate only bodies from this milestone so later cases need no linker symbols.
#ifndef MINI_TEST_PART
#define MINI_TEST_PART -1
#endif
#define TEST(id, part, title, input) \
    template<int> static void MINI_JOIN(body_, __LINE__)(); \
    static const check::Register MINI_JOIN(reg_, __LINE__)( \
        {id, part, title, input, [] { \
            if constexpr (MINI_TEST_PART == -1 || MINI_TEST_PART == part) \
                MINI_JOIN(body_, __LINE__)<part>(); \
            else \
                throw std::logic_error("case belongs to another milestone build"); \
        }}); \
    template<int> static void MINI_JOIN(body_, __LINE__)()

#define REJECTS(exception, expression) \
    check::rejects<exception>([&] { (void)(expression); }, #exception, #expression)
