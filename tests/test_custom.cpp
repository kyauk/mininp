#include "test_framework.hpp"

// Use a new custom.* ID, the milestone number, and a concrete input description.
// List the same ID in custom_tests. This demonstration earns no assignment credit.
TEST("custom.example", 0, "A label contains five characters", "label = hello") {
    check::equal(std::string("hello").size(), std::size_t{5}, "label length");
}
