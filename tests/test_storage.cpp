#include "test_core.hpp"
#include <limits>

using namespace mininumpy;

TEST("storage.access", 1, "Six elements retain a write through checked access", "size 6, [2] = 42") {
    Storage a(6);
    check::equal(a.size(), std::size_t{6}, "size");
    a.at(2) = 42;
    check::near(std::as_const(a).at(2), 42, "index 2");
}

TEST("storage.copy", 1, "Copy construction creates an independent owner", "size 1, value -3 then 8") {
    Storage a(1);
    a.at(0) = -3;
    Storage b(a);
    a.at(0) = 8;
    check::near(b.at(0), -3, "copy at 0");
}

TEST("storage.copy_assign", 1, "Assignment replaces a live owner and tolerates self-copy", "assign {7,9} into size 4") {
    Storage a(2), b(4);
    a.at(0) = 7;
    a.at(1) = 9;
    b = a;
    a.at(0) = 1;
    const Storage& alias = b;
    b = alias;
    check::equal(b.size(), std::size_t{2}, "assigned size");
    check::near(b.at(0), 7, "independent value");
    check::near(b.at(1), 9, "self-copy value");
}

TEST("storage.move", 1, "A moved owner survives destruction of its source", "move size 2 containing 1,42") {
    Storage b = [] {
        Storage a(2);
        a.at(0) = 1;
        a.at(1) = 42;
        return Storage(std::move(a));
    }();
    check::equal(b.size(), std::size_t{2}, "moved size");
    check::near(b.at(0), 1, "moved first value");
    check::near(b.at(1), 42, "moved last value");
}

TEST("storage.move_assign", 1, "Repeated move assignment safely replaces live owners", "32 sources of size 3, last value -7") {
    Storage b(5);
    for (int i = 0; i < 32; ++i) {
        Storage a(3);
        a.at(2) = -7;
        b = std::move(a);
    }
    check::equal(b.size(), std::size_t{3}, "destination size");
    check::near(b.at(2), -7, "value after final source destruction");
}

TEST("storage.bounds", 1, "Both overloads reject the first invalid index", "size 2, index 2") {
    Storage a(2);
    REJECTS(std::out_of_range, a.at(2));
    REJECTS(std::out_of_range, std::as_const(a).at(2));
}

TEST("storage.zero", 1, "Reject an empty allocation", "size 0") {
    REJECTS(std::invalid_argument, Storage(0));
}

TEST("storage.overflow", 1, "Reject an unrepresentable FP32 allocation", "count SIZE_MAX") {
    REJECTS(std::overflow_error, Storage(std::numeric_limits<std::size_t>::max()));
}
