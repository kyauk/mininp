#include "test_core.hpp"
#include <set>

// A weak reference lets the sanitized executable report the actual runtime
// capability, even on systems where ASan ships without LeakSanitizer.
#if defined(MINI_SANITIZED) && defined(__APPLE__)
extern "C" int __lsan_do_recoverable_leak_check() __attribute__((weak_import));
#elif defined(MINI_SANITIZED) && defined(__linux__)
extern "C" int __lsan_do_recoverable_leak_check() __attribute__((weak));
#endif

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const std::string arg = argv[1];
    if (arg == "--probe-leaks") {
#if defined(MINI_SANITIZED) && (defined(__APPLE__) || defined(__linux__))
        if (__lsan_do_recoverable_leak_check) return __lsan_do_recoverable_leak_check();
#endif
        return 77;
    }
    std::set<std::string> ids;
    for (const auto& test : check::registry()) {
        if (!ids.insert(test.id).second) {
            std::cerr << "Duplicate test ID " << test.id << '\n';
            return 2;
        }
    }
    for (const auto& test : check::registry()) {
        if (arg == "--list") {
            std::cout << test.id << '\t' << test.part << '\t' << test.name << '\n';
        } else if (test.id == arg) {
            std::cout << "Input: " << test.input << std::endl;
            try {
                test.run();
                if (!check::assertions) throw std::runtime_error("expected at least one assertion, actual 0");
                std::cout << "PASS " << test.id << std::endl;
                return 0;
            } catch (const mininumpy::NotImplemented& ex) {
                bool prerequisite = ex.part != test.part;
                std::cout << (prerequisite ? "BLOCKED" : "NOT IMPLEMENTED")
                          << " by Part " << ex.part << " (" << ex.what() << ")\n";
                return prerequisite ? 12 : 11;
            } catch (const std::exception& ex) {
                std::cerr << "Expected: " << test.name << " | actual: " << ex.what() << '\n';
            } catch (...) {
                std::cerr << "Expected: " << test.name << " | actual: non-standard exception\n";
            }
            return 10;
        }
    }
    if (arg == "--list") return 0;
    std::cerr << "Unknown test " << arg << '\n';
    return 2;
}
