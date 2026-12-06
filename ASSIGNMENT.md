# MiniNumPy · CPU numerical computing library

Build the FP32 array library that a later machine learning runtime could use. A client must be able to construct a rectangular matrix, transform it, combine it with another array, and trust the result after the original objects have gone out of scope. Your submission includes the C++ library, your tests, measurements, and an engineering account of the choices you made.

Budget **12 hours**, two hours per part. If time expires, submit the working features and identify unfinished requirements in your README. Automatic differentiation and later runtime components belong to future assignments.

## Before you begin

Use C++17 or newer on the CPU. The standard library is available. Manage the numerical buffer with explicit ownership and RAII. Use external numerical software such as NumPy only as an offline correctness oracle. Keep BLAS, Eigen, LibTorch and other numerical dependencies out of the implementation. Limit the core to FP32, positive extents and rank one or higher.

The five implementation files are in `src/`. Run the assignment commands from the repository root. Use CMake 3.20+, Python 3.8+, and a C++ compiler. A working GCC or Clang sanitizer runtime is needed for memory checks. Ordinary builds and tests run offline.

Start with the storage milestone. This command configures and builds its test executable automatically.

```sh
tools/sanitycheck --part 1
```

On a fresh starter, expect eight `NOT IMPLEMENTED` results and exit code 1. A compiler or runner problem appears as `ERROR`. Read the relevant public header, test inputs and expected observations. Design and implement the milestone independently, write your custom cases, and rerun the earlier parts. Record your answers in `README.md`. The files in `samples/` are human-readable input/output examples. Tests contain their own explicit fixtures.

## Public contract and test reports

The namespace is `mininumpy`. Public headers give the signatures and exception contracts. Preserve them as you add your private members and helpers. Use logical row-major order when taking a sequence of values, flattening or reshaping. A tensor constructed from initial values owns its data. Each transformation can independently produce a copy or a view. Its result must remain usable after the source is destroyed. Describe the choice for each operation.

Invalid ranks, extents, initializer lengths and incompatible shapes raise `std::invalid_argument`. An element coordinate outside a valid dimension raises `std::out_of_range`. Unrepresentable element or byte counts raise `std::overflow_error` before allocation. A representable request can still fail with `std::bad_alloc`. Constructors without initial values require a write before reading that element. Moves must preserve the destination data and allow safe destruction of the source. The starter permits throwing move operations and provides nonthrowing destructors.

The runner executes each selected test in a fresh process with a 30-second limit. Shapes, sizes and exception categories are exact. For finite values the absolute error allowance is `1e-5 + 1e-5 × max(|actual|, |expected|)`. An unexpected NaN fails. The public floating-point cases use finite expected values. Generated inputs use fixed seeds.

| Result | Interpretation |
| --- | --- |
| PASS | The test returned after checking at least one assertion. |
| FAIL | An assertion differed or the test raised an unexpected exception. |
| NOT IMPLEMENTED | The selected milestone reached one of its own unfinished functions. |
| BLOCKED | An unfinished function in another milestone prevented the observation. |
| ERROR | A build, discovery, process or timeout error prevented a reliable test result. |

Use `--part N` to build that milestone’s public tests and the implementation files through that part. A named public check such as `tools/sanitycheck --test tensor.indexing_3d` builds just its public suite. Both selectors work with `tools/memcheck` as well.

A part run reports the public results first, then runs the manifest-selected custom cases for that part. The custom cases share one C++ source file, so a syntax error there affects custom checks. You can still run any public test by ID. The default sanity run includes every public test and the custom cases listed in the manifest. Use `tools/sanitycheck --list` to list all registered IDs. Exit 0 means every selected check passed, exit 1 indicates failed or unfinished work, and exit 2 indicates an infrastructure error. Set `NO_COLOR` to disable terminal colors.

## Part 1 · Storage and ownership · 2 hours

**Objective.** Establish what a resource-owning object promises its caller. Reason about stack and heap lifetimes, pointers, allocation sizes and RAII.

**Files and interface.** Work in `src/storage.cpp` and the private portion of `include/storage.hpp`. Implement `Storage` construction, destruction, copy and move construction and assignment, `size()`, and both checked `at(index)` overloads. Read `tests/test_storage.cpp`.

**Acceptance.** Allocate six elements, write 42 at index 2, and read it through a const reference. Copy a populated owner and change the original. The copy retains its values. Exercise assignment into an existing owner and self-copy. A move destination retains its values after the source leaves scope. Zero length, the first index past the end, and an overflowing byte count have distinct documented outcomes.

**Review questions.** What does a storage object own, and where do its values reside? Which invariants hold after a move? How does the caller distinguish an invalid size from allocation failure? When can a reference to an element outlive the object that made it valid?

**Completion.** Run the following checks, add three original Part 1 cases, and record the memory-tool results, including leak-check availability.

```sh
tools/sanitycheck --part 1
tools/memcheck --part 1
```

## Part 2 · Multidimensional arrays · 2 hours

**Objective.** Give clients a multidimensional abstraction with checked reads and writes. Reason about pointer arithmetic, object boundaries, and computational cost.

**Files and interface.** Work in `src/tensor.cpp` and the private portion of `include/tensor.hpp`. Implement the `Tensor` constructors and lifetime operations, `shape()`, `rank()`, `size()`, and both `at(index)` overloads. Read `tests/test_tensor.cpp`.

**Acceptance.** For `A = [[1,2,3],[4,5,6]]`, shape is (2,3), rank is 2, count is 6, and element (1,2) is 6. A (2,3,4) tensor contains 24 elements. Writes are observable at the supplied coordinate. Support rank one and arbitrary higher ranks, including singleton axes. Reject an empty shape, (2,0), incorrect initializer length, incorrect index rank, (2,0) as an index into A, and unrepresentable products. Copies of owning tensors are independent.

**Review questions.** How does your implementation connect a logical coordinate to memory? What does an access cost as rank changes? How do you recognize an unrepresentable element count?

**Completion.** Pass Parts 1 and 2, exercise rank-three indexing independently, add three original Part 2 cases, and run the memory checks.

```sh
tools/sanitycheck --part 2
tools/sanitycheck --test tensor.indexing_3d
tools/memcheck --part 2
```

## Part 3 · Array transformations · 2 hours

**Objective.** Change how clients observe an array while preserving its values and the required logical order.

**Files and interface.** Implement `Tensor::reshape(new_shape)`, `transpose()`, and `flatten()` in `src/transform.cpp`. Consult `include/tensor.hpp` and `tests/test_transform.cpp`.

**Acceptance.** Reshaping A to (3,2) yields `[[1,2],[3,4],[5,6]]`. Transposing it yields `[[1,4],[2,5],[3,6]]`. Flattening A yields `[1,2,3,4,5,6]`. Transposing twice recovers A. Reject reshape to (2,4) and transpose of a rank-one or rank-three input. Keep the source shape intact. For each operation, test the result after source destruction. If values are shared, writes through either object must be visible through the other. The public lifetime tests exercise both permitted choices. Add a custom test for the particular behavior you document.

**Review questions.** How do reshape and transpose differ? What time and memory costs does each transformation have in your design? What happens when a returned array outlives its source?

**Completion.** Pass Part 3 and earlier parts, add three original Part 3 cases, and document the ownership and lifetime of each result.

```sh
tools/sanitycheck --part 3
```

## Part 4 · Numerical operations · 2 hours

**Objective.** Define arithmetic that a client can compose across conforming arrays.

**Files and interface.** Implement the tensor and right-hand scalar overloads of `add`, `subtract`, `multiply`, and `divide`, plus `sum`, `mean`, and `maximum` in `src/operations.cpp`. Read `include/operations.hpp` and `tests/test_operations.cpp`.

**Acceptance.** For A, sum is 21, mean is 3.5, and maximum is 6. Adding 2 yields `[[3,4,5],[6,7,8]]`. Adding A to itself yields `[[2,4,6],[8,10,12]]`. Adding `[10,20,30]` yields `[[11,22,33],[14,25,36]]`. Reject addition of `[1,2]` to A. Equal-shape arithmetic, right-hand scalar arithmetic and reductions also apply to rank-three tensors. Test negative-only maxima, zeros, fractions, and rectangular inputs. State the scalar and element-wise division-by-zero behavior in your README and exercise your chosen policy. General N-dimensional broadcasting is optional.

**Review questions.** What information must agree for an element-wise operation? Does broadcasting duplicate storage in your design? Why do floating-point tests need tolerances?

**Completion.** Pass the arithmetic and earlier checks, add three original Part 4 cases, and document numerical behavior.

```sh
tools/sanitycheck --part 4
```

## Part 5 · Matrix multiplication · 2 hours

**Objective.** Establish a correct matrix product and measure one optimization. Evaluate computational complexity and the influence of cache locality on your measurements.

**Files and interface.** Implement `matmul(left,right)` and `matmul_optimized(left,right)` in `src/linalg.cpp`. Read `include/linalg.hpp`, `tests/test_linalg.cpp`, and `benchmarks/bench_matmul.cpp`.

**Acceptance.** Multiplying A by `[[7,8],[9,10],[11,12]]` yields `[[58,64],[139,154]]` in both implementations. Include square, rectangular, identity, single-row and single-column operands. Reject invalid inner dimensions and ranks. Compare the two products on deterministic generated input.

**Measurement.** The Release harness runs identical input pairs of size 32, 64, 128, 256 and 512 on each side. It warms up each function, alternates their order, takes five measurements per function, and checks every output coordinate outside the timed interval. Report the compiler, build configuration, hardware, medians in milliseconds, and baseline/optimized time ratio. Record any slowdown and explain your observed bottleneck and tradeoff. The comparison tests agreement. The fixed public examples establish independent expected products.

**Review questions.** What is the complexity in terms of the three matrix dimensions? What bottleneck did you observe and what evidence supports it? Why might your optimized function lose on some sizes?

**Completion.** Both functions pass all product cases and prior checks. Add three original Part 5 cases. Include measured results for every size and an interpretation in your README.

```sh
tools/sanitycheck --part 5
tools/benchmark
```

## Part 6 · Integration and verification · 2 hours

**Objective.** Demonstrate that ownership, transformation, arithmetic and linear algebra contracts still hold when one operation consumes another's result.

**Files and interface.** Review all five implementation files. Use the existing public functions together. Integration cases are in `tests/test_integration.cpp`. Finish `tests/test_custom.cpp`, `custom_tests` and `README.md`.

**Acceptance.** Start with A, add `[10,20,30]`, transpose the result, and multiply by `[[1],[1]]`. The product is `[[25],[47],[69]]` and the sum is 141. Repeat with an independent copy and verify that the original keeps its values. Exercise a workload that changes shape between operations and verify an intermediate result as well as the final scalar.

**Review questions.** Which invariants span multiple components? Which failures did your own tests uncover? What would you change before building automatic differentiation on this library?

**Completion.** Submit the buildable library, passing public and integration tests, 15 original tests, sanitizer evidence, benchmark and completed README. State known limitations and unfinished requirements.

```sh
tools/sanitycheck --part 6
tools/sanitycheck
tools/sanitycheck custom_tests
tools/memcheck
tools/benchmark
tools/submitcheck
```

## Writing and running custom tests

In `tests/test_custom.cpp`, use `TEST("custom.your_id", part, "expected behavior", "concrete input")` with a descriptive, unique ID and a milestone number from 1 to 5. Supply an independent body that exercises the published API and checks an observable result. The file contains one non-numerical demonstration. The demonstration receives no assignment credit.

Use `check::equal(actual, expected, label)` for exact values, `check::near(actual, expected, label)` for FP32 comparisons, or `REJECTS(exception_type, expression)` for invalid input. Specify the input and expected result independently of the implementation under test. Include the ID on its own line in the root `custom_tests` manifest. Run `tools/sanitycheck custom_tests` to build and execute your selection. Keep at least three original registered cases per implementation part. Registration counts are checked automatically. A reviewer evaluates whether each case verifies a genuinely new input or behavior.

## Debugging, submission and evaluation

Use a failing test's ID and concrete input to reproduce the observation. For a Debug build, the test executable accepts the same single ID, for example `build/bin/Debug/tensor_tests tensor.indexing_3d`. Build it first with `tools/sanitycheck --test tensor.indexing_3d`, then run that invocation under your debugger.

To build the whole project and run the unit, integration, and custom suites through CTest, use the following commands. The full build checks all implementation files together.

```sh
cmake -S . -B build
cmake --build build
ctest --test-dir build --output-on-failure
```

`tools/memcheck` builds under `build-sanitize/` with AddressSanitizer and UndefinedBehaviorSanitizer. Exercise destruction, reassignment, bounds and source-object lifetimes. The checks can expose invalid reads/writes, use-after-free, double-free and undefined arithmetic on executed paths. Leak detection is probed against the installed runtime. Record any limitation it reports. `tools/benchmark` uses `build-release/`. The ordinary runner uses `build/` in Debug mode.

`tools/submitcheck` builds and checks the public, integration and selected custom cases, registration counts, sanitizers, benchmark, documentation sections and remaining starter markers. Complete your README with reproducible commands, observed sanitizer results, API and architecture, ownership and array semantics, limitations, review answers, and performance reasoning. Report any unsupported check. The checker reports evidence and incomplete items. A reviewer assigns points.

| Criterion | Points |
| --- | ---: |
| Memory safety and ownership | 25 |
| Functional correctness and edge cases | 25 |
| API design and array abstraction | 20 |
| Numerical operations | 15 |
| Performance analysis and benchmark quality | 10 |
| Reproducibility and documentation | 5 |
| **Total** | **100** |

**Starter conventions.** The engineering case leaves API names open. The assignment guide calls for stable contracts, so this starter fixes public names, exception categories, and logical initialization order while leaving private architecture to you. Both source documents agree on the required functionality and time allocation. `tools/runner.py` shares build, selection, reporting and process isolation between CTest and the four commands. `tests/test_core.hpp` holds the common assertions and registration code so storage tests can compile independently of the tensor header. Student tests use `tests/test_framework.hpp`.

**Independent work.** Use the teaching assistant for contract clarification, diagnostic questions, explanations of systems concepts and review of code you submit. Narrow implementation hints require an explicit request. You retain responsibility for all implementation decisions, fixes, custom numerical tests and performance work.
