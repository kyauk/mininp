"""Shared build, isolated test execution and submission reporting for MiniNumPy."""

import argparse
from collections import Counter
from dataclasses import dataclass
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
SUITES = ("unit_tests", "integration_tests", "custom_tests")
MILESTONES = ("storage", "tensor", "transform", "operations", "linalg", "integration")
STATUSES = {0: "PASS", 10: "FAIL", 11: "NOT IMPLEMENTED", 12: "BLOCKED"}
COLORS = {"PASS": "32", "FAIL": "31", "ERROR": "31", "NOT IMPLEMENTED": "33", "BLOCKED": "33"}
SECTIONS = (
    "Project overview", "Build instructions", "Public API", "Internal architecture",
    "Memory ownership model", "Array representation", "Transformation semantics",
    "Numerical behavior", "Testing methodology", "Custom tests", "Performance analysis",
    "Benchmark results", "Answers to conceptual questions", "Known limitations", "Future work",
)


class Infrastructure(Exception):
    pass


@dataclass(frozen=True)
class Case:
    binary: Path
    ident: str
    part: int
    title: str


def invoke(command, timeout, env=None):
    try:
        return subprocess.run(command, capture_output=True, text=True, errors="replace",
                              timeout=timeout, env=env)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise Infrastructure(str(exc)) from exc


def output(process):
    return (process.stdout + process.stderr).strip()


def checked(command, timeout):
    process = invoke(command, timeout)
    if process.returncode:
        raise Infrastructure("command failed: " + " ".join(map(str, command)) + "\n" + output(process))
    return process


def build(mode, targets):
    folder, config = {"normal": ("build", "Debug"), "memory": ("build-sanitize", "Debug"),
                      "speed": ("build-release", "Release")}[mode]
    location = ROOT / folder
    print(f"Building {', '.join(targets)} ({config}, {folder})", flush=True)
    checked(["cmake", "-S", ROOT, "-B", location, "-DCMAKE_BUILD_TYPE=" + config,
             "-DMINI_SANITIZERS=" + ("ON" if mode == "memory" else "OFF")], 120)
    checked(["cmake", "--build", location, "--config", config, "--parallel", "4",
             "--target", *targets], 600)
    return [location / "bin" / config / name for name in targets]


def discover(binaries, env=None):
    cases = {}
    for binary in binaries:
        process = invoke([binary, "--list"], 30, env)
        if process.returncode:
            raise Infrastructure(f"test discovery failed for {binary.name}: {output(process)}")
        for line in process.stdout.splitlines():
            columns = line.split("\t")
            if len(columns) != 3 or not columns[1].isdigit():
                raise Infrastructure(f"invalid registration from {binary.name}: {line!r}")
            ident, number, title = columns
            part = int(number)
            custom = binary.name == "custom_tests" or binary.name.startswith("custom_part_")
            valid_part = (part == 0 if ident == "custom.example" else 1 <= part <= 5) if custom else 1 <= part <= 6
            if not (valid_part and title and ident not in cases and
                    re.fullmatch(r"[a-z][a-z0-9_]*\.[a-z][a-z0-9_]*", ident) and
                    ident.startswith("custom.") == custom):
                raise Infrastructure(f"invalid or duplicate registration: {line!r}")
            cases[ident] = Case(binary, ident, part, title)
    if not cases:
        raise Infrastructure("no tests registered in selected executable(s)")
    return cases


def manifest_ids():
    path = ROOT / "custom_tests"
    ids = []
    for line_number, raw in enumerate(path.read_text().splitlines(), 1):
        ident = raw.strip()
        if not ident or ident.startswith("#"):
            continue
        if ident in ids or not re.fullmatch(r"custom\.[a-z][a-z0-9_]*", ident):
            raise Infrastructure(f"custom_tests line {line_number}: duplicate, public, or unknown ID {ident!r}")
        ids.append(ident)
    if not ids:
        raise Infrastructure("custom_tests contains no test IDs")
    return ids


def manifest(cases, ids=None):
    selected = []
    for ident in manifest_ids() if ids is None else ids:
        if ident not in cases:
            raise Infrastructure(f"custom_tests: unknown ID {ident!r}")
        selected.append(cases[ident])
    return selected


def run_cases(cases, env, counts):
    for test in cases:
        try:
            proc = invoke([test.binary, test.ident], 30, env)
            status = STATUSES.get(proc.returncode, "ERROR")
            detail = output(proc)
            if status == "PASS" and f"PASS {test.ident}" not in proc.stdout.splitlines():
                status = "ERROR"
                detail += "\nMissing completion record"
            if status == "ERROR":
                detail = f"process exit {proc.returncode}\n{detail}"
        except Infrastructure as exc:
            status, detail = "ERROR", str(exc)
        counts[status] += 1
        label = status
        if sys.stdout.isatty() and "NO_COLOR" not in os.environ:
            label = f"\033[{COLORS[status]}m{status}\033[0m"
        print(f"{label}  {test.ident}  {test.title}")
        if status != "PASS":
            print("    " + detail.replace("\n", "\n    "))


def summary(counts):
    if not counts:
        raise Infrastructure("no tests match the selection")
    print("Summary  " + "  ".join(f"{name} {counts[name]}" for name in COLORS))
    return 2 if counts["ERROR"] else int(counts["PASS"] != sum(counts.values()))


def report(cases, env=None):
    counts = Counter()
    run_cases(cases, env, counts)
    return summary(counts)


def sanitized_environment(binary):
    env = os.environ.copy()
    # A non-recovering diagnostic must produce a non-successful child status.
    def options(leaks):
        env["ASAN_OPTIONS"] = f"detect_leaks={leaks}:halt_on_error=1:exitcode=80"
        env["UBSAN_OPTIONS"] = "halt_on_error=1:print_stacktrace=1:exitcode=81"
        env["LSAN_OPTIONS"] = "exitcode=82"

    options(1)
    probe = invoke([binary, "--probe-leaks"], 30, env)
    if probe.returncode:
        detail = output(probe)
        if probe.returncode != 77 and not re.search(
                r"(detect_leaks|LeakSanitizer).*(not supported|unsupported|disabled)", detail, re.I):
            raise Infrastructure("leak detection probe failed: " + detail)
        print("LIMITATION  Leak detection unavailable in this sanitizer runtime.")
        options(0)
    else:
        print("Leak detection enabled (runtime probe passed).")
    print("AddressSanitizer and UndefinedBehaviorSanitizer enabled.")
    return env


def sanity(mode, args):
    parser = argparse.ArgumentParser(prog="tools/" + ("memcheck" if mode == "memory" else "sanitycheck"))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--part", type=int, choices=range(1, 7))
    group.add_argument("--test", metavar="ID")
    group.add_argument("--list", action="store_true")
    parser.add_argument("manifest", nargs="?", choices=["custom_tests"])
    opt = parser.parse_args(args)
    if opt.manifest and (opt.part or opt.test or opt.list):
        parser.error("choose a manifest or one selector")
    targets = SUITES
    if opt.part:
        targets = (MILESTONES[opt.part - 1] + "_tests",)
    elif opt.test:
        prefix = opt.test.partition(".")[0]
        if prefix not in (*MILESTONES, "custom"):
            raise Infrastructure(f"unknown test {opt.test!r}; use --list")
        targets = (prefix + "_tests",)
    elif opt.manifest:
        targets = ("custom_tests",)
    binaries = build(mode, targets)
    env = sanitized_environment(binaries[0]) if mode == "memory" else None
    cases = discover(binaries, env)
    if opt.list:
        for test in cases.values():
            print(f"{test.ident:35} Part {test.part}  {test.title}")
        return 0
    if opt.test:
        if opt.test not in cases:
            raise Infrastructure(f"unknown test {opt.test!r}; use --list")
        return report([cases[opt.test]], env)
    if opt.part:
        counts = Counter()
        run_cases(cases.values(), env, counts)
        try:
            if opt.part <= 5:
                ids = manifest_ids()
                if any(ident != "custom.example" for ident in ids):
                    custom = build(mode, [f"custom_part_{opt.part}"])
                    selected = manifest(discover(custom, env), ids)
                    run_cases((case for case in selected if case.part == opt.part), env, counts)
        except (Infrastructure, OSError) as exc:
            print(f"ERROR  Custom tests: {exc}")
            counts["ERROR"] += 1
        return summary(counts)
    if opt.manifest:
        selected = manifest(cases)
    else:
        selected = [case for case in cases.values() if not case.ident.startswith("custom.")]
        selected.extend(manifest(cases))
    return report(selected, env)


def benchmark():
    binary, = build("speed", ["bench_matmul"])
    process = invoke([binary], 900)
    print(output(process))
    if process.returncode not in (0, 1):
        raise Infrastructure(f"benchmark process exit {process.returncode}")
    return process.returncode


def registrations():
    cases = discover(build("normal", ["custom_tests"]))
    selected = manifest(cases)
    missing = cases.keys() - {case.ident for case in selected}
    counts = Counter(case.part for case in selected)
    for part in range(1, 6):
        print(f"Part {part}: {counts[part]} registered original test(s), 3 required")
    if missing:
        print("Missing from manifest: " + ", ".join(sorted(missing)))
    print("Originality, relevance and assertions require review.")
    return int(bool(missing) or any(counts[p] < 3 for p in range(1, 6)))


def documents():
    absent = []
    for name in ("ASSIGNMENT.md", "README.md"):
        if not (ROOT / name).is_file():
            absent.append(name)
    if absent:
        print("Missing documents: " + ", ".join(absent))
        return 1
    readme = (ROOT / "README.md").read_text()
    fields = dict(re.findall(r"^## ([^\n]+)\n(.*?)(?=^## |\Z)", readme, re.M | re.S))
    empty = [s for s in SECTIONS if not fields.get(s, "").strip()]
    if empty:
        print("Missing or empty README sections: " + ", ".join(empty))
    print("Design, sanitizer evidence, measurements and explanations require review.")
    return int(bool(empty))


def placeholders():
    findings = []
    for file in sorted((ROOT / "src").glob("*.cpp")):
        for number, line in enumerate(file.read_text().splitlines(), 1):
            if "throw NotImplemented" in line or "TODO Part" in line:
                findings.append(f"{file.name}:{number}")
    if findings:
        print("Starter markers: " + ", ".join(findings))
    return int(bool(findings))


def submit():
    stages = [
        ("Compilation, public, integration and selected custom tests", lambda: sanity("normal", [])),
        ("Custom test registration", registrations),
        ("Sanitizers", lambda: sanity("memory", [])),
        ("Release benchmark", benchmark),
        ("Documentation", documents),
        ("Outstanding implementation markers", placeholders),
    ]
    result = 0
    for title, action in stages:
        print("\n" + title, flush=True)
        try:
            code = action()
        except (Infrastructure, OSError) as exc:
            print(f"ERROR  {exc}")
            code = 2
        result = max(result, code)
        print(f"{title} — " + {0: "complete", 1: "incomplete", 2: "error"}[code])
    print("Qualitative grading requires human review. No points assigned.")
    return result


def main(tool, args=None):
    args = sys.argv[1:] if args is None else args
    try:
        if tool == "ctest":
            cases = discover([Path(args[0])])
            return report(list(cases.values()))
        if tool in ("sanitycheck", "memcheck"):
            return sanity("memory" if tool == "memcheck" else "normal", args)
        if args:
            raise Infrastructure(f"usage: tools/{tool}")
        if tool == "benchmark":
            return benchmark()
        if tool == "submitcheck":
            return submit()
        raise Infrastructure(f"unknown tool {tool!r}")
    except (Infrastructure, OSError) as exc:
        print(f"ERROR  {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1], sys.argv[2:]))
