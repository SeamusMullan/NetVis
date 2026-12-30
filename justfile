# SPDX-License-Identifier: Apache-2.0
# NetVis task runner. Run `just` for the list, `just --show <recipe>` for a body.
# The presets in CMakePresets.json own every build setting; this file only calls
# them. Paths passed to run/query/screenshot are relative to where you call just.

set positional-arguments

root := justfile_directory()
python := env("PYTHON", "python3")

# macOS puts the GUI binary inside the bundle.
app := if os() == "macos" { "netvis.app/Contents/MacOS/netvis" } else { "netvis" }

# Same options as the sanitizer jobs in ci.yml: stop at the first report.
export ASAN_OPTIONS := "halt_on_error=1:detect_leaks=0"
export UBSAN_OPTIONS := "halt_on_error=1:print_stacktrace=1"
export TSAN_OPTIONS := "halt_on_error=1"

[private]
default:
    @just --list --unsorted

# --- Build -------------------------------------------------------------------

# Configure and build a preset: release, debug, core-only, asan, ubsan, tsan
[group('build')]
build preset="release": (_build preset)

# Configure a preset, then build all of it or only the named targets. The output
# goes to stderr so that `just query ... | jq` and `just bench > f.json` stay valid.
[private]
_build preset *targets:
    @cmake --preset {{ preset }} --log-level=WARNING >&2
    @cmake --build --preset {{ preset }} {{ if targets == "" { "" } else { "--target " + targets } }} >&2

# Delete all build output (the next build downloads the dependencies again)
[group('build')]
clean:
    rm -rf build

# --- Run ---------------------------------------------------------------------

# Build and open the release app: just run model.onnx
[group('run')]
[no-cd]
run *args: (_build "release" "netvis")
    @"{{ root }}/build/release/{{ app }}" "$@"

# Build and open the debug app
[group('run')]
[no-cd]
run-debug *args: (_build "debug" "netvis")
    @"{{ root }}/build/debug/{{ app }}" "$@"

# Render a model to a PNG: just screenshot out.png model.onnx --canvas-only
[group('run')]
[no-cd]
screenshot out *args: (_build "release" "netvis")
    @"{{ root }}/build/release/{{ app }}" --screenshot "$@"

# Ask one question about a model, as JSON (see docs/agent-cli.md)
[group('run')]
[no-cd]
query *args: (_build "core-only" "netvis_query")
    @"{{ root }}/build/core/netvis_query" "$@"

# --- Test --------------------------------------------------------------------

# Build and run the headless suite; extra arguments go to ctest
[group('test')]
test *args: (_build "core-only")
    @ctest --preset core-only "$@"

# Run only the test cases that match a doctest pattern: just test-case '*gguf*'
[group('test')]
test-case pattern *args: (_build "core-only" "netvis_tests")
    @shift; ./build/core/netvis_tests --test-case="{{ pattern }}" "$@"

# Run the suite under a sanitizer: asan (includes UBSan), ubsan or tsan
[group('test')]
sanitize san="asan": (_build san "netvis_tests")
    @ctest --preset {{ san }}

# Build the GUI app and run the suite against the release build
[group('test')]
test-app: (_build "release")
    @ctest --preset release

# The CI checks that can run on this machine (not the perf gate or Windows jobs)
[group('test')]
ci: test (sanitize "asan") (sanitize "ubsan") (sanitize "tsan") test-app

# Regenerate the fixture models (the test build also does this)
[group('test')]
fixtures:
    {{ python }} tools/gen_fixtures.py tests/fixtures

# --- Benchmark ---------------------------------------------------------------

# Run the benchmark, JSON to stdout: just bench --bench-quick
[group('bench')]
[no-cd]
bench *args="--bench": (_build "core-only" "netvis_bench")
    @"{{ root }}/build/core/netvis_bench" "$@"

# Compare a full run with bench/baseline.json (only CI hardware gets a verdict)
[group('bench')]
bench-gate: (_build "core-only" "netvis_bench")
    #!/usr/bin/env bash
    set -euo pipefail
    ./build/core/netvis_bench --bench > build/bench-current.json
    status=0
    "{{ python }}" tools/bench_gate.py --baseline bench/baseline.json \
        --current build/bench-current.json || status=$?
    # Exit 2 = different machine class, so no verdict. CI passes it too.
    if [ "$status" -eq 2 ]; then
        echo "bench-gate: no verdict, this machine does not match the baseline"
        exit 0
    fi
    exit "$status"

# --- Docs, assets, packaging -------------------------------------------------

# Generate the API docs into build/doxygen/html (needs doxygen)
[group('misc')]
docs:
    mkdir -p build/doxygen
    doxygen Doxyfile

# Check plugin manifests; with no arguments, checks plugins/examples
[group('misc')]
validate-plugins *manifests="plugins/examples/*/plugin.json":
    {{ python }} tools/validate_plugin.py {{ manifests }}

# Rebuild the icon files from assets/netvis.svg (needs ImageMagick)
[group('misc')]
icons:
    bash tools/gen_icons.sh

# Build this platform's installer into build/package: just package 1.2.0
[group('misc')]
package version:
    cmake -B build/package -G Ninja -DCMAKE_BUILD_TYPE=Release -DNETVIS_VERSION={{ version }} -DNETVIS_BUILD_TESTS=OFF
    cmake --build build/package
    cd build/package && cpack
