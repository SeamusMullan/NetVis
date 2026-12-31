# SPDX-License-Identifier: Apache-2.0
# NetVis — speed-first neural network model viewer.
# Single CMake codebase for Windows / Linux / macOS (spec §1, §9).
cmake_minimum_required(VERSION 3.24)

# Version drives CPack/installer metadata. CI passes -DNETVIS_VERSION=X.Y.Z
# extracted from the release tag; the fallback tracks the current release so a
# local build reports a real version in About / the MCP handshake.
if(NOT DEFINED NETVIS_VERSION)
  set(NETVIS_VERSION "0.9.5")
endif()
# v0.9.5 shipped Windows binaries stamped "0" instead of "0.9.5" while Linux and
# macOS were correct, from the same -DNETVIS_VERSION=0.9.5. project(VERSION)
# accepts a bare "0" happily, so the mis-stamp reached a published release in
# silence. Refuse anything that is not X.Y.Z, and echo the value so a bad one is
# visible in the configure log rather than only in the finished binary.
if(NOT NETVIS_VERSION MATCHES "^[0-9]+\\.[0-9]+\\.[0-9]+$")
  message(FATAL_ERROR
    "NETVIS_VERSION must be X.Y.Z, got '${NETVIS_VERSION}'")
endif()
message(STATUS "NetVis version: ${NETVIS_VERSION}")
project(netvis VERSION ${NETVIS_VERSION} LANGUAGES C CXX)

# --- Global standards --------------------------------------------------------
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_C_STANDARD 11)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# DECISION (spec §9): Release uses -O2 + LTO for the perf budget. LTO only in
# Release so Debug stays fast to build.
if(CMAKE_BUILD_TYPE STREQUAL "Release")
  include(CheckIPOSupported)
  check_ipo_supported(RESULT _ipo OUTPUT _ipo_msg)
  if(_ipo)
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION ON)
  endif()
endif()

# Warnings-as-errors on the project's OWN code only (spec §2.6, §9). Applied via
# a helper target, never to third_party.
add_library(netvis_warnings INTERFACE)
if(MSVC)
  target_compile_options(netvis_warnings INTERFACE /W4 /WX /permissive-)
  # MSVC flags standard C funcs (getenv/fopen/...) as "unsafe" C4996 under /WX.
  # They are used correctly and portably; silence the CRT deprecation so /WX
  # still catches real warnings.
  target_compile_definitions(netvis_warnings INTERFACE _CRT_SECURE_NO_WARNINGS)
else()
  target_compile_options(netvis_warnings INTERFACE
    -Wall -Wextra -Wpedantic -Werror
    -Wno-error=unused-parameter)
endif()

include(FetchContent)
set(FETCHCONTENT_QUIET OFF)

# Some pinned deps (miniz 3.0.2, glfw 3.4) declare cmake_minimum_required below
# what CMake 4.x still supports. Allow their old policy floor rather than forking
# them — we never rely on their deprecated policy behavior.
set(CMAKE_POLICY_VERSION_MINIMUM 3.5)

# --- Options -----------------------------------------------------------------
option(NETVIS_BUILD_TESTS "Build unit tests" ON)
option(NETVIS_BUILD_APP "Build the GUI app (needs OpenGL/GLFW)" ON)

# Sanitizers (CI correctness gate). One of: OFF, address, undefined, thread.
# Applied to our OWN code via netvis_warnings so third_party is not instrumented
# for -Werror purposes, but the flags must also reach the linker — so they go on
# a dedicated INTERFACE target linked by every NetVis target.
set(NETVIS_SANITIZER "OFF" CACHE STRING "Sanitizer: OFF|address|undefined|thread")
set_property(CACHE NETVIS_SANITIZER PROPERTY STRINGS OFF address undefined thread)
add_library(netvis_sanitize INTERFACE)
if(NOT NETVIS_SANITIZER STREQUAL "OFF")
  if(MSVC)
    # MSVC only ships /fsanitize=address; UBSan/TSan are no-ops there.
    if(NETVIS_SANITIZER STREQUAL "address")
      target_compile_options(netvis_sanitize INTERFACE /fsanitize=address)
    endif()
  else()
    # address+undefined can combine; thread must run alone (incompatible).
    if(NETVIS_SANITIZER STREQUAL "address")
      set(_san "address,undefined")
    else()
      set(_san "${NETVIS_SANITIZER}")
    endif()
    target_compile_options(netvis_sanitize INTERFACE
      -fsanitize=${_san} -fno-omit-frame-pointer -g)
    target_link_options(netvis_sanitize INTERFACE -fsanitize=${_san})
  endif()
endif()

# =============================================================================
#  Dependencies (FetchContent, pinned — spec §2.6, §9)
# =============================================================================

# nlohmann/json — SafeTensors header + config files.
# Release archive, not git: 110 KB against a clone of about 190 MB even when shallow.
# The hash is the one published in the v3.11.3 release notes; update both together.
FetchContent_Declare(nlohmann_json
  URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz
  URL_HASH SHA256=d6c65aca6b1ed68e7a182f4757257b107ae403032760ed6ef121c9d55e81757d
  DOWNLOAD_EXTRACT_TIMESTAMP FALSE)
set(JSON_BuildTests OFF CACHE INTERNAL "")
FetchContent_MakeAvailable(nlohmann_json)

# The git dependencies below use GIT_SHALLOW to skip the history. It needs a tag or
# branch: stb is pinned to a bare commit, so it stays a full clone.

# miniz — PyTorch zip reader. Amalgamated single-file lib.
FetchContent_Declare(miniz
  GIT_REPOSITORY https://github.com/richgel999/miniz.git
  GIT_TAG 3.0.2
  GIT_SHALLOW TRUE)
set(BUILD_EXAMPLES OFF CACHE INTERNAL "")
set(BUILD_TESTS OFF CACHE INTERNAL "")
FetchContent_MakeAvailable(miniz)

# stb — stb_image_write for PNG export (header-only, pinned commit).
FetchContent_Declare(stb
  GIT_REPOSITORY https://github.com/nothings/stb.git
  GIT_TAG 31c1ad37456438565541f4919958214b6e762fb4)
FetchContent_MakeAvailable(stb)
add_library(stb INTERFACE)
target_include_directories(stb INTERFACE ${stb_SOURCE_DIR})

# wasm3 — single-file WebAssembly interpreter for the v0.6.0 WASM plugin backend
# (#10). Chosen over wasmtime to keep the single-static-binary invariant (no LLVM/
# codegen dep) and cross-platform portability; the host-API boundary is kept
# runtime-agnostic so wasmtime is a later drop-in. Source-only, pinned tag. The
# gas-metering define enables the fuel/step cap used to kill a hostile module.
option(NETVIS_ENABLE_WASM "Build the WASM (wasm3) plugin backend" ON)
if(NETVIS_ENABLE_WASM)
  FetchContent_Declare(wasm3
    GIT_REPOSITORY https://github.com/wasm3/wasm3.git
    GIT_TAG v0.5.0
    GIT_SHALLOW TRUE)
  # POPULATE ONLY — do NOT run wasm3's own CMakeLists (it pulls in uvwasi/WASI,
  # which we explicitly do NOT want: the sandbox must expose zero syscalls). We
  # compile only the interpreter core from source/*.c into our own static target.
  FetchContent_GetProperties(wasm3)
  if(NOT wasm3_POPULATED)
    FetchContent_Populate(wasm3)
  endif()
  # Patch the fetched wasm3 source (idempotent; runs at configure time so the
  # pinned upstream tag stays pristine; non-fatal if anchors drift):
  #   * m3_exec.h — fuel on the loop back-edge so a tight-loop module is killable
  #     (the weak m3_Yield hook only fires on Call).
  #   * m3_core.c — drop wasm3's fallback m3_Yield, which on MSVC (where M3_WEAK is
  #     empty) is a second STRONG definition and collides with the host's fuel
  #     m3_Yield at link (LNK2005 -> netvis.exe LNK1169). Host def stays sole.
  find_package(Python3 COMPONENTS Interpreter QUIET)
  if(Python3_Interpreter_FOUND)
    execute_process(
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tools/patch_wasm3.py
              ${wasm3_SOURCE_DIR}/source)
  endif()
  file(GLOB WASM3_SRC ${wasm3_SOURCE_DIR}/source/*.c)
  # Drop the WASI/uvwasi host-API translation units: we expose ZERO syscalls, so
  # they are dead weight, and they are the files that reference the unfetched
  # uvwasi headers (guarded, but excluded for clarity + smaller builds).
  list(FILTER WASM3_SRC EXCLUDE REGEX "m3_api_(wasi|uvwasi|meta_wasi)\\.c$")
  add_library(wasm3 STATIC ${WASM3_SRC})
  target_include_directories(wasm3 PUBLIC ${wasm3_SOURCE_DIR}/source)
  target_compile_definitions(wasm3 PUBLIC d_m3MaxFunctionStackHeight=1024)
  # wasm3's own C sources must NOT inherit our strict warnings-as-errors.
  if(MSVC)
    target_compile_options(wasm3 PRIVATE /w)
  else()
    target_compile_options(wasm3 PRIVATE -w)
  endif()
endif()

# doctest — unit test harness (tests only).
if(NETVIS_BUILD_TESTS)
  FetchContent_Declare(doctest
    GIT_REPOSITORY https://github.com/onqtam/doctest.git
    GIT_TAG v2.4.11
    GIT_SHALLOW TRUE)
  FetchContent_MakeAvailable(doctest)
endif()

# =============================================================================
#  netvis_core — core + ir + parsers + engine. NO GUI dependencies (spec §9).
# =============================================================================
file(GLOB_RECURSE NETVIS_CORE_SRC CONFIGURE_DEPENDS
  ${CMAKE_SOURCE_DIR}/src/core/*.cpp
  ${CMAKE_SOURCE_DIR}/src/ir/*.cpp
  ${CMAKE_SOURCE_DIR}/src/parsers/*.cpp
  ${CMAKE_SOURCE_DIR}/src/engine/*.cpp)

# v0.9.4: a few files live under src/view/ by topic but carry NO ImGui/GLFW
# dependency, and belong in the core library so netvis_tests (which links
# netvis_core only) can actually exercise them. Without this their tests compile
# and then fail to LINK, which is worse than having no test: it breaks the build
# while appearing to add coverage.
#
# The bar for this list is strict — the file must include no view header and no
# ImGui type. Anything that needs ImVec2/ImU32 stays in the GUI target.
list(APPEND NETVIS_CORE_SRC
  ${CMAKE_SOURCE_DIR}/src/view/SessionStore.cpp   # #103: JSON + filesystem only
  ${CMAKE_SOURCE_DIR}/src/view/CategoryStyle.cpp  # #104: pure colour tables
  ${CMAKE_SOURCE_DIR}/src/view/ViewPrefs.cpp      # #151: JSON + filesystem only
  ${CMAKE_SOURCE_DIR}/src/view/TextContrast.cpp   # #150: WCAG contrast maths
  ${CMAKE_SOURCE_DIR}/src/view/CanvasTheme.cpp    # the graph's colours
  ${CMAKE_SOURCE_DIR}/src/view/CanvasInput.cpp    # #158: pure gesture maths
)

add_library(netvis_core STATIC ${NETVIS_CORE_SRC})
target_include_directories(netvis_core PUBLIC ${CMAKE_SOURCE_DIR}/src)
# The repo root, PRIVATE, so the WASM adapters can include the shipped SDK header
# (plugins/sdk/netvis_plugin.h) and take their caps from it instead of copying them.
target_include_directories(netvis_core PRIVATE ${CMAKE_SOURCE_DIR})
# Version string for headless surfaces (the MCP serverInfo). Same value CPack
# stamps on installers, so a served version always matches the artifact's.
target_compile_definitions(netvis_core PUBLIC NETVIS_VERSION_STRING="${NETVIS_VERSION}")
target_link_libraries(netvis_core
  PUBLIC nlohmann_json::nlohmann_json netvis_sanitize
  PRIVATE netvis_warnings)
# miniz target name varies by version; link if present.
if(TARGET miniz)
  target_link_libraries(netvis_core PUBLIC miniz)
endif()
target_include_directories(netvis_core PUBLIC ${miniz_SOURCE_DIR} ${miniz_BINARY_DIR})

find_package(Threads REQUIRED)
target_link_libraries(netvis_core PUBLIC Threads::Threads)

# wasm3 plugin backend (#10): link + define the guard so the WASM binding code
# compiles in. When NETVIS_ENABLE_WASM is OFF, the backend compiles to no-ops.
if(NETVIS_ENABLE_WASM AND TARGET wasm3)
  target_link_libraries(netvis_core PUBLIC wasm3)
  target_compile_definitions(netvis_core PUBLIC NETVIS_ENABLE_WASM=1)
endif()

# =============================================================================
#  netvis — the GUI application (GLFW + OpenGL + Dear ImGui).
# =============================================================================
if(NETVIS_BUILD_APP)
  # GLFW — windowing + input.
  FetchContent_Declare(glfw
    GIT_REPOSITORY https://github.com/glfw/glfw.git
    GIT_TAG 3.4
    GIT_SHALLOW TRUE)
  set(GLFW_BUILD_EXAMPLES OFF CACHE INTERNAL "")
  set(GLFW_BUILD_TESTS OFF CACHE INTERNAL "")
  set(GLFW_BUILD_DOCS OFF CACHE INTERNAL "")
  set(GLFW_INSTALL OFF CACHE INTERNAL "")
  # On Linux, build BOTH GLFW backends into one binary: GLFW picks Wayland at
  # runtime when a Wayland compositor is running and falls back to X11 otherwise
  # (NETVIS_PLATFORM=x11|wayland overrides that, see App::init). The Wayland
  # backend needs wayland-scanner plus the wayland-client/-cursor/-egl and
  # xkbcommon dev packages, so the default AUTO builds it only when those are
  # present and otherwise keeps the X11-only build (which still runs on Wayland
  # through XWayland). ON makes a missing dependency a configure error; OFF
  # always skips it.
  set(NETVIS_GLFW_WAYLAND AUTO CACHE STRING
    "Build the GLFW Wayland backend on Linux (AUTO, ON or OFF)")
  set_property(CACHE NETVIS_GLFW_WAYLAND PROPERTY STRINGS AUTO ON OFF)
  if(UNIX AND NOT APPLE)
    set(_netvis_wayland OFF)
    if(NETVIS_GLFW_WAYLAND STREQUAL "AUTO")
      find_package(PkgConfig QUIET)
      find_program(NETVIS_WAYLAND_SCANNER wayland-scanner)
      if(PKG_CONFIG_FOUND AND NETVIS_WAYLAND_SCANNER)
        pkg_check_modules(NETVIS_WAYLAND_DEPS QUIET
          wayland-client>=0.2.7 wayland-cursor>=0.2.7 wayland-egl>=0.2.7
          xkbcommon>=0.5.0)
      endif()
      if(NETVIS_WAYLAND_DEPS_FOUND)
        set(_netvis_wayland ON)
      else()
        message(STATUS "NetVis: Wayland dev packages not found; building the "
          "GLFW X11 backend only (runs on Wayland via XWayland). Install "
          "wayland-scanner, wayland-client/-cursor/-egl and xkbcommon dev "
          "packages for native Wayland.")
      endif()
    elseif(NETVIS_GLFW_WAYLAND)
      set(_netvis_wayland ON)
    endif()
    set(GLFW_BUILD_WAYLAND ${_netvis_wayland} CACHE INTERNAL "")
    set(GLFW_BUILD_X11 ON CACHE INTERNAL "")
    message(STATUS "NetVis: GLFW Wayland backend: ${_netvis_wayland}")
  endif()
  FetchContent_MakeAvailable(glfw)

  # Dear ImGui (docking branch) — panels, dialogs, and the ImDrawList canvas.
  FetchContent_Declare(imgui
    GIT_REPOSITORY https://github.com/ocornut/imgui.git
    GIT_TAG v1.92.8-docking
    GIT_SHALLOW TRUE)
  FetchContent_MakeAvailable(imgui)

  add_library(imgui STATIC
    ${imgui_SOURCE_DIR}/imgui.cpp
    ${imgui_SOURCE_DIR}/imgui_draw.cpp
    ${imgui_SOURCE_DIR}/imgui_tables.cpp
    ${imgui_SOURCE_DIR}/imgui_widgets.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_glfw.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_opengl3.cpp)
  target_include_directories(imgui PUBLIC
    ${imgui_SOURCE_DIR} ${imgui_SOURCE_DIR}/backends)
  target_link_libraries(imgui PUBLIC glfw)
  find_package(OpenGL REQUIRED)
  target_link_libraries(imgui PUBLIC OpenGL::GL)

  # tinyfiledialogs — native open-file dialog (spec §8.7). C source.
  FetchContent_Declare(tinyfiledialogs
    GIT_REPOSITORY https://github.com/native-toolkit/tinyfiledialogs.git
    GIT_TAG 2.9.3
    GIT_SHALLOW TRUE)
  FetchContent_MakeAvailable(tinyfiledialogs)
  add_library(tinyfiledialogs STATIC ${tinyfiledialogs_SOURCE_DIR}/tinyfiledialogs.c)
  target_include_directories(tinyfiledialogs PUBLIC ${tinyfiledialogs_SOURCE_DIR})

  file(GLOB_RECURSE NETVIS_VIEW_SRC CONFIGURE_DEPENDS
    ${CMAKE_SOURCE_DIR}/src/view/*.cpp)

  # Drop the files already compiled into netvis_core (see the list above the
  # add_library call). The glob would otherwise compile them a SECOND time into
  # this target, and since netvis links netvis_core that is a duplicate-symbol
  # link error — the failure mode is confusing enough to be worth this comment.
  list(REMOVE_ITEM NETVIS_VIEW_SRC
    ${CMAKE_SOURCE_DIR}/src/view/SessionStore.cpp
    ${CMAKE_SOURCE_DIR}/src/view/CategoryStyle.cpp
    ${CMAKE_SOURCE_DIR}/src/view/CanvasTheme.cpp
    ${CMAKE_SOURCE_DIR}/src/view/ViewPrefs.cpp
    ${CMAKE_SOURCE_DIR}/src/view/TextContrast.cpp
    ${CMAKE_SOURCE_DIR}/src/view/CanvasInput.cpp)

  # WIN32 => link the GUI subsystem so double-clicking the .exe does NOT open a
  # console window alongside the app (CMake keeps `int main` as the entry via
  # /ENTRY:mainCRTStartup below, so no WinMain rewrite is needed). On Windows the
  # .rc embeds the app icon into the executable. Non-Windows: WIN32/the .rc are
  # ignored, so this is a single cross-platform add_executable.
  set(NETVIS_WIN_RC "")
  if(WIN32)
    set(NETVIS_WIN_RC ${CMAKE_SOURCE_DIR}/assets/netvis.rc)
  endif()
  add_executable(netvis WIN32
    ${CMAKE_SOURCE_DIR}/src/main.cpp ${NETVIS_VIEW_SRC} ${NETVIS_WIN_RC})
  target_link_libraries(netvis
    PRIVATE netvis_core imgui glfw tinyfiledialogs stb OpenGL::GL netvis_warnings)
  target_include_directories(netvis PRIVATE ${CMAKE_SOURCE_DIR}/src)

  # #158: macOS trackpad pinch + precise-scroll bridge. GLFW 3.4 drops
  # NSEventTypeMagnify and flattens scroll deltas, so an NSEvent local monitor
  # (Objective-C++, ~70 lines) supplies both. The file is not matched by the
  # src/view/*.cpp glob above, so non-Apple builds never see it; they compile
  # PlatformGestures_stub.cpp instead (an empty TU on Apple).
  #
  # The .mm is compiled as a CXX source, forced to Objective-C++ with `-x`, rather
  # than via enable_language(OBJCXX): enabling OBJCXX makes CMake compile GLFW's
  # own .m files as Objective-C++ too, and they do not build as C++. LANGUAGE CXX
  # also gives the file the target's C++20 standard and netvis_warnings like every
  # other source. (CMake puts `-x c++` first; the later `-x objective-c++` wins.)
  # ARC is per-file, so the rest of the target is untouched.
  if(APPLE)
    target_sources(netvis PRIVATE ${CMAKE_SOURCE_DIR}/src/view/PlatformGestures_mac.mm)
    set_source_files_properties(${CMAKE_SOURCE_DIR}/src/view/PlatformGestures_mac.mm
      PROPERTIES LANGUAGE CXX
                 COMPILE_OPTIONS "-xobjective-c++;-fobjc-arc")
    target_link_libraries(netvis PRIVATE "-framework AppKit")
  endif()

  # Build provenance for the About window. Stamped in as strings because none of
  # it is discoverable at runtime — the toolchain that produced the binary is
  # known only to the configure step that invoked it. $<CONFIG> rather than
  # CMAKE_BUILD_TYPE so multi-config generators (MSVC, Xcode) stamp the config
  # actually built instead of an empty string.
  target_compile_definitions(netvis PRIVATE
    NETVIS_BUILD_CMAKE_VERSION="${CMAKE_VERSION}"
    NETVIS_BUILD_COMPILER="${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}"
    NETVIS_BUILD_CXX_STANDARD="${CMAKE_CXX_STANDARD}"
    NETVIS_BUILD_SYSTEM="${CMAKE_SYSTEM_NAME} ${CMAKE_SYSTEM_PROCESSOR}"
    NETVIS_BUILD_CONFIG="$<CONFIG>")

  if(WIN32 AND MSVC)
    # GUI subsystem but keep the standard C `main` entry point (no WinMain).
    target_link_options(netvis PRIVATE /SUBSYSTEM:WINDOWS /ENTRY:mainCRTStartup)
  elseif(WIN32 AND (MINGW OR CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang"))
    target_link_options(netvis PRIVATE -mwindows)
  endif()

  # macOS: build a .app bundle so the .pkg installs a normal double-clickable app,
  # with the app icon (.icns) referenced from the bundle Info.plist.
  if(APPLE)
    set(NETVIS_ICNS ${CMAKE_SOURCE_DIR}/assets/netvis.icns)
    target_sources(netvis PRIVATE ${NETVIS_ICNS})
    set_source_files_properties(${NETVIS_ICNS} PROPERTIES
      MACOSX_PACKAGE_LOCATION "Resources")
    set_target_properties(netvis PROPERTIES
      MACOSX_BUNDLE TRUE
      MACOSX_BUNDLE_BUNDLE_NAME "NetVis"
      MACOSX_BUNDLE_GUI_IDENTIFIER "com.seamusmullan.netvis"
      MACOSX_BUNDLE_BUNDLE_VERSION "${PROJECT_VERSION}"
      MACOSX_BUNDLE_SHORT_VERSION_STRING "${PROJECT_VERSION}"
      MACOSX_BUNDLE_ICON_FILE "netvis.icns")
  endif()

  # --- Install rules (consumed by CPack) -------------------------------------
  # Windows/Linux install the bare executable; macOS installs the .app bundle.
  # Install the app. Specify BOTH BUNDLE and RUNTIME destinations so the correct
  # one fires per platform (macOS = BUNDLE for the .app, Win/Linux = RUNTIME for
  # the bare exe) from a single rule — a BUNDLE-only rule on macOS was staging an
  # empty payload in some CPack/productbuild setups.
  install(TARGETS netvis
          BUNDLE  DESTINATION .
          RUNTIME DESTINATION bin)
  install(FILES ${CMAKE_SOURCE_DIR}/README.md ${CMAKE_SOURCE_DIR}/DECISIONS.md
          DESTINATION share/netvis OPTIONAL)
  # The LICENSE ships inside every installer payload (all platforms). The NSIS
  # license-agreement page + macOS/other license display are wired via
  # CPACK_RESOURCE_FILE_LICENSE below.
  install(FILES ${CMAKE_SOURCE_DIR}/LICENSE DESTINATION share/netvis)
  # The font compiled into the app; its licence must go wherever the font goes.
  install(FILES ${CMAKE_SOURCE_DIR}/assets/fonts/Inter-LICENSE.txt DESTINATION share/netvis)
  # Linux: ship the PNG icon for desktop-entry / launcher use (harmless elsewhere).
  if(UNIX AND NOT APPLE)
    install(FILES ${CMAKE_SOURCE_DIR}/assets/netvis.png
            DESTINATION share/icons/hicolor/256x256/apps OPTIONAL)
    # The desktop entry's basename must match the Wayland app_id / X11 WM_CLASS
    # set in App::init ("netvis"): Wayland has no window-icon API, so this file
    # is how compositors find the icon and group the window in the taskbar.
    install(FILES ${CMAKE_SOURCE_DIR}/assets/netvis.desktop
            DESTINATION share/applications)
  endif()
  # Windows: the PATH helper the NSIS installer shells out to, at install AND at
  # uninstall time (#149). It ships inside the payload rather than living only in
  # the source tree because the uninstaller has to be able to call it on a machine
  # that never had the repo — CPack's uninstall hook runs before file deletion, so
  # it is still here when it is needed. See the NSIS packaging block below.
  if(WIN32)
    install(FILES ${CMAKE_SOURCE_DIR}/packaging/windows/netvis-path.ps1
            DESTINATION share/netvis)
  endif()
endif()

# =============================================================================
#  netvis_bench — headless benchmark CLI (#97). Links only netvis_core.
#
#  The --bench flags also exist on the GUI binary, which is convenient for a
#  developer who already has it built. CI is a different case: the perf gate
#  needs a Release binary on every push and PR, and making it build the whole
#  GLFW/OpenGL/ImGui/tinyfiledialogs chain — plus install the X11/GL dev packages
#  — just to run a benchmark that never opens a window would be minutes of CI
#  time for nothing. This target is the same code with none of that: it links
#  netvis_core exactly as netvis_tests does, so it builds anywhere ctest builds.
#
#  Deliberately NOT gated on NETVIS_BUILD_APP: the whole point is that it works
#  on a headless runner where the app is switched off.
# =============================================================================
add_executable(netvis_bench ${CMAKE_SOURCE_DIR}/src/bench_main.cpp)
target_link_libraries(netvis_bench PRIVATE netvis_core)
target_include_directories(netvis_bench PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(netvis_bench PRIVATE netvis_warnings)

# =============================================================================
#  netvis_query — headless agent query CLI. Links only netvis_core.
#
#  Same rationale as netvis_bench: the query CLI's audience is automated
#  tooling on headless machines (CI runners, remote debug boxes, agent
#  sandboxes) where building the GLFW/OpenGL/ImGui chain is impossible or
#  pointless. The GUI binary keeps its `netvis query ...` dispatch for local
#  convenience; both call engine/QueryCli.h's run_query, so they cannot drift.
#  Deliberately NOT gated on NETVIS_BUILD_APP.
# =============================================================================
add_executable(netvis_query ${CMAKE_SOURCE_DIR}/src/query_main.cpp)
target_link_libraries(netvis_query PRIVATE netvis_core)
target_include_directories(netvis_query PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(netvis_query PRIVATE netvis_warnings)

# =============================================================================
#  netvis_mcp — MCP server over the query engine. Links only netvis_core.
#
#  MCP clients spawn their servers over stdio and own the process for the
#  session, so this is the binary an agent's server configuration points at.
#  The GUI binary (`netvis mcp`) and netvis_query (`netvis_query mcp`) start
#  the identical loop from engine/McpServer.h, so all three entries are
#  interchangeable and cannot drift. Deliberately NOT gated on NETVIS_BUILD_APP.
# =============================================================================
add_executable(netvis_mcp ${CMAKE_SOURCE_DIR}/src/mcp_main.cpp)
target_link_libraries(netvis_mcp PRIVATE netvis_core)
target_include_directories(netvis_mcp PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(netvis_mcp PRIVATE netvis_warnings)

# The headless binaries ship in the per-OS installers alongside the app: an MCP
# client resolves `netvis_mcp` from PATH on every platform (bare names get the
# platform's executable-extension handling for free, exactly like npx-style
# servers), so distribution is what makes the plugin work out of the box.
install(TARGETS netvis_query netvis_mcp RUNTIME DESTINATION bin)

# =============================================================================
#  netvis_tests — links only netvis_core (spec §9, headless ctest).
# =============================================================================
if(NETVIS_BUILD_TESTS)
  enable_testing()
  file(GLOB_RECURSE NETVIS_TEST_SRC CONFIGURE_DEPENDS
    ${CMAKE_SOURCE_DIR}/tests/*.cpp)
  if(NETVIS_TEST_SRC)
    add_executable(netvis_tests ${NETVIS_TEST_SRC})
    target_link_libraries(netvis_tests PRIVATE netvis_core doctest::doctest)
    # ${CMAKE_SOURCE_DIR} on the path so test_sdk_abi.cpp can include the shipped
    # plugins/sdk/netvis_plugin.h (the SDK<->C++ drift guard, #10 Increment D).
    target_include_directories(netvis_tests PRIVATE
      ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR})
    if(MSVC)
      # doctest 2.4.11 forward-declares std::basic_ostream and friends instead
      # of including <ostream>. The MSVC STL that ships with Visual Studio 2026
      # (toolset 14.51) defines inline string_view/iostream operators that need
      # the complete type, so every test TU failed with C2027/C2065 in
      # <__msvc_string_view.hpp>. This switch makes doctest include the real
      # headers; doctest already turns it on by itself under libc++.
      target_compile_definitions(netvis_tests PRIVATE DOCTEST_CONFIG_USE_STD_HEADERS)
      # doctest's per-assertion templates plus nlohmann::json can push one test
      # TU past the default object-file section limit (fatal error C1128).
      # /bigobj raises it; it only changes the .obj format, never the program.
      target_compile_options(netvis_tests PRIVATE /bigobj)
    endif()

    # Generate the tiny fixture models at build time (Python 3 stdlib only, no
    # pip) so `ctest` always has them, and run tests from the source root so the
    # relative "tests/fixtures/..." paths resolve regardless of the build dir.
    find_package(Python3 COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
      add_custom_command(TARGET netvis_tests PRE_BUILD
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_SOURCE_DIR}/tools/gen_fixtures.py
                ${CMAKE_SOURCE_DIR}/tests/fixtures
        COMMENT "Generating test fixtures"
        VERBATIM)
    endif()

    add_test(NAME netvis_tests COMMAND netvis_tests
             WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
  endif()
endif()

# =============================================================================
#  Doxygen API docs. Optional `docs` target:
#       cmake --build <build-dir> --target docs
#  Runs the checked-in Doxyfile from the source root and writes HTML into
#  build/doxygen/html (see Doxyfile OUTPUT_DIRECTORY). Gated on Doxygen being
#  found, so a machine without it configures and builds normally.
# =============================================================================
find_package(Doxygen QUIET)
if(DOXYGEN_FOUND)
  add_custom_target(docs
    COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_SOURCE_DIR}/build/doxygen
    COMMAND ${DOXYGEN_EXECUTABLE} ${CMAKE_SOURCE_DIR}/Doxyfile
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    COMMENT "Doxygen: generating HTML API docs into build/doxygen/html"
    VERBATIM)
endif()

# =============================================================================
#  Packaging (CPack): NSIS installer on Windows, .pkg on macOS, .zip on Linux.
#  CI runs `cpack -G <gen>` after the install; the resulting artifact is what
#  gets attached to a GitHub Release on a vX.Y.Z tag.
# =============================================================================
if(NETVIS_BUILD_APP)
  set(CPACK_PACKAGE_NAME "NetVis")
  set(CPACK_PACKAGE_VENDOR "Seamus Mullan")
  set(CPACK_PACKAGE_VERSION "${PROJECT_VERSION}")
  # NSIS derives its installer name/version from the split components; set them
  # explicitly so the packaged filename carries the full X.Y.Z (not just "0").
  set(CPACK_PACKAGE_VERSION_MAJOR "${PROJECT_VERSION_MAJOR}")
  set(CPACK_PACKAGE_VERSION_MINOR "${PROJECT_VERSION_MINOR}")
  set(CPACK_PACKAGE_VERSION_PATCH "${PROJECT_VERSION_PATCH}")
  set(CPACK_PACKAGE_DESCRIPTION_SUMMARY "Speed-first neural network model viewer")
  set(CPACK_PACKAGE_INSTALL_DIRECTORY "NetVis")
  # Monolithic (non-component) install: package everything from our install()
  # rules as one payload. Without this, component-aware generators (productbuild)
  # can stage an EMPTY payload when no components are declared — which produced a
  # ~1 KB macOS .pkg with no app inside.
  set(CPACK_MONOLITHIC_INSTALL ON)
  set(CPACK_PACKAGE_EXECUTABLES "netvis" "NetVis")
  # Per-arch, per-os artifact file name, e.g. NetVis-1.2.0-Linux-x86_64.
  set(CPACK_PACKAGE_FILE_NAME
      "NetVis-${PROJECT_VERSION}-${CMAKE_SYSTEM_NAME}-${CMAKE_SYSTEM_PROCESSOR}")
  # NOTE: do NOT set CPACK_RESOURCE_FILE_README to a .md — productbuild only
  # accepts .rtf/.rtfd/.html/.txt and errors on other extensions.

  # License-agreement page in the installers. NSIS + productbuild require a .txt
  # (or .rtf/.html) extension and error on a bare/`.md` name, so copy the repo
  # LICENSE to a build-dir LICENSE.txt at configure time and point CPack at that.
  configure_file(${CMAKE_SOURCE_DIR}/LICENSE
                 ${CMAKE_BINARY_DIR}/LICENSE.txt COPYONLY)
  set(CPACK_RESOURCE_FILE_LICENSE "${CMAKE_BINARY_DIR}/LICENSE.txt")

  if(WIN32)
    # NSIS: a standard Start-menu + uninstall installer. `makensis` must be on
    # PATH in CI (choco install nsis).
    set(CPACK_GENERATOR "NSIS")
    set(CPACK_NSIS_PACKAGE_NAME "NetVis")
    set(CPACK_NSIS_DISPLAY_NAME "NetVis")
    set(CPACK_NSIS_ENABLE_UNINSTALL_BEFORE_INSTALL ON)
    # ON: the installer offers to add bin/ to PATH, which is what lets an MCP
    # client resolve `netvis_mcp` by bare name after a normal install.
    #
    # ON draws the options page and records the choice in the uninstall registry
    # key. The two hooks below take over the edit itself (#149); the template's own
    # AddToPath is suppressed once they succeed and only runs as a fallback if the
    # helper script fails. The template reads PATH into an NSIS string, which
    # a standard makensis build caps at 1024 characters, so past that it aborts
    # with "Warning! PATH too long installer unable to modify PATH!". It also
    # skips the edit silently when `IfFileExists "<dir>\*.*"` or the
    # `GetFullPathName /SHORT` dedupe cannot see the install directory (the dedupe
    # when GetShortPathName fails outright), which is a suspected cause of the
    # "virtual drive" report -- an elevated installer may not see a subst or
    # mapped drive made in another logon session. packaging/windows/netvis-path.ps1
    # edits the registry directly and has none of these dependencies.
    set(CPACK_NSIS_MODIFY_PATH ON)
    # !include rather than an inline NSIS string: CPack round-trips these
    # variables through a generated CPackConfig.cmake, so an inlined snippet
    # would need every backslash, double quote and ${...} escaped twice over
    # before makensis ever saw it. A one-line !include of a real .nsh file needs
    # none of that, and keeps the NSIS readable as NSIS.
    #
    # Two escaping facts, both load-bearing, both verified rather than assumed:
    #   1. makensis' !include does NOT accept forward slashes on Windows, so
    #      ${CMAKE_SOURCE_DIR} (always forward-slashed, even on Windows) has to be
    #      converted. A forward-slashed absolute path fails with
    #      "!include: could not find" naming a file that plainly exists.
    #   2. The value survives one CMake round trip (CPack writes these into a
    #      generated CPackConfig.cmake as `set(VAR "<value>")` and re-reads it),
    #      so each backslash must be DOUBLED here to arrive single at makensis.
    # Hence REPLACE "/" -> "\\" (two characters) rather than file(TO_NATIVE_PATH).
    string(REPLACE "/" "\\\\" NETVIS_NSIS_DIR
           "${CMAKE_SOURCE_DIR}/packaging/windows")
    set(CPACK_NSIS_EXTRA_INSTALL_COMMANDS
        "  !include '${NETVIS_NSIS_DIR}\\\\nsis-add-to-path.nsh'")
    set(CPACK_NSIS_EXTRA_UNINSTALL_COMMANDS
        "  !include '${NETVIS_NSIS_DIR}\\\\nsis-remove-from-path.nsh'")
    # Installer + Add/Remove-Programs icon (the exe's own icon is embedded via the
    # .rc). MUI_ICON/UNICON must be a valid multi-size .ico.
    set(CPACK_NSIS_MUI_ICON "${CMAKE_SOURCE_DIR}/assets/netvis.ico")
    set(CPACK_NSIS_MUI_UNIICON "${CMAKE_SOURCE_DIR}/assets/netvis.ico")
    set(CPACK_NSIS_INSTALLED_ICON_NAME "bin\\\\netvis.exe")
    # Start-menu shortcut -> bin/netvis.exe
    set(CPACK_NSIS_CREATE_ICONS_EXTRA
        "CreateShortCut '$SMPROGRAMS\\\\NetVis\\\\NetVis.lnk' '$INSTDIR\\\\bin\\\\netvis.exe'")
    set(CPACK_NSIS_DELETE_ICONS_EXTRA
        "Delete '$SMPROGRAMS\\\\NetVis\\\\NetVis.lnk'")
  elseif(APPLE)
    # DragNDrop -> a .dmg containing NetVis.app (drag into /Applications). This is
    # the reliable macOS distribution format for a GUI .app: the productbuild
    # generator repeatedly produced a ~1 KB empty .pkg in CI (its pkgbuild payload
    # walk did not embed the bundle), whereas DragNDrop just images the staged
    # tree. The .app is installed to a relative "." so the DMG root holds it.
    set(CPACK_GENERATOR "DragNDrop")
    set(CPACK_PACKAGE_VENDOR "seamusmullan")
  else()
    # Linux: a portable .zip (spec-requested). TGZ also produced as a courtesy.
    set(CPACK_GENERATOR "ZIP")
  endif()

  include(CPack)
endif()
