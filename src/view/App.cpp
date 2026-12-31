// SPDX-License-Identifier: Apache-2.0
// view/App.cpp — application shell: window/GL/ImGui lifetime, main loop, menus,
// theme, recent files, async tensor inspect, and PNG export.
//
// DECISION (spec §8): App is the ONLY owner of the GLFW window, the JobSystem,
// and the ModelSession, and it is the sole driver of the once-per-frame
// session.update() (spec §4). Panels are free functions that read App's shared
// ViewState; App itself never draws graph/panel content, it just orchestrates.
#define IMGUI_DEFINE_MATH_OPERATORS
// LayoutEngine.h defines SizeFn, referenced by the frozen ModelSession.h (via
// App.h) but not included there; pre-include it so App.h compiles.
#include "engine/LayoutEngine.h"
#include "engine/TextMetrics.h"
#include "view/App.h"
#include "view/PanelHelpers.h"
#include "view/fonts/InterFont.h"

#include <algorithm>
#include <cfloat>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_opengl3.h"
// DockBuilder* (used once to seed the default panel layout) lives in the
// internal header. It is a stable-enough API in practice and only touched here.
#include "imgui_internal.h"

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>

// Raw GL entry points for the PNG export (glReadPixels/glViewport — GL 1.1 core,
// no extensions needed). Header location is platform-specific:
//  - Apple ships OpenGL under <OpenGL/gl.h>.
//  - Windows' <GL/gl.h> depends on WINGDIAPI/APIENTRY from <windows.h>, so that
//    must be included first.
//  - Other platforms just include <GL/gl.h>.
#if defined(__APPLE__)
#define GL_SILENCE_DEPRECATION
#include <OpenGL/gl.h>
#elif defined(_WIN32)
// <GL/gl.h> needs WINGDIAPI/APIENTRY from <windows.h>. Trim it (LEAN_AND_MEAN)
// and suppress the min/max macros so they don't collide with std::min/std::max.
// GLFW's header already defined APIENTRY; undef it so <windows.h> redefining it
// is not a C4005 macro-redefinition (which /WX turns into an error).
#ifdef APIENTRY
#undef APIENTRY
#endif
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <GL/gl.h>
#else
#include <GL/gl.h>
#endif

// stb_image_write is header-only; its implementation is compiled EXACTLY once,
// here (spec §8.7). Wrap it so its internal style does not trip -Werror. The
// pragmas are compiler-specific: GCC/Clang understand `#pragma GCC diagnostic`;
// MSVC would warn C4068 (unknown pragma) on those under /WX, so it uses
// `#pragma warning` instead (and C4996 sprintf is handled by the CRT define).
#if defined(_MSC_VER)
#pragma warning(push, 0)
#elif defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpedantic"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wtype-limits"
// macOS/clang flags stb's use of sprintf(3) as a deprecated-declaration error
// under -Werror; silence it just for this header (we do not call sprintf).
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"
#if defined(_MSC_VER)
#pragma warning(pop)
#elif defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

#include <nlohmann/json.hpp>

#include "engine/DiffLoader.h"
#include "engine/LayoutCache.h"
#include "engine/ScreenshotCli.h"  // #170: kScreenshotFrameDt (apply_capture_io_overrides)
#include "engine/ViewFile.h"       // #56/#170: the .netvis-view model
#include "engine/TensorDiff.h"  // #50: cross-model same-tensor lookup
#include "engine/plugin/declarative/Manifest.h"  // v0.6.0 #9: plugin discovery
#include "engine/plugin/Registry.h"               // v0.7.0 #11: reset_to_builtins
// GraphNav.h defines GraphNavState so ViewState's unique_ptr<GraphNavState>
// deleter sees the complete type at ~App(); DiffPanel.h for draw_diff_panel.
#include "engine/CostModel.h"  // complete type for ViewState's unique_ptr<CostReport>
#include "view/CostPanel.h"
#include "view/DiffPanel.h"
#include "view/GraphNav.h"
#include "view/PanelHelpers.h"  // #56: display_index_for_node (re-select on load)
#include "view/PlatformGestures.h"  // #158: macOS pinch + precise-scroll bridge (stub elsewhere)
#include "view/PluginsPanel.h"
#include "view/Onboarding.h"        // #105: empty state + Help menu
#include "view/PreferencesPanel.h"  // #102: the unified Settings window
#include "view/SessionStore.h"      // #103: tabs + camera persistence
#include "view/ViewFileApply.h"     // #170: complete ViewFileApplier for Tab::pending_view
#include "view/ViewHistory.h"       // #106: capture_view / apply_view
#include "view/ViewPrefs.h"         // #151: view_prefs.json + the preference set

namespace netvis {

namespace {

void drop_callback(GLFWwindow* window, int count, const char** paths) {
  if (count <= 0 || paths == nullptr) return;
  auto* app = static_cast<App*>(glfwGetWindowUserPointer(window));
  if (app != nullptr && paths[0] != nullptr) app->open_file(paths[0]);
}

void glfw_error_callback(int code, const char* description) {
  std::fprintf(stderr, "NetVis: GLFW error 0x%x: %s\n", code,
               description != nullptr ? description : "(no description)");
}

void apply_platform_override() {
  const char* want = std::getenv("NETVIS_PLATFORM");
  if (want == nullptr || *want == '\0') return;
  int platform = GLFW_ANY_PLATFORM;
  if (std::strcmp(want, "wayland") == 0) {
    platform = GLFW_PLATFORM_WAYLAND;
  } else if (std::strcmp(want, "x11") == 0) {
    platform = GLFW_PLATFORM_X11;
  } else {
    std::fprintf(stderr,
                 "NetVis: ignoring NETVIS_PLATFORM=%s (expected wayland or x11)\n",
                 want);
    return;
  }
  if (glfwPlatformSupported(platform) == GLFW_FALSE) {
    std::fprintf(stderr,
                 "NetVis: NETVIS_PLATFORM=%s is not compiled into this build; "
                 "using the default backend\n",
                 want);
    return;
  }
  glfwInitHint(GLFW_PLATFORM, platform);
}

// A font of the system, merged in after the built-in one for the characters it does not
// have. ImGui loads a character when it is first drawn, so this costs only the file read.
void merge_system_font(ImGuiIO& io, float size) {
  static const char* kCandidates[] = {
      "/System/Library/Fonts/SFNS.ttf",
      "C:\\Windows\\Fonts\\segoeui.ttf",
      "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
      "/usr/share/fonts/TTF/DejaVuSans.ttf",
      "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
  };
  ImFontConfig cfg;
  cfg.MergeMode = true;
  for (const char* path : kCandidates) {
    if (!std::ifstream(path, std::ios::binary)) continue;
    if (io.Fonts->AddFontFromFileTTF(path, size, &cfg) != nullptr) return;
  }
}

ImFont* load_ui_font(ImGuiIO& io, const unsigned char* ttf, int bytes, float size) {
  ImFontConfig cfg;
  cfg.FontDataOwnedByAtlas = false;  // it is a constant of the program
  ImFont* f = io.Fonts->AddFontFromMemoryTTF(const_cast<unsigned char*>(ttf), bytes, size, &cfg);
  if (f != nullptr) merge_system_font(io, size);
  return f;
}

}  // namespace

// --- Tab (#62) -------------------------------------------------------------
// A tab owns its JobSystem, its ModelSession (which takes the pool by ref), its
// ViewState, and its PendingDecode. Construction order: pool first, then session.
Tab::Tab()
    : jobs(std::make_unique<JobSystem>()),
      session(std::make_unique<ModelSession>(*jobs)),
      title("(empty)") {}

Tab::~Tab() {
  // Stop this tab's workers BEFORE session is destroyed: a still-running decode
  // job could touch session->file() after session is gone. shutdown() joins
  // every worker first. (session is declared after jobs, so it destructs first
  // anyway, but a running job could be mid-callback — shutdown closes that.)
  if (jobs) jobs->shutdown();
}

App::App() = default;

App::~App() {
  // DECISION (threading): stop all workers BEFORE any member is destroyed. Each
  // tab shuts its own pool down in ~Tab; do it here explicitly first so nothing
  // races teardown of shared state.
  for (auto& t : tabs_)
    if (t && t->jobs) t->jobs->shutdown();
  // diff_loader_ owns jobs on diff_jobs_; stop those workers before diff_loader_
  // (and its captured shared_ptr<const ir::Model>) is destroyed. Members destruct
  // in reverse declaration order (diff_loader_ then diff_jobs_), so shutting the
  // pool down here first closes the window on a still-running diff job.
  if (diff_jobs_) diff_jobs_->shutdown();
}

// Install the size function the layout workers call to measure each node's box. It runs
// off the main thread, so it uses the constant width table (engine/TextMetrics.h) and
// never ImGui's fonts, which change while the main thread draws.
void App::install_size_fn(Tab& tab) {
  tab.session->set_size_fn_factory([](const ir::Model& m, uint32_t graph,
                                      const CollapseTree& collapse,
                                      NodeContentOptions options) -> SizeFn {
    auto builder = std::make_shared<NodeContentBuilder>(m, graph, collapse, options);
    return [builder](const DisplayNode& dn) -> Vec2 {
      const NodeContent c = builder->build(dn);
      const auto small = [](std::string_view s) {
        return text_width(FontWeight::Regular, kNodeRowPx, s);
      };
      float w = text_width(FontWeight::SemiBold, kNodeTitlePx, c.title);
      if (dn.is_io()) w += kIoExtraPadX * 2.0f;  // its ends are round
      w = std::max(w, small(c.subtitle));
      for (const NodeRow& r : c.rows) {
        const float name = small(r.name);
        w = std::max(w, name + (name > 0.0f ? kNodeRowGap : 0.0f) + small(r.value));
      }
      return Vec2{w + 2.0f * kNodePadX, c.height()};
    };
  });
}

void App::sync_content_options() {
  const ViewState& vs = view();
  session().set_content_options(
      NodeContentOptions{vs.node_weights, vs.node_attributes, vs.node_names});
}

void App::toggle_node_content(bool ViewState::*field) {
  ViewState& vs = view();
  vs.*field = !(vs.*field);
  hold_view_for_relayout();
  save_prefs();
}

// The boxes are about to change size, which moves every node. Remember one the user
// is looking at, so the canvas can put it back where it was on screen.
void App::hold_view_for_relayout() {
  ViewState& vs = view();
  const LayoutResult* l = session().layout();
  if (l == nullptr || l->boxes.empty()) return;
  const NodeBox* best = nullptr;
  const ImVec2 mid = screen_to_world(
      vs.cam, ImVec2(0, 0), ImVec2(vs.canvas_size.x * 0.5f, vs.canvas_size.y * 0.5f));
  float best_d2 = FLT_MAX;
  for (const NodeBox& b : l->boxes) {
    if (static_cast<int32_t>(b.display_id) == vs.selected_display) {
      best = &b;
      break;
    }
    const float dx = b.pos.x + b.size.x * 0.5f - mid.x;
    const float dy = b.pos.y + b.size.y * 0.5f - mid.y;
    if (dx * dx + dy * dy < best_d2) {
      best_d2 = dx * dx + dy * dy;
      best = &b;
    }
  }
  vs.held_display = static_cast<int32_t>(best->display_id);
  vs.held_from = l;
  vs.held_screen =
      world_to_screen(vs.cam, ImVec2(0, 0),
                      ImVec2(best->pos.x + best->size.x * 0.5f, best->pos.y));
}

// ---------------------------------------------------------------------------
// Initialization
// ---------------------------------------------------------------------------
bool App::init(const std::string& initial_path) {
  return init_with(initial_path, InitConfig{});
}

// The body of init(), parameterised for #170's headless capture. With a default
// InitConfig every branch below is off and this is exactly the old init().
bool App::init_with(const std::string& initial_path, const InitConfig& cfg) {
  if (cfg.hidden) {
    // A capture must neither chdir into the macOS bundle's Contents/Resources (the
    // CLI paths are made absolute before this runs, but a second defence costs
    // nothing) nor create a menu bar / Dock presence it does not need.
    glfwInitHint(GLFW_COCOA_CHDIR_RESOURCES, GLFW_FALSE);
    glfwInitHint(GLFW_COCOA_MENUBAR, GLFW_FALSE);
  }
  glfwSetErrorCallback(glfw_error_callback);
  apply_platform_override();
  if (!glfwInit()) return false;

  // OpenGL 3.3 core + forward-compat (matches ImGui_ImplOpenGL3 "#version 330").
  glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
  glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
  glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
  glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GLFW_TRUE);
  // Wayland has no window-icon API: compositors look the icon (and taskbar
  // grouping) up from the .desktop file whose name matches the app_id. The X11
  // WM_CLASS plays the same role there. Both are ignored on other platforms.
  glfwWindowHintString(GLFW_WAYLAND_APP_ID, "netvis");
  glfwWindowHintString(GLFW_X11_CLASS_NAME, "netvis");
  glfwWindowHintString(GLFW_X11_INSTANCE_NAME, "netvis");

  if (cfg.hidden) {
    // Invisible and never focused: no window flashes up, and nothing can steal
    // input. The window only exists to own a GL context; its size is irrelevant
    // because a capture renders into an FBO at the requested size (see
    // apply_capture_io_overrides), so a small fixed one also avoids allocating a
    // Retina-sized default framebuffer for a large --size.
    glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
    glfwWindowHint(GLFW_FOCUSED, GLFW_FALSE);
    glfwWindowHint(GLFW_FOCUS_ON_SHOW, GLFW_FALSE);
  }

  window_ = cfg.hidden ? glfwCreateWindow(640, 480, "NetVis (capture)", nullptr, nullptr)
                       : glfwCreateWindow(1600, 1000, "NetVis", nullptr, nullptr);
  if (window_ == nullptr) {
    glfwTerminate();
    return false;
  }
  glfwMakeContextCurrent(window_);
  // VSync: cap to display refresh, no busy spinning. A capture never swaps (it
  // renders into an FBO), and a hidden window must not wait on a vblank.
  glfwSwapInterval(cfg.hidden ? 0 : 1);

  IMGUI_CHECKVERSION();
  ImGui::CreateContext();
  ImGuiIO& io = ImGui::GetIO();
  if (cfg.hermetic) io.IniFilename = nullptr;        // read no imgui.ini, write none
  io.ConfigFlags |= ImGuiConfigFlags_DockingEnable;  // dockable panels (spec §8).
  // #104: keyboard navigation. Without this flag ImGui never focuses a widget
  // from the keyboard, so the panels are reachable only by mouse and the nav
  // cursor (focus ring) never draws. Enabled here rather than per panel: it is a
  // context-wide flag and a panel that opts out would be a hole in the promise.
  io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;

  ImGui_ImplGlfw_InitForOpenGL(window_, true);
  const bool gl_ok = ImGui_ImplOpenGL3_Init("#version 330");
  if (cfg.hidden && !gl_ok) {
    // Headless failure path: report it to the caller instead of rendering into a
    // backend that never initialised.
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
    glfwDestroyWindow(window_);
    window_ = nullptr;
    glfwTerminate();
    return false;
  }
  // #158: macOS trackpad pinch and precise-scroll detection (no-ops elsewhere).
  // The monitor never swallows an event, so GLFW and ImGui see exactly what they
  // saw before.
  platform_gestures_install(window_);

  // Two weights of the built-in font. ImGui renders each at the size and pixel density
  // it is drawn at, so text stays sharp on a high-density screen and at any zoom.
  fonts_.body = load_ui_font(io, kInterRegularTtf, kInterRegularTtfSize, 16.0f);
  fonts_.bold = load_ui_font(io, kInterSemiBoldTtf, kInterSemiBoldTtfSize, 16.0f);
  if (fonts_.body == nullptr) fonts_.body = io.Fonts->AddFontDefault();
  if (fonts_.bold == nullptr) fonts_.bold = fonts_.body;
  panel_detail::set_heading_font(fonts_.bold);

  // #62: start with a single empty tab FIRST — session()/view() resolve to the
  // active tab, and load_prefs/reload_plugins/apply_theme below all use them, so
  // the tab must exist before they run. Each tab owns its own JobSystem +
  // ModelSession (see Tab). install_size_fn wires the font-metric measurer.
  tabs_.clear();
  tabs_.push_back(std::make_unique<Tab>());
  active_tab_ = 0;
  install_size_fn(*tabs_.back());

  // Load persisted view prefs BEFORE applying the theme so a saved theme choice
  // and the heatmap gradient take effect on startup. Writes into the active
  // tab's ViewState via view(). A hermetic capture keeps the shipped defaults.
  if (!cfg.hermetic) load_prefs();

  // v0.6.0 (#9) / v0.7.0 (#11): discover plugins under the trust gate. Declarative
  // plugins load freely (safe by construction); WASM plugins (#10) register only when
  // explicitly enabled (persisted in view_prefs "plugins", loaded above). A hermetic
  // capture runs the built-in handlers only: an installed plugin must not change a
  // picture of the same file.
  if (cfg.hermetic) plugin::Registry::instance().reset_to_builtins();
  else reload_plugins();

  apply_theme(view().dark_theme);

  // Route OS file drops to open_file() via the window user pointer.
  glfwSetWindowUserPointer(window_, this);
  glfwSetDropCallback(window_, drop_callback);

  // Comparison-model diff pipeline runs on its OWN JobSystem so its generation
  // counter never cross-cancels a tab's in-flight parse/layout/shape jobs
  // (see App.h / DiffLoader.h).
  diff_jobs_ = std::make_unique<JobSystem>();
  diff_loader_ = std::make_unique<DiffLoader>(*diff_jobs_);

  if (cfg.hermetic) return true;  // no recent.json, no session restore, no CLI open

  load_recent();

  if (!initial_path.empty()) {
    // An explicit CLI path WINS over the remembered session: the user named a
    // file, and burying it under five restored tabs would ignore what they
    // asked for.
    open_file(initial_path);
  } else if (view().restore_session) {
    // #103: opt-in, so this is reached only when the pref was persisted on.
    const size_t skipped = restore_last_session();
    if (skipped > 0) {
      add_toast(std::to_string(skipped) +
                    " remembered file(s) could not be reopened",
                false);
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// Main loop
// ---------------------------------------------------------------------------
int App::run() {
  while (!glfwWindowShouldClose(window_)) {
    glfwPollEvents();
    // #158: take the pinch every frame, even when no canvas draws, so a pinch
    // made over the tensor table can never be applied to a graph later.
    frame_pinch_log_ = platform_take_pinch_log();
    // Drain EVERY tab's completions, not just the active one (#62): a background
    // tab's parse/layout/shape jobs must still land so switching to it shows a
    // finished model rather than a frozen loading state.
    for (auto& t : tabs_) t->session->update();
    if (diff_loader_) diff_loader_->update();  // drain diff completions after.
    poll_file_dialog();  // the chooser answers on its own thread; act on it here
    step_pending_views();  // #170: continue a Load View State that waited on a layout
    frame();

    // Render the assembled draw data to the default framebuffer.
    ImGui::Render();
    int fb_w = 0, fb_h = 0;
    glfwGetFramebufferSize(window_, &fb_w, &fb_h);
    glViewport(0, 0, fb_w, fb_h);
    const ImVec4 bg = ImGui::GetStyle().Colors[ImGuiCol_WindowBg];
    glClearColor(bg.x, bg.y, bg.z, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
    glfwSwapBuffers(window_);
  }

  // #103: capture the workspace BEFORE teardown, while the tabs and their
  // cameras still exist. A no-op unless the pref is on.
  save_session_now();

  shutdown_window();
  return 0;
}

// Orderly teardown: backends, context, window, GLFW. The tail of run(), split out
// so a headless capture (App::run_screenshot) can tear down the same way. The
// gesture monitor goes first so its block can never run against a window that is
// being destroyed.
void App::shutdown_window() {
  platform_gestures_uninstall();
  ImGui_ImplOpenGL3_Shutdown();
  ImGui_ImplGlfw_Shutdown();
  ImGui::DestroyContext();
  glfwDestroyWindow(window_);
  window_ = nullptr;
  glfwTerminate();
}

namespace {

constexpr float kTabStripPadY = 3.0f;

struct TabStrip {
  float y = 0.0f;  ///< Top edge of the strip, in screen pixels.
  float h = 0.0f;  ///< Strip height; 0 hides the bar.
};
TabStrip tab_strip;

}  // namespace

// #62: the row of open-model tabs, drawn just under the menu bar. Uses an ImGui
// tab bar with a close button per tab and a trailing "+" to open a new empty
// tab. Switching is instant (each tab holds its fully-loaded session). Hidden
// entirely when there is a single still-empty tab so the startup UI is clean
// (App::frame() then reserves no strip).
void App::draw_tab_bar() {
  if (tab_strip.h <= 0.0f) return;

  // The tab bar needs a window of its own: begun outside any window, ImGui puts
  // it in the implicit fallback "Debug##Default" window, a 400x400 panel that
  // floated over the graph canvas. Pin a no-decoration window to the reserved
  // strip instead, as StatusBar.cpp does for the bottom bar.
  ImGuiViewport* vp = ImGui::GetMainViewport();
  ImGui::SetNextWindowPos(ImVec2(vp->WorkPos.x, tab_strip.y), ImGuiCond_Always);
  ImGui::SetNextWindowSize(ImVec2(vp->WorkSize.x, tab_strip.h), ImGuiCond_Always);
  ImGui::SetNextWindowViewport(vp->ID);
  const ImGuiWindowFlags strip_flags =
      ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
      ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoDocking |
      ImGuiWindowFlags_NoBringToFrontOnFocus | ImGuiWindowFlags_NoScrollbar |
      ImGuiWindowFlags_NoScrollWithMouse;
  // Same WindowMinSize relaxation as the status bar, so the strip keeps its
  // exact height. Popped straight after Begin so the tab-list popup keeps the
  // normal window padding.
  ImGui::PushStyleVar(ImGuiStyleVar_WindowMinSize, ImVec2(0.0f, 0.0f));
  ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(8.0f, kTabStripPadY));
  // Part of the window's frame, not a panel: no border and the menu bar's colour.
  ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
  ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 0.0f);
  ImGui::PushStyleColor(ImGuiCol_WindowBg, ImGui::GetStyleColorVec4(ImGuiCol_MenuBarBg));
  const bool strip_open = ImGui::Begin("##model_tab_strip", nullptr, strip_flags);
  ImGui::PopStyleColor();
  ImGui::PopStyleVar(4);

  const ImGuiTabBarFlags flags = ImGuiTabBarFlags_AutoSelectNewTabs |
                                 ImGuiTabBarFlags_DrawSelectedOverline |
                                 ImGuiTabBarFlags_Reorderable |
                                 ImGuiTabBarFlags_FittingPolicyScroll |
                                 (tabs_.size() > 5 ? ImGuiTabBarFlags_TabListPopupButton : 0);
  if (strip_open && ImGui::BeginTabBar("##model_tabs", flags)) {
    size_t to_close = tabs_.size();  // sentinel: nothing to close
    for (size_t i = 0; i < tabs_.size(); ++i) {
      ImGui::PushID(static_cast<int>(i));
      bool open = true;
      // Label carries the title + a stable id so identical basenames don't merge.
      std::string label = tabs_[i]->title + "###tab" + std::to_string(i);
      // SetSelected only when a programmatic switch (command palette / new_tab)
      // has moved active_tab_ ahead of ImGui's own selection — force it that ONE
      // frame, then let ImGui own selection so user clicks are not fought.
      ImGuiTabItemFlags item_flags =
          (i == active_tab_ && want_tab_sync_) ? ImGuiTabItemFlags_SetSelected : 0;
      if (ImGui::BeginTabItem(label.c_str(), &open, item_flags)) {
        // A tab becomes active when its item is the selected one this frame.
        active_tab_ = i;
        ImGui::EndTabItem();
      }
      if (!open) to_close = i;  // user clicked the tab's close (x)
      ImGui::PopID();
    }
    // "+" trailing button opens a fresh empty tab.
    if (ImGui::TabItemButton("+", ImGuiTabItemFlags_Trailing |
                                      ImGuiTabItemFlags_NoTooltip)) {
      new_tab();
    }
    ImGui::EndTabBar();
    // Apply a close AFTER the loop so we never mutate tabs_ mid-iteration.
    if (to_close < tabs_.size()) close_tab(to_close);
  }
  ImGui::End();
  // One-frame programmatic-selection sync consumed; user clicks own it now.
  want_tab_sync_ = false;
}

void App::frame() {
  ImGui_ImplOpenGL3_NewFrame();
  ImGui_ImplGlfw_NewFrame();
  // #170: AFTER the GLFW backend has written its own display size, scale, delta
  // time and mouse position, so the capture's values are the ones NewFrame reads.
  if (capture_.active) apply_capture_io_overrides();
  ImGui::NewFrame();
  if (canvas_only()) {  // #170 --canvas-only: just the graph, no chrome
    frame_canvas_only();
    return;
  }

  // Reserve the bottom strip for the status bar BEFORE the dockspace runs.
  // DockSpaceOverViewport claims the ENTIRE work area, and a docked panel then
  // paints over anything drawn into that region later in the frame — which is
  // why the bar was invisible rather than merely misplaced. ImGui recomputes
  // WorkPos/WorkSize from scratch every NewFrame, so this does not accumulate.
  ImGuiViewport* main_vp = ImGui::GetMainViewport();
  main_vp->WorkSize.y -= status_bar_height();

  // Likewise reserve the strip for the model tabs (#62) at the top of the work
  // area, which already starts below the menu bar. The visibility test is made
  // here, not in draw_tab_bar(), so the reserved strip and the drawn bar agree.
  const bool single_empty = tabs_.size() == 1 &&
                            session().stage() == LoadStage::Empty &&
                            session().path().empty();
  tab_strip = TabStrip{};
  if (!single_empty) {
    tab_strip.y = main_vp->WorkPos.y;
    tab_strip.h = ImGui::GetFrameHeight() + 2.0f * kTabStripPadY;
    main_vp->WorkPos.y += tab_strip.h;
    main_vp->WorkSize.y -= tab_strip.h;
  }

  // A full-viewport dockspace so every panel is dockable (spec §8). We capture
  // its id so we can seed a sensible default arrangement on first run.
  ImGuiID dock_id = ImGui::DockSpaceOverViewport(0, main_vp);

  // One-time default layout (spec §8): graph canvas in the center, properties on
  // the right, weight inspector docked below properties (bottom-right), tensor
  // table shares the center for graph-less files. Only built once — afterwards
  // ImGui persists whatever the user rearranges.
  // File-local one-shot (avoids touching the frozen App.h contract for a member).
  static bool dock_layout_built = false;
  if (!dock_layout_built) {
    dock_layout_built = true;
    ImGui::DockBuilderRemoveNode(dock_id);
    ImGui::DockBuilderAddNode(dock_id, ImGuiDockNodeFlags_DockSpace);
    ImGui::DockBuilderSetNodeSize(dock_id, ImGui::GetMainViewport()->Size);

    ImGuiID center = dock_id;
    ImGuiID right = ImGui::DockBuilderSplitNode(center, ImGuiDir_Right, 0.28f,
                                                nullptr, &center);
    ImGuiID right_bottom = ImGui::DockBuilderSplitNode(
        right, ImGuiDir_Down, 0.45f, nullptr, &right);

    // #105: the empty state shares the centre node with the graph/table, so a
    // first-run user meets it where the content will appear.
    ImGui::DockBuilderDockWindow("Welcome", center);
    ImGui::DockBuilderDockWindow("Graph", center);
    ImGui::DockBuilderDockWindow("Tensors", center);
    ImGui::DockBuilderDockWindow("Properties", right);
    ImGui::DockBuilderDockWindow("Analyzer", right);  // a tab behind Properties
    ImGui::DockBuilderDockWindow("Weight Inspector", right_bottom);
    ImGui::DockBuilderFinish(dock_id);
  }

  // --- Menu bar -------------------------------------------------------------
  ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
  const bool menu_bar = ImGui::BeginMainMenuBar();
  ImGui::PopStyleVar();
  if (menu_bar) {
    if (ImGui::BeginMenu("File")) {
      if (ImGui::MenuItem("Open...", "Ctrl+O")) open_file_dialog();
      if (ImGui::BeginMenu("Recent", !recent_.empty())) {
        for (const std::string& r : recent_) {
          if (ImGui::MenuItem(r.c_str())) open_file(r);
        }
        ImGui::EndMenu();
      }
      ImGui::Separator();
      if (ImGui::MenuItem("Export View PNG...")) export_view_dialog();
      if (ImGui::MenuItem("Export View SVG...")) export_view_svg_dialog();  // #55
      // #56 (v0.8.2): shareable view-state file (camera + filters + selection).
      if (ImGui::MenuItem("Save View State...")) save_view_state_dialog();
      if (ImGui::MenuItem("Load View State...")) load_view_state_dialog();
      ImGui::Separator();
      if (ImGui::MenuItem("Exit")) glfwSetWindowShouldClose(window_, GLFW_TRUE);
      ImGui::EndMenu();
    }
    if (ImGui::BeginMenu("View")) {
      if (ImGui::MenuItem("Dark theme", nullptr, view().dark_theme)) {
        view().dark_theme = !view().dark_theme;
        apply_theme(view().dark_theme);
        save_prefs();
      }
      if (ImGui::MenuItem("Light theme", nullptr, !view().dark_theme)) {
        view().dark_theme = false;
        apply_theme(false);
        save_prefs();
      }
      ImGui::Separator();
      // What node boxes show. The keys are Netron's.
      if (ImGui::MenuItem("Attributes", "Ctrl+D", view().node_attributes))
        toggle_node_content(&ViewState::node_attributes);
      if (ImGui::MenuItem("Weights", "Ctrl+I", view().node_weights))
        toggle_node_content(&ViewState::node_weights);
      if (ImGui::MenuItem("Names", "Ctrl+U", view().node_names))
        toggle_node_content(&ViewState::node_names);
      ImGui::Separator();
      if (ImGui::MenuItem("Minimap", nullptr, &view().show_minimap)) save_prefs();
      // Layout-readability toggle (v0.2.0 Feature 2): hide constant/initializer
      // input edges + source boxes; consumers get a "+N" badge instead.
      ImGui::MenuItem("Hide constant edges", nullptr, &view().hide_const_edges);
      // #20 depth ruler + #18 edge tooltips (v0.8.1). Both persisted.
      if (ImGui::MenuItem("Layer bands (depth ruler)", nullptr,
                          &view().show_layer_bands))
        save_prefs();
      if (ImGui::MenuItem("Edge shape tooltips", nullptr, &view().edge_tooltips))
        save_prefs();
      // #22 (v0.9.0): edge routing style.
      if (ImGui::BeginMenu("Edge routing")) {
        int& er = view().edge_routing;
        if (ImGui::MenuItem("Bezier", nullptr, er == 0)) { er = 0; save_prefs(); }
        if (ImGui::MenuItem("Orthogonal", nullptr, er == 1)) { er = 1; save_prefs(); }
        if (ImGui::MenuItem("Straight", nullptr, er == 2)) { er = 2; save_prefs(); }
        ImGui::EndMenu();
      }
      // #158: what a plain scroll does. Persisted, shared by every tab (#151).
      if (ImGui::BeginMenu("Scroll wheel")) {
        WheelMode& wm = view().wheel_mode;
        if (ImGui::MenuItem("Pan (Netron)", nullptr, wm == WheelMode::Pan)) {
          wm = WheelMode::Pan;
          save_prefs();
        }
        if (ImGui::MenuItem("Zoom", nullptr, wm == WheelMode::Zoom)) {
          wm = WheelMode::Zoom;
          save_prefs();
        }
        ImGui::EndMenu();
      }
      ImGui::Separator();
      // #13/#16 (v0.8.1): op-type legend + saved-view bookmarks panels. Held in
      // the per-tab GraphNavState; ensure it exists so the toggle has a target.
      if (view().nav) {
        ImGui::MenuItem("Op legend", nullptr, &view().nav->show_legend);
        ImGui::MenuItem("Bookmarks", nullptr, &view().nav->show_bookmarks);
      }
      // #53 (v0.8.2): persistent search-results panel (all hits, click to fly).
      ImGui::MenuItem("Search results", nullptr, &view().show_search_results);
      // #14 (v0.9.0): critical-path highlight (heaviest FLOP chain).
      ImGui::MenuItem("Critical path", nullptr, &view().show_critical_path);
      ImGui::Separator();
      // #21 (v0.8.1): global collapse/expand of all repeated-block groups.
      if (ImGui::MenuItem("Collapse all blocks", "C"))
        session().collapse_all();
      if (ImGui::MenuItem("Expand all blocks", "E"))
        session().expand_all();
      ImGui::Separator();
      // #158: the zoom commands Netron has in its View menu, plus Fit (which it
      // lacks). The shortcut strings are display-only; handle_shortcuts owns the
      // keys. Each sets a request the canvas consumes next frame, because only
      // the canvas knows where the centre of the view is.
      {
        const bool has_graph = session().has_graph();
        if (ImGui::MenuItem("Zoom in", "Shift+Up", false, has_graph))
          view().request_zoom_steps += 1;
        if (ImGui::MenuItem("Zoom out", "Shift+Down", false, has_graph))
          view().request_zoom_steps -= 1;
        if (ImGui::MenuItem("Actual size", "Shift+Backspace", false, has_graph))
          view().request_actual_size = true;
        if (ImGui::MenuItem("Fit to window", "F", false, has_graph))
          view().request_fit = true;
      }
      ImGui::Separator();
      // Graph navigation controls (v0.2.0): highlight/focus + category filter.
      if (ImGui::BeginMenu("Navigation")) {
        draw_nav_controls(*this);
        ImGui::EndMenu();
      }
      // Model diff panel visibility (v0.2.0).
      ImGui::MenuItem("Model diff panel", nullptr, &view().diff_panel_open);
      // Plugins management panel (v0.6.0 #11).
      ImGui::MenuItem("Plugins", nullptr, &view().show_plugins);
      ImGui::Separator();
      // #102: the Preferences window gathers every persisted setting. The menu
      // items above deliberately STAY — this is additive, and removing them
      // would break the muscle memory of everyone using the app today.
      ImGui::MenuItem("Preferences...", nullptr, &view().show_preferences);
      ImGui::EndMenu();
    }
    // #105: a Help menu, which the app did not have at all.
    if (ImGui::BeginMenu("Help")) {
      draw_help_menu(*this);
      ImGui::EndMenu();
    }
    ImGui::EndMainMenuBar();
  }

  // --- Model tabs (#62) -----------------------------------------------------
  draw_tab_bar();

  // --- Content --------------------------------------------------------------
  // With a compute graph, the canvas owns the center; otherwise (GGUF / weight-
  // only files) we present the flat tensor table instead (spec §8.6).
  if (session().has_graph()) {
    sync_content_options();
    // Refresh nav adjacency + display-space masks BEFORE the canvas reads them
    // (cheap no-op unless the nav cache key changed).
    ensure_nav(*this);
    // Rebuild the cost report if stale BEFORE the canvas reads cost tints (cheap
    // no-op unless generation/graph/collapse changed).
    ensure_cost(*this);
    draw_graph_canvas(*this);
  } else if (session().model() != nullptr && !session().has_graph()) {
    ensure_cost(*this);  // table-mode report (dtype/quant totals) for Properties
    draw_tensor_table(*this);
  }

  // Panels + overlays are always present (they self-hide when empty).
  draw_diff_panel(*this);
  draw_plugins_panel(*this);
  // #13/#16 (v0.8.1): op legend + bookmarks panels (self-hide via their toggles).
  draw_legend_panel(*this);
  draw_bookmarks_panel(*this);
  draw_properties_panel(*this);
  draw_analyzer_panel(*this);
  draw_weight_inspector(*this);
  draw_search_bar(*this);
  draw_search_results_panel(*this);  // #53: persistent results panel (self-hides)
  draw_status_bar(*this);
  draw_toasts(*this);
  // v0.9.4: all three self-guard (Preferences and Shortcuts on their ViewState
  // toggles, the empty state on there being no model), so they are unconditional
  // here exactly like the panels above.
  draw_preferences_panel(*this);   // #102
  draw_empty_state(*this);         // #105
  draw_shortcuts_window(*this);    // #105
  draw_about_window(*this);        // self-guards on ViewState::show_about
  draw_command_palette(*this);   // #59: Ctrl+P fuzzy action palette (drawn on top)

  handle_shortcuts();

  // #106: record AFTER input and panels have run, so this frame's edits are what
  // gets captured. Cheap when nothing changed — ViewHistory drops a snapshot
  // identical to the current entry, which is the common case at 120 fps.
  record_view_history();

  // Age out toasts using the frame delta (spec §8.7).
  const float dt = ImGui::GetIO().DeltaTime;
  for (Toast& t : toasts_) t.ttl -= dt;
  toasts_.erase(std::remove_if(toasts_.begin(), toasts_.end(),
                               [](const Toast& t) { return t.ttl <= 0.0f; }),
                toasts_.end());
}

// ---------------------------------------------------------------------------
// Shortcuts
// ---------------------------------------------------------------------------
void App::handle_shortcuts() {
  ImGuiIO& io = ImGui::GetIO();
  // Never steal keys while the user is typing (e.g. in the search box).
  const bool typing = io.WantTextInput;

  if (io.KeyCtrl && ImGui::IsKeyPressed(ImGuiKey_F, false)) {
    view().search_open = !view().search_open;
  }
  // #59: Ctrl+P opens (toggles) the command palette. Allowed even while typing so
  // it can be summoned from any focused field; the palette grabs focus itself.
  if (io.KeyCtrl && ImGui::IsKeyPressed(ImGuiKey_P, false)) {
    command_palette_open_ = !command_palette_open_;
  }
  // Ctrl+O opens a model (mirrors the File menu; a common muscle-memory chord).
  if (io.KeyCtrl && ImGui::IsKeyPressed(ImGuiKey_O, false)) {
    open_file_dialog();
  }
  if (!typing && io.KeyCtrl && !io.KeyShift && !io.KeyAlt) {
    if (ImGui::IsKeyPressed(ImGuiKey_D, false)) toggle_node_content(&ViewState::node_attributes);
    if (ImGui::IsKeyPressed(ImGuiKey_I, false)) toggle_node_content(&ViewState::node_weights);
    if (ImGui::IsKeyPressed(ImGuiKey_U, false)) toggle_node_content(&ViewState::node_names);
  }
  if (!typing && !io.KeyCtrl && ImGui::IsKeyPressed(ImGuiKey_F, false)) {
    view().request_fit = true;  // 'F' fits the whole graph next frame.
  }
  if (!typing && ImGui::IsKeyPressed(ImGuiKey_Home, false)) {
    view().request_home = true;  // back to the opening view
  }
  // #158 keyboard zoom/pan. These only set requests on the view; the canvas
  // applies them next frame about its own centre. The arrow-based keys yield to
  // the search overlay and the palette, which already use Up/Down to step their
  // result lists (SearchBar.cpp, CommandPalette.cpp), and to Alt, whose
  // Left/Right is the focus history above. Every one of them is skipped while
  // typing, like every other single-key binding here.
  {
    const bool graph_keys = !typing && session().has_graph();
    const bool arrows_free = graph_keys && !view().search_open &&
                             !command_palette_open_ && !io.KeyAlt;
    ViewState& v = view();
    // Shift+Up / Shift+Down zoom, Shift+Backspace is actual size (Netron's keys).
    if (arrows_free && io.KeyShift && !io.KeyCtrl && !io.KeySuper) {
      if (ImGui::IsKeyPressed(ImGuiKey_UpArrow, true)) v.request_zoom_steps += 1;
      if (ImGui::IsKeyPressed(ImGuiKey_DownArrow, true)) v.request_zoom_steps -= 1;
      if (ImGui::IsKeyPressed(ImGuiKey_Backspace, false)) v.request_actual_size = true;
    }
    // Ctrl (Command on macOS: ImGui swaps the two) with =, - and 0, plus the
    // keypad. No existing binding uses these keys.
    if (graph_keys && io.KeyCtrl && !io.KeyAlt) {
      if (ImGui::IsKeyPressed(ImGuiKey_Equal, true) ||
          ImGui::IsKeyPressed(ImGuiKey_KeypadAdd, true))
        v.request_zoom_steps += 1;
      if (ImGui::IsKeyPressed(ImGuiKey_Minus, true) ||
          ImGui::IsKeyPressed(ImGuiKey_KeypadSubtract, true))
        v.request_zoom_steps -= 1;
      if (ImGui::IsKeyPressed(ImGuiKey_0, false) ||
          ImGui::IsKeyPressed(ImGuiKey_Keypad0, false))
        v.request_actual_size = true;
    }
    // Plain arrows pan, 40 px per press or key repeat. No other modifier.
    if (arrows_free && !io.KeyShift && !io.KeyCtrl && !io.KeySuper) {
      const PanDelta a = arrow_pan(ImGui::IsKeyPressed(ImGuiKey_UpArrow, true),
                                   ImGui::IsKeyPressed(ImGuiKey_DownArrow, true),
                                   ImGui::IsKeyPressed(ImGuiKey_LeftArrow, true),
                                   ImGui::IsKeyPressed(ImGuiKey_RightArrow, true));
      v.request_pan_x += a.dx;
      v.request_pan_y += a.dy;
    }
  }
  // #17 focus history: Alt+Left / Alt+Right step back/forward through visited
  // nodes (browser-style). Guarded so they no-op at the ends of the history.
  if (!typing && io.KeyAlt && ImGui::IsKeyPressed(ImGuiKey_LeftArrow, false)) {
    nav_focus_back(*this);
  }
  if (!typing && io.KeyAlt && ImGui::IsKeyPressed(ImGuiKey_RightArrow, false)) {
    nav_focus_forward(*this);
  }
  // Backspace leaves a subgraph (Netron's key). Shift+Backspace is actual size.
  if (!typing && !io.KeyShift && !io.KeyCtrl && !io.KeyAlt &&
      ImGui::IsKeyPressed(ImGuiKey_Backspace, false)) {
    leave_subgraph();
  }
  // #21 collapse/expand all repeated-block groups (no modifier; canvas focus).
  if (!typing && !io.KeyCtrl && !io.KeyAlt &&
      ImGui::IsKeyPressed(ImGuiKey_C, false)) {
    session().collapse_all();
  }
  if (!typing && !io.KeyCtrl && !io.KeyAlt &&
      ImGui::IsKeyPressed(ImGuiKey_E, false)) {
    session().expand_all();
  }
  // #106: undo/redo. Gated on `typing` because Ctrl+Z inside a text field means
  // "undo my typing" to every user alive, and stealing it to rewind the graph
  // would be actively hostile. Ctrl+Y and Ctrl+Shift+Z are both accepted — the
  // former is the Windows convention, the latter the macOS/Linux one, and a user
  // should not have to learn which this app picked.
  if (!typing && io.KeyCtrl && !io.KeyShift &&
      ImGui::IsKeyPressed(ImGuiKey_Z, false)) {
    undo_view();
  }
  if (!typing && io.KeyCtrl &&
      (ImGui::IsKeyPressed(ImGuiKey_Y, false) ||
       (io.KeyShift && ImGui::IsKeyPressed(ImGuiKey_Z, false)))) {
    redo_view();
  }

  if (ImGui::IsKeyPressed(ImGuiKey_Escape, false)) {
    view().search_open = false;
    command_palette_open_ = false;
    // Escape also closes the utility windows, matching every other overlay.
    view().show_preferences = false;
    view().show_shortcuts = false;
    view().show_about = false;
  }
}

// ---------------------------------------------------------------------------
// File open / recent / inspect
// ---------------------------------------------------------------------------
void App::open_file_dialog() {
  start_file_dialog(DialogKind::OpenModel, FileDialog::Mode::Open, "Open model",
                    "", openable_patterns(), kOpenFilterDescription);
}

// Opens the system chooser and records what to do with the answer. The chooser
// itself is a child process polled from the main loop, so the app keeps drawing
// while it is up.
void App::start_file_dialog(DialogKind kind, FileDialog::Mode mode,
                            const std::string& title,
                            const std::string& default_path,
                            const std::vector<std::string>& patterns,
                            const std::string& description) {
  if (dialog_kind_ != DialogKind::None) return;  // one chooser at a time
  if (!file_dialog_available()) {
    add_toast("No file chooser found - install zenity or kdialog", true);
    return;
  }
  dialog_ = FileDialog(mode, title, default_path, patterns, description);
  if (!dialog_.in_flight()) return;
  dialog_kind_ = kind;
}

void App::poll_file_dialog() {
  if (dialog_kind_ == DialogKind::None) return;
  std::string path;
  if (!dialog_.poll(&path)) return;
  const DialogKind kind = dialog_kind_;
  dialog_kind_ = DialogKind::None;
  if (path.empty()) return;  // cancelled
  switch (kind) {
    case DialogKind::OpenModel: open_file(path); break;
    case DialogKind::ExportPng: export_view_png(path); break;
    case DialogKind::ExportSvg: export_view_svg(path); break;
    case DialogKind::SaveViewState: save_view_state(path); break;
    case DialogKind::LoadViewState: load_view_state(path); break;
    case DialogKind::None: break;
  }
}

void App::open_file(const std::string& picked) {
  if (picked.empty()) return;
  // A bundle can reach here as "M.mlpackage/" (macOS chooser, or a shell's tab
  // completion on the command line) or as "M.mlpackage" (drag-and-drop). Use one
  // spelling so the tab title is the bundle's name and the Recent list does not
  // hold the same model twice.
  const std::string path = detail::strip_trailing_separators(picked);
  // #62: reuse the active tab if it is still empty (never loaded a file); else
  // open the model in a fresh tab so the current one is not clobbered. This makes
  // "Open" additive once you already have a model up, matching the tabs mental
  // model, while the very first Open (startup empty tab) loads in place.
  if (session().stage() != LoadStage::Empty || !session().path().empty())
    new_tab();
  sync_content_options();      // before the pipeline asks for its first layout
  session().open_async(path);  // non-blocking (spec §4): pipeline kicks off.
  tabs_[active_tab_]->title = std::string(detail::basename_of(path));
  add_recent(path);
}

// --- ViewState <-> ViewPrefs (#151) ----------------------------------------
// The only part of preference handling that needs ImGui (ViewState is an ImGui
// type), so it stays in this TU while the file format lives in netvis_core's
// view/ViewPrefs.cpp. Defined HERE rather than beside save_prefs/load_prefs
// further down because new_tab()/close_tab() below are the other callers.
namespace {

ViewPrefs prefs_from_view(const ViewState& vs) {
  ViewPrefs p;
  p.dark_theme = vs.dark_theme;
  p.show_minimap = vs.show_minimap;
  p.show_layer_bands = vs.show_layer_bands;
  p.edge_tooltips = vs.edge_tooltips;
  p.node_weights = vs.node_weights;
  p.node_attributes = vs.node_attributes;
  p.node_names = vs.node_names;
  p.cost_heatmap = vs.cost_heatmap;
  p.heatmap_log_scale = vs.heatmap_log_scale;
  p.heatmap_metric = vs.heatmap_metric;
  p.heatmap_gradient = vs.heatmap_gradient;
  p.edge_routing = vs.edge_routing;
  p.wheel_mode = vs.wheel_mode;  // #158
  p.accessible_palette = vs.accessible_palette;
  p.ui_scale = vs.ui_scale;
  p.restore_session = vs.restore_session;
  p.custom_ridge = vs.custom_ridge;
  p.machine_profiles = vs.machine_profiles;
  return p;
}

void apply_prefs_to_view(const ViewPrefs& p, ViewState& vs) {
  vs.dark_theme = p.dark_theme;
  vs.show_minimap = p.show_minimap;
  vs.show_layer_bands = p.show_layer_bands;
  vs.edge_tooltips = p.edge_tooltips;
  vs.node_weights = p.node_weights;
  vs.node_attributes = p.node_attributes;
  vs.node_names = p.node_names;
  vs.cost_heatmap = p.cost_heatmap;
  vs.heatmap_log_scale = p.heatmap_log_scale;
  vs.heatmap_metric = p.heatmap_metric;
  vs.heatmap_gradient = p.heatmap_gradient;
  vs.edge_routing = p.edge_routing;
  vs.wheel_mode = p.wheel_mode;  // #158
  vs.accessible_palette = p.accessible_palette;
  vs.ui_scale = p.ui_scale;
  vs.restore_session = p.restore_session;
  vs.custom_ridge = p.custom_ridge;
  vs.machine_profiles = p.machine_profiles;
}

}  // namespace

// --- Tabs (#62) ------------------------------------------------------------
void App::switch_tab(size_t i) {
  if (i < tabs_.size()) { active_tab_ = i; want_tab_sync_ = true; }
}

void App::new_tab() {
  // #151: carry the user's PREFERENCES into the new tab. The comment that used to
  // sit at the foot of this function claimed a new tab "inherits the current
  // theme/toggles" — it never did. Tab holds a default-constructed ViewState, and
  // open_file() opens every model past the first in a new tab, so a user on the
  // light theme with the minimap off got the shipped defaults back the moment they
  // opened a second model. load_prefs() could not help: it runs once at startup,
  // into whichever tab existed then.
  //
  // Captured BY VALUE before push_back, because `carry` is read after the vector
  // has grown and after active_tab_ has moved off the tab it came from.
  const ViewPrefs carry = prefs_from_view(view());
  tabs_.push_back(std::make_unique<Tab>());
  active_tab_ = tabs_.size() - 1;
  want_tab_sync_ = true;
  install_size_fn(*tabs_.back());
  apply_prefs_to_view(carry, view());
  // Per-MODEL state (camera, selection, filters, nav, collapse) is deliberately
  // NOT carried: it is indexed against a graph the new tab does not have.
}

void App::close_tab(size_t i) {
  if (i >= tabs_.size()) return;
  // #62: if a diff was loaded against THIS tab's session, clear it first — the
  // DiffLoader holds that session's address for identity comparison, and erasing
  // the tab frees the session, which would leave primary_session() dangling.
  //
  // #36: this must scan EVERY slot, not just the active one. Pre-N-way there was
  // a single comparison, so checking primary_session() was checking all of them.
  // Now a NON-active slot can be pinned to the closing session, and worse, a
  // non-active slot can be mid-load against it — that load's completion
  // dereferences the captured ModelSession* on the main thread, which is a
  // use-after-free once this tab's session is destroyed. clear() retires every
  // slot's token, so it cancels the in-flight loads as well as dropping the
  // pinned pointers.
  if (diff_loader_) {
    const ModelSession* closing = tabs_[i]->session.get();
    for (size_t k = 0; k < diff_loader_->comparison_count(); ++k) {
      if (diff_loader_->primary_session_of(k) != closing) continue;
      diff_loader_->clear();
      tabs_[i]->view.diff_panel_open = false;
      break;
    }
  }
  // #151: the replacement tab below is default-constructed too, so closing the
  // last tab would reset the theme and the toggles just as opening one did. Read
  // the preferences off the tab being closed BEFORE erase() frees it.
  const ViewPrefs carry = prefs_from_view(tabs_[i]->view);
  // ~Tab shuts the pool down (joins workers) before the ModelSession dies.
  tabs_.erase(tabs_.begin() + static_cast<long>(i));
  want_tab_sync_ = true;
  if (tabs_.empty()) {
    // Always keep at least one tab so session()/view() never dereference an
    // empty vector.
    tabs_.push_back(std::make_unique<Tab>());
    install_size_fn(*tabs_.back());
    active_tab_ = 0;
    apply_prefs_to_view(carry, view());
    return;
  }
  // Keep active_tab_ pointing at a sensible neighbor.
  if (active_tab_ >= tabs_.size()) active_tab_ = tabs_.size() - 1;
  else if (active_tab_ > i) --active_tab_;
}

void App::add_toast(const std::string& text, bool is_error) {
  // #170: a toast must never appear in a capture. Say it on stderr instead, so a
  // note from the load (a view-file key that was ignored, ...) is not lost.
  if (capture_.active) {
    std::fprintf(stderr, "netvis --screenshot: %s: %s\n", is_error ? "error" : "note",
                 text.c_str());
    return;
  }
  Toast t;
  t.text = text;
  t.ttl = 5.0f;
  t.is_error = is_error;
  toasts_.push_back(std::move(t));
}

void App::inspect_tensor(const ir::TensorRef& t) {
  // #62: bind the decode to the tab that is active RIGHT NOW. If the user
  // switches tabs mid-decode, the completion must update THAT tab's PendingDecode
  // (and read THAT tab's session/file), never the newly-active one. Capture the
  // Tab* and its ModelSession/JobSystem by pointer; the Tab outlives the job
  // because ~Tab joins its workers before the Tab is destroyed.
  Tab* tab = tabs_[active_tab_].get();
  PendingDecode& decode = tab->decode;
  ModelSession* sess = tab->session.get();
  JobSystem* jobs = tab->jobs.get();

  // Mark the inspector busy for this tensor and bump the token so any older
  // in-flight decode's completion is ignored when it eventually lands.
  decode.tensor = t;
  decode.active = true;
  decode.in_flight = true;
  decode.done = false;
  decode.ok = false;
  decode.error.clear();
  const uint64_t token = ++decode.token;

  // v0.9.1b: the B-side compare (#50) and the quant preview (#49) are ABOUT the
  // tensor being inspected, so a new inspection invalidates both. Bump their
  // tokens (so an in-flight decode of the PREVIOUS tensor drops its result
  // instead of landing under the new tensor's header) and clear their published
  // state. Without this the panel can show one frame of the old tensor's B-side
  // numbers against the new tensor's name — a silent wrong answer, which is
  // worse than an empty panel. Both stay OFF until the user asks again: they are
  // opt-in per contract, and re-arming them here would make the preview fire as
  // a side effect of selection, which #49's scope explicitly forbids.
  ++decode.cmp_token;
  decode.cmp_requested = false;
  decode.cmp_in_flight = false;
  decode.cmp_done = false;
  decode.cmp_ok = false;
  decode.cmp_stats = TensorStats{};
  decode.cmp_error.clear();
  decode.cmp_label.clear();

  ++decode.quant_token;
  decode.quant_requested = false;
  decode.quant_in_flight = false;
  decode.quant_done = false;
  decode.quant = QuantBlockPreview{};
  decode.quant_error.clear();
  decode.quant_block = 0;

  // Copy the tensor by value into the job (a captured reference would dangle).
  // TensorStats is the ONLY payload-reading path (spec §7.5); it runs on a
  // worker so the UI never blocks decoding a multi-GB tensor. The token guards
  // against a stale result overwriting a newer inspection; ~Tab joins workers
  // before sess dies so sess->file() stays valid for the job's life.
  ir::TensorRef tc = t;
  jobs->submit([sess, jobs, &decode, token, tc]() {
    Result<TensorStats> r =
        compute_tensor_stats(tc, sess->file(), sess->model_dir(), sess->model());
    bool ok = r.ok();
    TensorStats stats = ok ? *r : TensorStats{};
    std::string errmsg = ok ? std::string() : r.error().message;
    jobs->post_to_main(
        [&decode, token, ok, stats, errmsg]() {
          if (decode.token != token) return;  // superseded — drop it.
          decode.stats = stats;
          decode.ok = ok;
          decode.error = errmsg;
          decode.done = true;
          decode.in_flight = false;
        });
  });
}

// #50: decode the SAME-NAMED tensor out of the active comparison model, so the
// inspector can show model A and model B side by side.
//
// LIFETIME is the whole difficulty here. The A-side decode above borrows the
// tab's session and mapping and is safe because ~Tab joins its workers first.
// The B side belongs to DiffLoader, which the user can mutate at any time —
// remove_comparison() while this decode is in flight would free the mapping the
// worker is reading. So this job borrows NOTHING from DiffLoader: it takes an
// owning shared_ptr on model B (model_ptr_of) and opens its OWN mapping of the
// comparison path on the worker. An mmap is ~1 ms, so a second mapping of an
// already-resident file is far cheaper than the machinery needed to make a
// borrowed one safe. The job then depends only on values it owns.
void App::inspect_tensor_comparison() {
  Tab* tab = tabs_[active_tab_].get();
  PendingDecode& decode = tab->decode;

  // Bump the token FIRST: every early return below is also a completion, and a
  // stale in-flight decode must not overwrite whatever we settle on here.
  const uint64_t token = ++decode.cmp_token;
  decode.cmp_requested = true;
  decode.cmp_in_flight = false;
  decode.cmp_done = false;
  decode.cmp_ok = false;
  decode.cmp_stats = TensorStats{};
  decode.cmp_error.clear();
  decode.cmp_label.clear();

  // Settle immediately with an honest reason rather than leaving the panel
  // spinning on a decode that will never be submitted.
  auto refuse = [&decode](std::string why) {
    decode.cmp_done = true;
    decode.cmp_error = std::move(why);
  };

  if (!decode.active) return refuse("no tensor is being inspected");

  DiffLoader& dl = *diff_loader_;
  const size_t slot = dl.active_comparison();
  decode.cmp_slot = slot;
  if (dl.comparison_count() == 0)
    return refuse("no comparison model is loaded");
  if (dl.state_of(slot) != DiffLoadState::Ready)
    return refuse("the comparison model is still loading");

  // #62: the comparison belongs to whichever tab loaded it. Comparing this tab's
  // tensor against another tab's comparison model would be a silent
  // wrong-answer, so require the identity match the tint path already requires.
  if (dl.primary_session_of(slot) != tab->session.get())
    return refuse("the comparison was loaded against a different tab");

  std::shared_ptr<const ir::Model> mb = dl.model_ptr_of(slot);
  const ir::Model* ma = tab->session->model();
  if (!mb || !ma) return refuse("no comparison model is loaded");

  const std::string_view name = ma->str(decode.tensor.name);
  if (name.empty()) return refuse("this tensor has no name to match on");

  const TensorLocator loc = find_tensor_by_name(*mb, name);
  const ir::TensorRef* tb = loc.valid() ? resolve_tensor(*mb, loc) : nullptr;
  if (!tb)
    return refuse("the comparison model has no tensor named \"" +
                  std::string(name) + "\"");

  // Label which rung of the ladder this came from, so a 3-way comparison is
  // unambiguous in the panel.
  const std::string& cmp_path = dl.path_of(slot);
  const size_t sep = cmp_path.find_last_of("/\\");
  decode.cmp_label =
      sep == std::string::npos ? cmp_path : cmp_path.substr(sep + 1);

  // Copy everything the worker touches. `tc` by value (a captured reference into
  // model B would dangle on removal even though the model itself is pinned —
  // the TensorRef lives in the model's vector, which is stable, but copying is
  // free at this size and removes the question entirely).
  const ir::TensorRef tc = *tb;
  const std::string dir = dl.model_dir_of(slot);
  decode.cmp_in_flight = true;

  // Runs on the DIFF JobSystem, not the tab's: this is comparison work, and its
  // generation counter must not cross-cancel the tab's parse/layout jobs. ~App
  // shuts diff_jobs_ down before diff_loader_ is destroyed.
  diff_jobs_->submit([this, &decode, token, tc, mb, cmp_path, dir]() {
    std::string errmsg;
    TensorStats stats;
    bool ok = false;

    auto mapped = MappedFile::open(cmp_path);
    if (!mapped) {
      errmsg = mapped.error().message;
    } else {
      const MappedFile file = std::move(*mapped);
      Result<TensorStats> r = compute_tensor_stats(tc, file, dir, mb.get());
      ok = r.ok();
      if (ok) {
        stats = *r;
      } else {
        errmsg = r.error().message;
      }
    }

    diff_jobs_->post_to_main([&decode, token, ok, stats, errmsg]() {
      if (decode.cmp_token != token) return;  // superseded — drop it.
      decode.cmp_stats = stats;
      decode.cmp_ok = ok;
      decode.cmp_error = errmsg;
      decode.cmp_done = true;
      decode.cmp_in_flight = false;
    });
  });
}

// #49: decode ONE quantized block of the inspected tensor for preview.
//
// Opt-in by contract, not merely by convention (see DECISIONS.md, "v0.9.1b —
// dequantization scope"): this is only ever reached from an explicit user action
// in the inspector, never as a side effect of inspect_tensor(). It reads at most
// one block — strictly fewer bytes than the histogram pass the inspector has
// already run over this same tensor.
void App::preview_tensor_quant_block(uint32_t block_index) {
  Tab* tab = tabs_[active_tab_].get();
  PendingDecode& decode = tab->decode;
  if (!decode.active) return;

  ModelSession* sess = tab->session.get();
  JobSystem* jobs = tab->jobs.get();

  decode.quant_requested = true;
  decode.quant_block = block_index;
  decode.quant_in_flight = true;
  decode.quant_done = false;
  decode.quant = QuantBlockPreview{};
  decode.quant_error.clear();
  const uint64_t token = ++decode.quant_token;

  // Same borrowing rules as inspect_tensor: the A-side session and mapping are
  // kept alive by ~Tab joining this pool before the session dies.
  const ir::TensorRef tc = decode.tensor;
  jobs->submit([sess, jobs, &decode, token, tc, block_index]() {
    Result<QuantBlockPreview> r = preview_quant_block(
        tc, sess->file(), block_index, sess->model_dir(), sess->model());
    const bool ok = r.ok();
    QuantBlockPreview p = ok ? *r : QuantBlockPreview{};
    std::string errmsg = ok ? std::string() : r.error().message;

    jobs->post_to_main([&decode, token, p, errmsg]() {
      if (decode.quant_token != token) return;  // superseded — drop it.
      decode.quant = p;
      decode.quant_error = errmsg;
      decode.quant_done = true;
      decode.quant_in_flight = false;
    });
  });
}

// ---------------------------------------------------------------------------
// v0.9.4 — undo/redo, session, category style
// ---------------------------------------------------------------------------

// #106. Called once per frame at the end of frame(), so a change made this frame
// becomes the next undo target.
void App::record_view_history() {
  Tab* tab = tabs_[active_tab_].get();
  ViewState& vs = tab->view;

  // The frame that APPLIES an undo must not record its result: the ring would
  // then hold the restored state as a fresh entry and redo would be unreachable.
  // (ViewHistory's identical-drop already tolerates this, but skipping keeps the
  // camera-coalescing run state clean.)
  if (vs.suppress_history) {
    vs.suppress_history = false;
    return;
  }
  if (tab->session->model() == nullptr) return;

  if (!vs.history) vs.history = std::make_unique<ViewHistory>();

  // A history entry is only applicable within one (generation, graph): IR node
  // indices and CollapseTree group indices are both assigned per build. Rather
  // than let apply_view() refuse entry after entry, drop the ring outright when
  // the model or the graph moves — offering the user undo steps that silently do
  // nothing is worse than offering none.
  const uint64_t gen = tab->session->generation();
  const uint32_t graph = tab->session->current_graph();
  if (vs.history_owner_generation != gen || vs.history_owner_graph != graph) {
    vs.history->clear();
    vs.history_owner_generation = gen;
    vs.history_owner_graph = graph;
  }

  // The camera has not been placed for this graph yet. Recording now would make the
  // unplaced pose the first undo target.
  if (tab->session->has_graph() &&
      (vs.opened_generation != gen || vs.opened_graph != graph))
    return;

  vs.history->push(capture_view(vs, *tab->session));
}

namespace {

template <typename StepFn>
void step_history(App& app, ViewState& vs, ModelSession& session, StepFn step) {
  if (!vs.history) return;
  const ViewSnapshot* s = step();
  if (s == nullptr) return;
  // apply_view refuses a snapshot whose (generation, graph) or collapse-bitset
  // size does not match the live session. That should not happen — the ring is
  // cleared on both changes — but a refusal must not leave the cursor moved onto
  // an entry that was never applied, so report it rather than failing silently.
  if (!apply_view(*s, vs, session)) {
    app.add_toast("Cannot undo across a model or graph change", true);
    vs.history->clear();
    return;
  }
  vs.suppress_history = true;
}

}  // namespace

void App::undo_view() {
  Tab* tab = tabs_[active_tab_].get();
  ViewState& vs = tab->view;
  step_history(*this, vs, *tab->session,
               [&]() { return vs.history ? vs.history->undo() : nullptr; });
}

void App::redo_view() {
  Tab* tab = tabs_[active_tab_].get();
  ViewState& vs = tab->view;
  step_history(*this, vs, *tab->session,
               [&]() { return vs.history ? vs.history->redo() : nullptr; });
}

// #103. Writes nothing when the pref is off, so disabling restore also stops the
// file being maintained (clearing it is clear_session's job, called on the
// toggle itself).
void App::save_session_now() {
  if (capture_.active || !view().restore_session) return;  // #170: captures write nothing
  SessionState s;
  s.active_tab = active_tab_;
  for (const std::unique_ptr<Tab>& t : tabs_) {
    if (!t || !t->session) continue;
    SessionTab st;
    st.path = t->session->path();
    st.pan_x = t->view.cam.pan.x;
    st.pan_y = t->view.cam.pan.y;
    st.zoom = t->view.cam.zoom;
    s.tabs.push_back(std::move(st));
  }
  save_session(s);
}

size_t App::restore_last_session() {
  const SessionState s = load_session();
  if (s.tabs.empty()) return 0;

  size_t skipped = 0;
  size_t opened = 0;
  for (const SessionTab& st : s.tabs) {
    // A remembered file may have been moved or deleted since. Skipping is the
    // only sane behaviour: a launch must not fail because one of five remembered
    // models is gone. The count is returned so the caller can say so.
    std::error_code ec;
    if (!std::filesystem::exists(st.path, ec) || ec) {
      ++skipped;
      continue;
    }
    open_file(st.path);
    // open_file() may have created a tab; the camera belongs to whichever tab is
    // now active. The model is still loading, but the camera is view state and
    // is applied immediately — the canvas simply uses it once boxes exist.
    view().cam.pan = ImVec2(st.pan_x, st.pan_y);
    view().cam.zoom = st.zoom;
    // An identity pose is a session written before the opening view existed (or a
    // tab whose model never finished loading), not a place the user chose.
    view().camera_restored = st.pan_x != 0.0f || st.pan_y != 0.0f || st.zoom != 1.0f;
    ++opened;
  }
  if (opened > 0 && s.active_tab < tabs_.size()) switch_tab(s.active_tab);
  return skipped;
}

// #104. The single place the live palette is resolved, so the canvas, legend and
// minimap cannot disagree about what a category looks like.
CategoryStyle App::category_style_for(OpCategory c) const {
  return category_style(c, tabs_[active_tab_]->view.dark_theme,
                        tabs_[active_tab_]->view.accessible_palette);
}

// ---------------------------------------------------------------------------
// Op-category palette (spec §8.1)
// ---------------------------------------------------------------------------
ImU32 App::category_color(OpCategory c, bool dark) {
  // v0.9.4: the palette moved to view/CategoryStyle.cpp, which also owns the
  // accessible variant (#104). This delegates rather than keeping a second copy
  // of the fifteen-entry table — two tables would silently drift, and only one
  // of them has tests pinning its values.
  //
  // Kept as a function because existing call sites use it and it is the
  // colour-only question. Anything that should honour the user's accessibility
  // setting must call App::category_style_for instead, which threads
  // ViewState::accessible_palette through.
  return category_style(c, dark, /*accessible=*/false).color;
}

// ---------------------------------------------------------------------------
// PNG export (spec §8.7): read back the rendered window and write a PNG.
// ---------------------------------------------------------------------------
void App::export_view_dialog() {
  start_file_dialog(DialogKind::ExportPng, FileDialog::Mode::Save, "Export view",
                    "netvis.png", {"*.png"}, "PNG image");
}

void App::export_view_svg_dialog() {
  start_file_dialog(DialogKind::ExportSvg, FileDialog::Mode::Save, "Export SVG",
                    "netvis.svg", {"*.svg"}, "SVG vector");
}

// --- #56 shareable view-state file (.netvis-view JSON) ----------------------
void App::save_view_state_dialog() {
  start_file_dialog(DialogKind::SaveViewState, FileDialog::Mode::Save,
                    "Save view state", "view.netvis-view", {"*.netvis-view"},
                    "NetVis view");
}

void App::load_view_state_dialog() {
  start_file_dialog(DialogKind::LoadViewState, FileDialog::Mode::Open,
                    "Load view state", "", {"*.netvis-view"}, "NetVis view");
}

void App::save_view_state(const std::string& path) {
  ViewState& vs = view();
  ModelSession& s = session();
  // The whole ViewSnapshot field set (#106) plus the heatmap metric and scale. The
  // selection is a STABLE IR node index (display ids shift on collapse), exactly as
  // capture_view stores it for undo/redo, so a saved view and an undo step cannot
  // disagree about what "selected" means.
  // The model is recorded relative to the view file when it sits inside the file's
  // directory, so the pair can be committed or moved together (#170).
  std::vector<std::string> dropped;  // what the reader's limits made us leave out
  const ViewFile vf = view_file_from_snapshot(
      capture_view(vs, s), model_path_for_view_file(s.path(), path), s.current_graph(),
      vs.heatmap_metric, vs.heatmap_log_scale, &dropped);
  const std::string text = serialize_view_file(vf);
  if (text.size() > kMaxViewFileBytes) {
    // Not even the compact form fits: a file this build would then refuse to load.
    add_toast("View is too large to save (" + std::to_string(text.size() >> 20) +
                  " MiB; the limit is " + std::to_string(kMaxViewFileBytes >> 20) + ")",
              true);
    return;
  }

  std::ofstream f(path);
  if (f) {
    // serialize_view_file dumps with the `replace` UTF-8 handler rather than the
    // default strict one: this document carries the model PATH, and a path is not
    // guaranteed valid UTF-8 on Linux. Strict would throw out of a save the user
    // explicitly asked for. See save_recent for the full reasoning.
    f << text;
    f.close();
  }
  if (!f.fail()) {
    if (dropped.empty()) {
      add_toast("View saved", false);
    } else {
      add_toast("View saved without: " + dropped.front() +
                    (dropped.size() > 1 ? " (+" + std::to_string(dropped.size() - 1) + " more)"
                                        : std::string()),
                false);
    }
  } else {
    add_toast("Could not write view file", true);
  }
}

void App::load_view_state(const std::string& path) {
  ViewFileLoad l = read_view_file(path);
  if (!l.ok()) {
    switch (l.error_kind) {
      case ViewFileErrorKind::Io: add_toast("Could not open view file", true); break;
      case ViewFileErrorKind::NotAViewFile: add_toast("Not a NetVis view file", true); break;
      case ViewFileErrorKind::NewerVersion:
        add_toast("View file is from a newer NetVis", true);
        break;
      default: add_toast("Corrupt view file", true); break;
    }
    return;
  }

  // Model-agnostic view state (camera, display toggles, filters, navigation intent)
  // always applies. Model-SPECIFIC state (graph dive, selection, collapse bitset,
  // path endpoints, pins - all keyed by IR indices) only applies when the file was
  // saved for the model currently loaded; otherwise those indices denote unrelated
  // nodes in a different model. The applier does that in phases: the parts that
  // change the session wait for the tab's pool to be idle (see ViewFileApply.h).
  Tab& tab = *tabs_[active_tab_];
  tab.pending_view = std::make_unique<ViewFileApplier>(
      make_view_file_applier(l.file, std::move(l.warnings), *tab.session));
  // Step it now. With an idle pool, which is the normal case, it completes right
  // here, just as the old synchronous loader did.
  step_pending_views();
}

// #170: advance every tab's in-progress view-file load. Called once per frame from
// run() (and once right after a load starts).
void App::step_pending_views() {
  for (auto& t : tabs_) {
    if (!t->pending_view) continue;
    ViewFileApplier& a = *t->pending_view;
    const ViewStep st = step_view_file(a, t->view, *t->session, t->jobs->idle());
    if (st == ViewStep::Pending) continue;
    if (st == ViewStep::Done) {
      // Not just the outcome: every setting the load ignored (a stale index, a wrong-
      // typed key, a collapse bitset for a different model) is said, so a partial load
      // never reads as a clean "View loaded". A refused apply is an error toast.
      for (const ViewLoadToast& toast : view_load_toasts(a.outcome, a.notes))
        add_toast(toast.text, toast.is_error);
    } else {
      add_toast("View load cancelled: the model changed", false);
    }
    t->pending_view.reset();
  }
}

// ---------------------------------------------------------------------------
// #170 headless capture hooks (the driver itself is view/AppScreenshot.cpp)
// ---------------------------------------------------------------------------
// Runs every capture frame, AFTER ImGui_ImplGlfw_NewFrame has written its own
// values. The hidden window is a fixed 640x480 and says nothing about the capture
// size, so everything the frame reads is pinned here:
//   * DisplaySize / DisplayFramebufferScale: exactly the requested pixels at 1x,
//     whatever the HiDPI scale of the real display. The OpenGL3 backend renders at
//     DisplaySize x FramebufferScale into whatever framebuffer is bound, which is
//     the offscreen FBO.
//   * DeltaTime: a fixed step, so ImGui's clock, window first-appearance and the
//     search-hit pulse (GetTime) are the same on every run.
//   * The mouse: parked off-screen, so no hover, tooltip or edge highlight can leak
//     into a picture. (The hidden window is unfocused, so the backend adds no mouse
//     position of its own; this makes it explicit.) No key events are ever fed.
void App::apply_capture_io_overrides() {
  ImGuiIO& io = ImGui::GetIO();
  io.DisplaySize = ImVec2(static_cast<float>(capture_.width), static_cast<float>(capture_.height));
  io.DisplayFramebufferScale = ImVec2(1.0f, 1.0f);
  io.DeltaTime = kScreenshotFrameDt;
  io.AddMousePosEvent(-FLT_MAX, -FLT_MAX);
}

// The --canvas-only frame: no menu bar, tab bar, panels, status bar or toasts. Only
// the graph canvas (which draws its own minimap), filling the whole viewport.
void App::frame_canvas_only() {
  if (!session().has_graph()) return;  // the driver refuses a weights-only model first
  ensure_nav(*this);
  ensure_cost(*this);
  const ImGuiViewport* vp = ImGui::GetMainViewport();
  ImGui::SetNextWindowPos(vp->Pos);
  ImGui::SetNextWindowSize(vp->Size);
  ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
  ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
  ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 0.0f);
  draw_graph_canvas(*this);
  ImGui::PopStyleVar(3);
}

void App::export_view_png(const std::string& path) {
  // DECISION (portability): read back the DEFAULT framebuffer (the just-rendered
  // window) with glReadPixels instead of rendering into an offscreen 2x FBO. The
  // FBO path needs glGenFramebuffers/... which live in GL extensions — available
  // on Linux/macOS core GL but NOT in the Windows SDK's GL 1.1 <GL/gl.h> without
  // a loader library. glReadPixels/glViewport are GL 1.1 core everywhere, so this
  // builds on all three platforms with no loader. Trade-off: capture is at window
  // resolution (no supersample), which is fine for a "screenshot the view" feature.
  //
  // Called from App::frame() immediately AFTER ImGui_ImplOpenGL3_RenderDrawData,
  // so the back buffer already holds the current frame's pixels.
  int fb_w = 0, fb_h = 0;
  glfwGetFramebufferSize(window_, &fb_w, &fb_h);
  const int w = fb_w;
  const int h = fb_h;
  if (w <= 0 || h <= 0) {
    add_toast("Export failed: zero-size viewport", true);
    return;
  }

  std::vector<unsigned char> pixels(static_cast<size_t>(w) *
                                    static_cast<size_t>(h) * 4u);
  glReadPixels(0, 0, w, h, GL_RGBA, GL_UNSIGNED_BYTE, pixels.data());

  // GL reads bottom-up; flip vertically so the PNG is upright.
  const size_t row = static_cast<size_t>(w) * 4u;
  std::vector<unsigned char> flipped(pixels.size());
  for (int y = 0; y < h; ++y) {
    std::copy(pixels.begin() + static_cast<long>((h - 1 - y) * static_cast<int>(row)),
              pixels.begin() + static_cast<long>((h - y) * static_cast<int>(row)),
              flipped.begin() + static_cast<long>(y * static_cast<int>(row)));
  }

  if (stbi_write_png(path.c_str(), w, h, 4, flipped.data(),
                     static_cast<int>(row)) != 0) {
    add_toast("Exported view to " + path, false);
  } else {
    add_toast("Export failed writing " + path, true);
  }
}

// ---------------------------------------------------------------------------
// Recent files (recent.json next to the layout cache)
// ---------------------------------------------------------------------------
void App::load_recent() {
  recent_.clear();
  const std::string p = layout_cache_dir() + "/recent.json";
  std::ifstream f(p);
  if (!f) return;
  // nlohmann parse can throw; contain it here so a corrupt file is a no-op.
  try {
    nlohmann::json j;
    f >> j;
    if (j.is_array()) {
      for (const auto& e : j)
        if (e.is_string()) recent_.push_back(e.get<std::string>());
    }
  } catch (...) {
    recent_.clear();
  }
}

void App::save_recent() {
  if (capture_.active) return;  // #170: a hermetic capture writes no recent.json
  // CRASH GUARD (v0.9.4). nlohmann's dump() defaults to the STRICT UTF-8 error
  // handler and throws type_error.316 on a string that is not valid UTF-8. The
  // strings here are filesystem PATHS, which on Linux are byte sequences with no
  // encoding guarantee at all — so opening a file whose path contains invalid
  // UTF-8 threw out of save_recent, through add_recent, through open_file, and
  // terminated the app. A file viewer must not die because of the name of a file
  // it was asked to view.
  //
  // `replace` substitutes U+FFFD instead of throwing: the recent list is a
  // convenience, and a slightly mangled entry is enormously better than a crash.
  // The catch is still there for anything else dump() might raise.
  try {
    nlohmann::json j = nlohmann::json::array();
    for (const std::string& s : recent_) j.push_back(s);
    const std::string text =
        j.dump(2, ' ', false, nlohmann::json::error_handler_t::replace);
    std::ofstream f(layout_cache_dir() + "/recent.json");
    if (f) f << text;
  } catch (...) {
    // Best-effort, exactly like save_prefs: failing to persist a convenience
    // must never interrupt the user.
  }
}

void App::add_recent(const std::string& path) {
  auto it = std::find(recent_.begin(), recent_.end(), path);
  if (it != recent_.end()) recent_.erase(it);
  recent_.insert(recent_.begin(), path);
  const size_t kMaxRecent = 10;
  if (recent_.size() > kMaxRecent) recent_.resize(kMaxRecent);
  save_recent();
}

// ---------------------------------------------------------------------------
// View preferences (view_prefs.json next to the layout cache) — v0.3.2 QoL.
// The FILE format and its guarded reads live in view/ViewPrefs.cpp (netvis_core,
// so netvis_tests can exercise them). These two are just the plumbing between
// that file and the active tab's ViewState + the App-owned plugin set.
// ---------------------------------------------------------------------------
void App::save_prefs() {
  // #170: a hermetic capture writes no preference file, whatever a panel asks for.
  if (capture_.active) return;
  ViewPrefs p = prefs_from_view(view());
  p.plugins = plugin_enabled_;
  // #151: a preference belongs to the USER, not to whichever tab happened to be
  // active when it was set. Every path that changes one lands here, so this is
  // the one place the other tabs can be brought along. Without it a tab opened
  // BEFORE the change keeps the old value, and the next save from that tab
  // writes the stale value back over view_prefs.json — a setting quietly
  // reverting itself, which is the complaint this issue opened with.
  for (auto& t : tabs_) apply_prefs_to_view(p, t->view);
  save_view_prefs(p);
}

void App::load_prefs() {
  // The base is the LIVE view, so every key absent from an older prefs file
  // degrades to the default declared in App.h rather than to a second copy of
  // that default kept in ViewPrefs — the two cannot drift apart if only one of
  // them is ever consulted at runtime.
  ViewPrefs base = prefs_from_view(view());
  base.plugins = plugin_enabled_;
  ViewPrefsLoadInfo info;
  const ViewPrefs p = load_view_prefs(base, &info);
  apply_prefs_to_view(p, view());
  plugin_enabled_ = p.plugins;
  // #158: the wheel default changed from zoom to pan, so an existing user is told
  // once. "Existing" is NOT "has a view_prefs.json": that file is written only when
  // a preference changes, so many long-time users never had one. The decision,
  // including the probe for other NetVis files (recent.json, session.json, cached
  // layouts, which load_recent has not read yet), is in view/ViewPrefs.cpp so it is
  // tested; this only acts on it. Both actions stamp "wheel_mode" (and ONLY that
  // key: save_prefs() would pin today's default for every preference in a file the
  // user never asked for), so neither can repeat.
  const bool prior_data =
      !info.file_present && has_prior_user_data(layout_cache_dir());
  const WheelDefaultAction act = wheel_default_action(info, prior_data);
  if (act == WheelDefaultAction::Notify) {
    add_toast("Scrolling now pans the graph, like Netron. Zoom with Ctrl+scroll "
              "(Cmd+scroll on macOS). View > Scroll wheel > Zoom restores the old "
              "behaviour.",
              false);
    toasts_.back().ttl = 15.0f;
  }
  if (act != WheelDefaultAction::None) stamp_wheel_mode(view().wheel_mode);

  // The same, once, for the graph that now looks like Netron's.
  const WheelDefaultAction look = node_view_action(info, prior_data);
  if (look == WheelDefaultAction::Notify) {
    add_toast("The graph now shows weights, tensor shapes, and the model's inputs and outputs, "
              "like Netron. Node names are off: Ctrl+U (Cmd+U on macOS) or View > Names shows "
              "them. Costs are in the Analyzer tab.",
              false);
    toasts_.back().ttl = 15.0f;
  }
  if (look != WheelDefaultAction::None) stamp_node_view();
}

void App::reload_plugins() {
  // §0.4/§C.3: reset to built-ins then re-discover under the current gate, so a
  // disabled plugin is structurally absent from the Registry.
  plugin::Registry::instance().reset_to_builtins();
  plugin::discover_and_load_plugins(
      [this](std::string_view id, plugin::PluginKind k) { return plugin_gate(id, k); });
  // The Registry table changed, so the cost report (its FLOP/category handlers route
  // through the registry) is stale. Bump the derived-state epoch so the next
  // ensure_cost rebuilds against the new table. No file reparse.
  // The plugin Registry is a global singleton, so a reset+re-discover changes the
  // FLOP/category routing for EVERY tab's cost report — not just the active one.
  // Invalidate all tabs' derived state (bumps each session's enrich epoch) so each
  // rebuilds against the new table when next drawn. (#62: invalidating only the
  // active tab would leave background tabs serving a cost report built against the
  // old plugin table until some unrelated key change.)
  for (auto& t : tabs_) t->session->invalidate_derived();
}

// ---------------------------------------------------------------------------
// Theme
// ---------------------------------------------------------------------------
void App::apply_theme(bool dark) {
  ImGuiStyle& s = ImGui::GetStyle();
  // Rebuild from a default style rather than patching the live one: the sizes
  // below are multiplied by the UI scale, and multiplying an already-scaled
  // style compounds on every theme switch or slider move (#104).
  s = ImGuiStyle();
  // Flat surfaces told apart by tone, hairline borders, and one accent colour that is
  // used only for what is switched on or has the focus.
  s.FrameRounding = 6.0f;
  s.WindowRounding = 8.0f;
  s.PopupRounding = 8.0f;
  s.ChildRounding = 0.0f;  // docked panels are child windows; they meet edge to edge
  s.GrabRounding = 6.0f;
  s.TabRounding = 4.0f;
  s.ScrollbarRounding = 8.0f;
  s.ScrollbarSize = 12.0f;
  s.WindowPadding = ImVec2(12, 10);
  s.FramePadding = ImVec2(9, 5);
  s.ItemSpacing = ImVec2(8, 6);
  s.CellPadding = ImVec2(6, 4);
  s.WindowBorderSize = 1.0f;
  s.FrameBorderSize = 1.0f;
  s.TabBarBorderSize = 0.0f;
  s.TabBarOverlineSize = 2.0f;
  s.DockingSeparatorSize = 1.0f;
  s.SeparatorTextBorderSize = 1.0f;
  s.SeparatorTextPadding = ImVec2(0, 6);
  s.SeparatorTextAlign = ImVec2(0.0f, 0.5f);
  s.WindowMenuButtonPosition = ImGuiDir_None;

  ImVec4* c = s.Colors;
  auto set = [&](ImGuiCol id, int r, int g, int b, float a = 1.0f) {
    c[id] = ImVec4(static_cast<float>(r) / 255.0f, static_cast<float>(g) / 255.0f,
                   static_cast<float>(b) / 255.0f, a);
  };
  if (dark) {
    set(ImGuiCol_Text, 226, 230, 237);
    set(ImGuiCol_TextDisabled, 146, 154, 168);
    set(ImGuiCol_WindowBg, 29, 32, 38);
    set(ImGuiCol_ChildBg, 29, 32, 38, 0.0f);
    set(ImGuiCol_PopupBg, 36, 40, 47);
    set(ImGuiCol_Border, 255, 255, 255, 0.09f);
    set(ImGuiCol_FrameBg, 42, 46, 54);
    set(ImGuiCol_FrameBgHovered, 50, 55, 65);
    set(ImGuiCol_FrameBgActive, 58, 64, 76);
    set(ImGuiCol_TitleBg, 18, 20, 24);
    set(ImGuiCol_TitleBgActive, 18, 20, 24);
    set(ImGuiCol_TitleBgCollapsed, 18, 20, 24);
    set(ImGuiCol_MenuBarBg, 18, 20, 24);
    set(ImGuiCol_Header, 255, 255, 255, 0.07f);
    set(ImGuiCol_HeaderHovered, 255, 255, 255, 0.11f);
    set(ImGuiCol_HeaderActive, 255, 255, 255, 0.16f);
    set(ImGuiCol_Button, 47, 52, 61);
    set(ImGuiCol_ButtonHovered, 58, 64, 76);
    set(ImGuiCol_ButtonActive, 68, 75, 89);
    set(ImGuiCol_CheckMark, 96, 165, 250);
    set(ImGuiCol_SliderGrab, 96, 165, 250);
    set(ImGuiCol_SliderGrabActive, 132, 186, 252);
    set(ImGuiCol_TabSelectedOverline, 96, 165, 250);
    set(ImGuiCol_TabDimmedSelectedOverline, 96, 165, 250);
    set(ImGuiCol_Tab, 18, 20, 24);
    set(ImGuiCol_TabHovered, 42, 46, 54);
    set(ImGuiCol_TabSelected, 29, 32, 38);
    set(ImGuiCol_TabDimmed, 18, 20, 24);
    set(ImGuiCol_TabDimmedSelected, 29, 32, 38);
    set(ImGuiCol_Separator, 255, 255, 255, 0.10f);
    set(ImGuiCol_SeparatorHovered, 96, 165, 250, 0.60f);
    set(ImGuiCol_SeparatorActive, 96, 165, 250);
    set(ImGuiCol_ScrollbarBg, 0, 0, 0, 0.0f);
    set(ImGuiCol_ScrollbarGrab, 255, 255, 255, 0.14f);
    set(ImGuiCol_ScrollbarGrabHovered, 255, 255, 255, 0.24f);
    set(ImGuiCol_ScrollbarGrabActive, 255, 255, 255, 0.32f);
    set(ImGuiCol_ResizeGrip, 255, 255, 255, 0.06f);
    set(ImGuiCol_ResizeGripHovered, 96, 165, 250, 0.50f);
    set(ImGuiCol_ResizeGripActive, 96, 165, 250, 0.90f);
    set(ImGuiCol_TableHeaderBg, 36, 40, 47);
    set(ImGuiCol_TableBorderStrong, 255, 255, 255, 0.10f);
    set(ImGuiCol_TableBorderLight, 255, 255, 255, 0.06f);
    set(ImGuiCol_TableRowBgAlt, 255, 255, 255, 0.025f);
    set(ImGuiCol_PlotHistogram, 96, 165, 250);
    set(ImGuiCol_TextSelectedBg, 96, 165, 250, 0.35f);
    set(ImGuiCol_DockingPreview, 96, 165, 250, 0.45f);
    set(ImGuiCol_DockingEmptyBg, 21, 23, 27);
  } else {
    set(ImGuiCol_Text, 27, 31, 40);
    set(ImGuiCol_TextDisabled, 98, 107, 123);
    set(ImGuiCol_WindowBg, 253, 253, 254);
    set(ImGuiCol_ChildBg, 253, 253, 254, 0.0f);
    set(ImGuiCol_PopupBg, 255, 255, 255);
    set(ImGuiCol_Border, 15, 23, 42, 0.14f);
    set(ImGuiCol_FrameBg, 238, 241, 245);
    set(ImGuiCol_FrameBgHovered, 229, 234, 241);
    set(ImGuiCol_FrameBgActive, 219, 226, 236);
    set(ImGuiCol_TitleBg, 233, 236, 241);
    set(ImGuiCol_TitleBgActive, 233, 236, 241);
    set(ImGuiCol_TitleBgCollapsed, 233, 236, 241);
    set(ImGuiCol_MenuBarBg, 233, 236, 241);
    set(ImGuiCol_Header, 15, 23, 42, 0.06f);
    set(ImGuiCol_HeaderHovered, 15, 23, 42, 0.10f);
    set(ImGuiCol_HeaderActive, 15, 23, 42, 0.15f);
    set(ImGuiCol_Button, 232, 236, 242);
    set(ImGuiCol_ButtonHovered, 221, 227, 236);
    set(ImGuiCol_ButtonActive, 208, 216, 228);
    set(ImGuiCol_CheckMark, 37, 99, 235);
    set(ImGuiCol_SliderGrab, 37, 99, 235);
    set(ImGuiCol_SliderGrabActive, 29, 78, 216);
    set(ImGuiCol_TabSelectedOverline, 37, 99, 235);
    set(ImGuiCol_TabDimmedSelectedOverline, 37, 99, 235);
    set(ImGuiCol_Tab, 233, 236, 241);
    set(ImGuiCol_TabHovered, 243, 245, 248);
    set(ImGuiCol_TabSelected, 253, 253, 254);
    set(ImGuiCol_TabDimmed, 233, 236, 241);
    set(ImGuiCol_TabDimmedSelected, 253, 253, 254);
    set(ImGuiCol_Separator, 15, 23, 42, 0.13f);
    set(ImGuiCol_SeparatorHovered, 37, 99, 235, 0.60f);
    set(ImGuiCol_SeparatorActive, 37, 99, 235);
    set(ImGuiCol_ScrollbarBg, 0, 0, 0, 0.0f);
    set(ImGuiCol_ScrollbarGrab, 15, 23, 42, 0.20f);
    set(ImGuiCol_ScrollbarGrabHovered, 15, 23, 42, 0.32f);
    set(ImGuiCol_ScrollbarGrabActive, 15, 23, 42, 0.42f);
    set(ImGuiCol_ResizeGrip, 15, 23, 42, 0.08f);
    set(ImGuiCol_ResizeGripHovered, 37, 99, 235, 0.50f);
    set(ImGuiCol_ResizeGripActive, 37, 99, 235, 0.90f);
    set(ImGuiCol_TableHeaderBg, 238, 241, 245);
    set(ImGuiCol_TableBorderStrong, 15, 23, 42, 0.14f);
    set(ImGuiCol_TableBorderLight, 15, 23, 42, 0.08f);
    set(ImGuiCol_TableRowBgAlt, 15, 23, 42, 0.025f);
    set(ImGuiCol_PlotHistogram, 37, 99, 235);
    set(ImGuiCol_TextSelectedBg, 37, 99, 235, 0.25f);
    set(ImGuiCol_DockingPreview, 37, 99, 235, 0.35f);
    set(ImGuiCol_DockingEmptyBg, 243, 245, 248);
  }

  // #104: UI scale. It multiplies the style sizes set above and the default
  // font, so menus, panels and tooltips grow together. Graph node labels are
  // deliberately not affected: they are drawn in world space and scale with the
  // canvas zoom, which is the canvas's own scale control.
  const float scale = view().ui_scale;
  ImGui::GetIO().FontGlobalScale = scale;
  s.ScaleAllSizes(scale);
  // Keyboard focus ring (#104). ImGuiCol_NavCursor is the 1.91.4 name; the
  // vendored header keeps ImGuiCol_NavHighlight as an alias for older callers.
  s.Colors[ImGuiCol_NavCursor] = s.Colors[ImGuiCol_CheckMark];
}

void App::enter_subgraph(uint32_t graph_index) {
  const ir::Model* m = session().model();
  if (m == nullptr || graph_index >= m->graphs.size()) return;
  view().selected_display = -1;
  view().selected_value = -1;
  view().animating = false;
  session().push_graph(graph_index);
}

void App::leave_subgraph() {
  if (session().graph_stack().empty()) return;
  view().selected_display = -1;
  view().selected_value = -1;
  view().animating = false;
  session().pop_graph();
}

// #104: re-apply the theme so a UI-scale edit takes effect in the same frame.
// The theme owns every style size, so one call is the whole apply step; a
// separate scale path would be a second place for the sizes to drift.
void App::apply_ui_scale() { apply_theme(view().dark_theme); }

}  // namespace netvis
