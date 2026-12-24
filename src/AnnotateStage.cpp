#include "AnnotateStage.h"

#include "AnnotationShards.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <system_error>
#include <thread>

namespace fs = std::filesystem;

const char* const kLayers[] = {"maia3", "lc0", "stockfish"};
const size_t kLayerCount = sizeof(kLayers) / sizeof(kLayers[0]);

namespace {

// Options of the annotator that the tool sets itself. Giving one after "--"
// would silently change what the tool believes it is running.
const char* const kReservedOptions[] = {"--pgn",     "--out",    "--layer",
                                        "--worker",  "--workers", "--max-games",
                                        "--weights", "--engine",  "--checkpoint",
                                        "--model"};

constexpr size_t kMaxWorkers = 64;
// Games per shard in a new work folder. A game is converted when its shard is
// finished, so this is the step in which training files appear.
constexpr uint32_t kShardGames = 1000;
// Written by the annotator into the work folder once it has accepted it.
const char* const kAcceptedFile = "accepted";

std::string Lower(std::string text) {
  std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return text;
}

bool EndsWith(const std::string& text, const std::string& ending) {
  return text.size() >= ending.size() &&
         text.compare(text.size() - ending.size(), ending.size(), ending) == 0;
}

bool IsLayer(const std::string& name) {
  for (size_t i = 0; i < kLayerCount; ++i) {
    if (name == kLayers[i]) return true;
  }
  return false;
}

std::string LayerList() {
  std::string list;
  for (size_t i = 0; i < kLayerCount; ++i) {
    if (i) list += ", ";
    list += kLayers[i];
  }
  return list;
}

bool IsReserved(const std::string& arg) {
  const std::string name = arg.substr(0, arg.find('='));
  for (const char* reserved : kReservedOptions) {
    if (name == reserved) return true;
  }
  return false;
}

// The folder that holds the annotate package (PYTHONPATH must point there),
// found by walking up from @start to a folder that has annotate/annotate/cli.py.
std::string FindAnnotate(const fs::path& start) {
  if (start.empty()) return std::string();
  std::error_code error;
  fs::path folder = fs::absolute(start, error);
  while (!error && !folder.empty()) {
    const fs::path candidate = folder / "annotate";
    std::error_code missing;  // a file that is not there is not a failure
    if (fs::is_regular_file(candidate / "annotate" / "cli.py", missing)) {
      return candidate.string();
    }
    const fs::path parent = folder.parent_path();
    if (parent == folder) break;
    folder = parent;
  }
  return std::string();
}

// The engine's name for the work folder: the file name without the extensions
// of a net, checkpoint or program, so "net.pb.gz" gives "net".
std::string EngineName(const std::string& model) {
  std::string name = fs::path(model).filename().string();
  for (const std::string ending : {".gz", ".pb", ".pt", ".pth", ".ckpt", ".exe"}) {
    if (name.size() > ending.size() && EndsWith(Lower(name), ending)) {
      name.resize(name.size() - ending.size());
    }
  }
  return name;
}

std::string DefaultPython() {
#ifdef _WIN32
  return "python";
#else
  return "python3";
#endif
}

char PathListSeparator() {
#ifdef _WIN32
  return ';';
#else
  return ':';
#endif
}

std::string FormatDuration(double seconds) {
  const long long total = static_cast<long long>(seconds);
  char text[64];
  if (total >= 3600) {
    std::snprintf(text, sizeof(text), "%lld h %02lld min", total / 3600,
                  (total % 3600) / 60);
  } else if (total >= 60) {
    std::snprintf(text, sizeof(text), "%lld min %02lld s", total / 60, total % 60);
  } else {
    std::snprintf(text, sizeof(text), "%lld s", total);
  }
  return text;
}

int RunWorkers(const AnnotatePlan& plan) {
  std::error_code error;
  fs::create_directories(plan.work_dir, error);
  if (error) {
    std::cerr << "Cannot create '" << plan.work_dir << "': " << error.message() << std::endl;
    return 1;
  }
  std::cout << "Annotating with the " << plan.layer << " layer (" << plan.layer_source
            << "): " << plan.workers << (plan.workers == 1 ? " process" : " processes")
            << ", shards in '" << plan.work_dir << "'." << std::endl;
  if (plan.annotate_folder.empty()) {
    std::cout << "Note: no annotate folder found next to the tool or the current "
                 "folder, so python must find it through PYTHONPATH."
              << std::endl;
  }
  if (plan.workers > 1) {
    std::cout << "Progress lines come from process 0; the others write to '"
              << (fs::path(plan.work_dir) / "worker-<n>.log").string() << "'." << std::endl;
  }
  const auto started = std::chrono::steady_clock::now();
  const ChildResult result = RunChildren(plan.children, plan.environment);
  const double seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
  if (result.ok) {
    std::cout << "Annotation finished in " << FormatDuration(seconds) << "." << std::endl;
    return 0;
  }
  std::cerr << "Annotation stopped after " << FormatDuration(seconds) << ": process "
            << result.failed << " ";
  if (!result.message.empty()) {
    std::cerr << result.message;
  } else {
    std::cerr << "ended with exit code " << result.exit_code;
  }
  std::cerr << "." << std::endl;
  if (result.failed > 0 && !plan.children[result.failed].log_path.empty()) {
    std::cerr << "Its output is in '" << plan.children[result.failed].log_path << "'." << std::endl;
  }
  std::cerr << "Shards that were finished are kept. ";
  if (result.message.empty()) {
    // The annotator ended with an error of its own: running it again fails the same way.
    std::cerr << "Fix the cause (shown above or in that log), then run the same command again to carry on.";
  } else {
    std::cerr << "Run the same command again to carry on.";
  }
  std::cerr << std::endl;
  return result.exit_code >= 1 && result.exit_code <= 255 ? result.exit_code : 1;
}

}  // namespace

std::string DetectLayer(const std::string& path, std::string* why) {
  std::ifstream file(path, std::ios::binary);
  unsigned char head[4] = {0, 0, 0, 0};
  if (!file.read(reinterpret_cast<char*>(head), sizeof(head)) && file.gcount() < 2) {
    *why = "'" + path + "' cannot be read or is too short to be a model";
    return std::string();
  }
  const std::string name = Lower(fs::path(path).filename().string());
  const bool elf = head[0] == 0x7f && head[1] == 'E' && head[2] == 'L' && head[3] == 'F';
  const bool exe = head[0] == 'M' && head[1] == 'Z';
  if (elf || exe) return "stockfish";
  if (EndsWith(name, ".pt") || EndsWith(name, ".pth") || EndsWith(name, ".ckpt")) {
    return "maia3";
  }
  const bool gzip = head[0] == 0x1f && head[1] == 0x8b;
  if (gzip || EndsWith(name, ".pb")) return "lc0";
  *why = "cannot tell what '" + path +
         "' is: expected an lc0 net (.pb.gz), a Maia-3 checkpoint (.pt) or a "
         "Stockfish executable";
  return std::string();
}

AnnotatePlan PlanAnnotation(const AnnotateRequest& request) {
  AnnotatePlan plan;
  if (!request.layer.empty() && !IsLayer(request.layer)) {
    plan.error = "--annotate-layer must be one of " + LayerList() + ", got '" +
                 request.layer + "'.";
    return plan;
  }
  for (const std::string& arg : request.extra_args) {
    if (IsReserved(arg)) {
      plan.error = "'" + arg.substr(0, arg.find('=')) +
                   "' is set by the tool from --annotate and the other "
                   "--annotate options, so it cannot be given after '--'.";
      return plan;
    }
  }
  if (request.workers > kMaxWorkers) {
    plan.error = "--annotate-workers must be from 1 to " +
                 std::to_string(kMaxWorkers) + ".";
    return plan;
  }

  std::error_code ignored;
  const bool is_file = fs::is_regular_file(request.model, ignored);
  bool is_name = false;  // a Maia-3 model name, not a file
  if (is_file) {
    if (!request.layer.empty()) {
      plan.layer = request.layer;
      plan.layer_source = "from --annotate-layer";
    } else {
      std::string why;
      plan.layer = DetectLayer(request.model, &why);
      if (plan.layer.empty()) {
        plan.error = why + ". Name the layer with --annotate-layer (" + LayerList() + ").";
        return plan;
      }
      plan.layer_source = "auto-detected";
    }
  } else {
    const std::string lower = Lower(request.model);
    const bool maia_name = lower.rfind("maia3", 0) == 0;
    if (request.layer == "maia3" || (request.layer.empty() && maia_name)) {
      is_name = true;
      plan.layer = "maia3";
      plan.layer_source = request.layer.empty() ? "auto-detected" : "from --annotate-layer";
    } else {
      plan.error = "--annotate: '" + request.model +
                   "' was not found. It must be a folder of annotation shards, a "
                   "model file, or a Maia-3 model name such as maia3-79m.";
      return plan;
    }
  }

  plan.workers = request.workers;
  if (plan.workers == 0) {
    const size_t threads = std::max(1u, std::thread::hardware_concurrency());
    // Maia-3 loses speed when several copies share one GPU; the lc0 and
    // Stockfish layers need about one process per two hardware threads
    // (measured: lc0 6 processes, Stockfish 6 processes of 2 engines
    // on a 6 core, 12 thread CPU).
    plan.workers = plan.layer == "maia3" ? 1 : std::max<size_t>(1, threads / 2);
    plan.workers = std::min(plan.workers, kMaxWorkers);
  }

  plan.work_dir = "annotate-" + fs::path(request.pgn).stem().string() + "-" +
                  EngineName(request.model);

  plan.annotate_folder = FindAnnotate(request.program_folder);
  if (plan.annotate_folder.empty()) plan.annotate_folder = FindAnnotate(fs::current_path(ignored));
  std::string python_path;
  if (!plan.annotate_folder.empty()) python_path = plan.annotate_folder;
  if (const char* existing = std::getenv("PYTHONPATH")) {
    if (*existing) {
      if (!python_path.empty()) python_path += PathListSeparator();
      python_path += existing;
    }
  }
  if (!python_path.empty()) plan.environment.emplace_back("PYTHONPATH", python_path);
  plan.environment.emplace_back("PYTHONUNBUFFERED", "1");

  // The full path, so that an engine in the current folder is found on Linux
  // too (a bare name would be looked up on PATH).
  const std::string model_file = is_name ? request.model : fs::absolute(request.model, ignored).lexically_normal().string();
  std::vector<std::string> model_args;
  if (plan.layer == "lc0") {
    model_args = {"--weights", model_file};
  } else if (plan.layer == "stockfish") {
    // About one engine per hardware thread; two per process.
    model_args = {"--engine", model_file, "--engines", "2"};
  } else if (is_name) {
    model_args = {"--model", model_file};
  } else {
    model_args = {"--checkpoint", model_file};
  }

  const std::string python = DefaultPython();
  for (size_t worker = 0; worker < plan.workers; ++worker) {
    ChildSpec spec;
    spec.args = {python,  "-m",    "annotate.cli",
                 "--pgn", request.pgn, "--out",     plan.work_dir,
                 "--layer", plan.layer};
    spec.args.insert(spec.args.end(), model_args.begin(), model_args.end());
    if (request.max_games >= 0) {
      spec.args.push_back("--max-games");
      spec.args.push_back(std::to_string(request.max_games));
    }
    // A folder from an earlier run keeps the shard size it was started with.
    const uint32_t earlier = ReadShardGames(plan.work_dir);
    spec.args.push_back("--shard-games");
    spec.args.push_back(std::to_string(earlier ? earlier : kShardGames));
    spec.args.push_back("--workers");
    spec.args.push_back(std::to_string(plan.workers));
    spec.args.push_back("--worker");
    spec.args.push_back(std::to_string(worker));
    // After the defaults above, so that the person's options win.
    spec.args.insert(spec.args.end(), request.extra_args.begin(), request.extra_args.end());
    if (worker > 0) {
      spec.log_path = (fs::path(plan.work_dir) / ("worker-" + std::to_string(worker) + ".log")).string();
    }
    plan.children.push_back(std::move(spec));
  }
  return plan;
}

AnnotationRun::AnnotationRun(AnnotatePlan plan)
    : accepted_file_((fs::path(plan.work_dir) / kAcceptedFile).string()),
      state_(std::make_shared<State>()) {
  std::error_code ignored;
  fs::remove(accepted_file_, ignored);  // left by an earlier run
  thread_ = std::thread([plan = std::move(plan), state = state_] {
    state->status = RunWorkers(plan);
    state->finished = true;
  });
}

AnnotationRun::~AnnotationRun() {
  if (thread_.joinable()) thread_.detach();
}

void AnnotationRun::WaitUntilAccepted() const {
  std::error_code ignored;
  while (!finished() && !fs::exists(accepted_file_, ignored)) {
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
}

bool AnnotationRun::finished() const { return state_->finished; }

int AnnotationRun::Wait() {
  if (thread_.joinable()) thread_.join();
  return state_->status;
}
