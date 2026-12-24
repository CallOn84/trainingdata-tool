#include "LabelStage.h"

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

const char* const kLabelAdapters[] = {"maia3", "lc0-bindings", "stockfish"};
const size_t kLabelAdapterCount = sizeof(kLabelAdapters) / sizeof(kLabelAdapters[0]);

namespace {

// Options of the labeller that the tool sets itself. Giving one after "--"
// would silently change what the tool believes it is running.
const char* const kReservedOptions[] = {"--pgn",     "--out",    "--adapter",
                                        "--worker",  "--workers", "--max-games",
                                        "--weights", "--engine",  "--checkpoint",
                                        "--model"};

constexpr size_t kMaxWorkers = 64;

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

bool IsAdapter(const std::string& name) {
  for (size_t i = 0; i < kLabelAdapterCount; ++i) {
    if (name == kLabelAdapters[i]) return true;
  }
  return false;
}

std::string AdapterList() {
  std::string list;
  for (size_t i = 0; i < kLabelAdapterCount; ++i) {
    if (i) list += ", ";
    list += kLabelAdapters[i];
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

// The folder that holds the evallabel package (PYTHONPATH must point there),
// found by walking up from @start to a folder that has evallabel/evallabel/cli.py.
std::string FindEvallabel(const fs::path& start) {
  if (start.empty()) return std::string();
  std::error_code error;
  fs::path folder = fs::absolute(start, error);
  while (!error && !folder.empty()) {
    const fs::path candidate = folder / "evallabel";
    std::error_code missing;  // a file that is not there is not a failure
    if (fs::is_regular_file(candidate / "evallabel" / "cli.py", missing)) {
      return candidate.string();
    }
    const fs::path parent = folder.parent_path();
    if (parent == folder) break;
    folder = parent;
  }
  return std::string();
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

}  // namespace

std::string DetectAdapter(const std::string& path, std::string* why) {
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
  if (gzip || EndsWith(name, ".pb")) return "lc0-bindings";
  *why = "cannot tell what '" + path +
         "' is: expected an lc0 net (.pb.gz), a Maia-3 checkpoint (.pt) or a "
         "Stockfish executable";
  return std::string();
}

LabelPlan PlanLabelling(const LabelRequest& request) {
  LabelPlan plan;
  if (!request.adapter.empty() && !IsAdapter(request.adapter)) {
    plan.error = "-eval-adapter must be one of " + AdapterList() + ", got '" +
                 request.adapter + "'.";
    return plan;
  }
  for (const std::string& arg : request.extra_args) {
    if (IsReserved(arg)) {
      plan.error = "'" + arg.substr(0, arg.find('=')) +
                   "' is set by the tool from -eval and the other -eval options, "
                   "so it cannot be given after '--'.";
      return plan;
    }
  }
  if (request.workers > kMaxWorkers) {
    plan.error = "-eval-workers must be from 1 to " + std::to_string(kMaxWorkers) + ".";
    return plan;
  }

  std::error_code ignored;
  const bool is_file = fs::is_regular_file(request.model, ignored);
  bool is_name = false;  // a Maia-3 model name, not a file
  if (is_file) {
    if (!request.adapter.empty()) {
      plan.adapter = request.adapter;
      plan.adapter_source = "from -eval-adapter";
    } else {
      std::string why;
      plan.adapter = DetectAdapter(request.model, &why);
      if (plan.adapter.empty()) {
        plan.error = why + ". Name the adapter with -eval-adapter (" + AdapterList() + ").";
        return plan;
      }
      plan.adapter_source = "from the file";
    }
  } else {
    const std::string lower = Lower(request.model);
    const bool maia_name = lower.rfind("maia3", 0) == 0;
    if (request.adapter == "maia3" || (request.adapter.empty() && maia_name)) {
      is_name = true;
      plan.adapter = "maia3";
      plan.adapter_source = request.adapter.empty() ? "from the model name" : "from -eval-adapter";
    } else {
      plan.error = "-eval: '" + request.model +
                   "' was not found. It must be a folder of eval shards, a "
                   "model file, or a Maia-3 model name such as maia3-79m.";
      return plan;
    }
  }

  plan.workers = request.workers;
  if (plan.workers == 0) {
    const size_t threads = std::max(1u, std::thread::hardware_concurrency());
    // Maia-3 loses speed when several copies share one GPU; the lc0 and
    // Stockfish adapters need about one process per two hardware threads
    // (measured: lc0-bindings 6 processes, Stockfish 6 processes of 2 engines
    // on a 6 core, 12 thread CPU).
    plan.workers = plan.adapter == "maia3" ? 1 : std::max<size_t>(1, threads / 2);
    plan.workers = std::min(plan.workers, kMaxWorkers);
  }

  plan.work_dir = request.work_dir;
  if (plan.work_dir.empty()) {
    plan.work_dir = "eval-" + fs::path(request.pgn).stem().string() + "-" + plan.adapter;
  }

  plan.evallabel_folder = FindEvallabel(request.program_folder);
  if (plan.evallabel_folder.empty()) plan.evallabel_folder = FindEvallabel(fs::current_path(ignored));
  std::string python_path;
  if (!plan.evallabel_folder.empty()) python_path = plan.evallabel_folder;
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
  if (plan.adapter == "lc0-bindings") {
    model_args = {"--weights", model_file};
  } else if (plan.adapter == "stockfish") {
    // About one engine per hardware thread; two per process.
    model_args = {"--engine", model_file, "--engines", "2"};
  } else if (is_name) {
    model_args = {"--model", model_file};
  } else {
    model_args = {"--checkpoint", model_file};
  }

  const std::string python = request.python.empty() ? DefaultPython() : request.python;
  for (size_t worker = 0; worker < plan.workers; ++worker) {
    ChildSpec spec;
    spec.args = {python,  "-m",    "evallabel.cli", "label",
                 "--pgn", request.pgn, "--out",     plan.work_dir,
                 "--adapter", plan.adapter};
    spec.args.insert(spec.args.end(), model_args.begin(), model_args.end());
    if (request.max_games >= 0) {
      spec.args.push_back("--max-games");
      spec.args.push_back(std::to_string(request.max_games));
    }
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

int RunLabelling(const LabelPlan& plan) {
  std::error_code error;
  fs::create_directories(plan.work_dir, error);
  if (error) {
    std::cerr << "Cannot create '" << plan.work_dir << "': " << error.message() << std::endl;
    return 1;
  }
  std::cout << "Labelling with the " << plan.adapter << " adapter (" << plan.adapter_source
            << "): " << plan.workers << (plan.workers == 1 ? " process" : " processes")
            << ", shards in '" << plan.work_dir << "'." << std::endl;
  if (plan.evallabel_folder.empty()) {
    std::cout << "Note: no evallabel folder found next to the tool or the current "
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
    std::cout << "Labelling finished in " << FormatDuration(seconds) << "." << std::endl;
    return 0;
  }
  std::cerr << "Labelling stopped after " << FormatDuration(seconds) << ": process "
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
    // The labeller ended with an error of its own: running it again fails the same way.
    std::cerr << "Fix the cause (shown above or in that log), then run the same command again to carry on.";
  } else {
    std::cerr << "Run the same command again to carry on.";
  }
  std::cerr << std::endl;
  return result.exit_code >= 1 && result.exit_code <= 255 ? result.exit_code : 1;
}
