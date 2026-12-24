#ifndef TRAININGDATA_TOOL_LABELSTAGE_H
#define TRAININGDATA_TOOL_LABELSTAGE_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "ChildProcess.h"

// The labelling stage started from the tool: with `-eval <model file>` the tool
// runs the Python program in evallabel/ over the PGN, one process per worker,
// and converts the shards it writes. These functions work out what to start
// and start it; the options themselves are read in main().

// The adapters of evallabel/.
extern const char* const kLabelAdapters[];
extern const size_t kLabelAdapterCount;

// Looks at a model file and says which adapter reads it: "lc0-bindings" for an
// lc0 net (.pb or .pb.gz, or any gzip file), "maia3" for a PyTorch checkpoint
// (.pt, .pth, .ckpt) and "stockfish" for an executable (Windows or Linux). The
// file name is not used for Stockfish, so a renamed engine is still found.
// Returns an empty string, with @why set, when the file is none of these.
std::string DetectAdapter(const std::string& path, std::string* why);

struct LabelRequest {
  // The value of -eval: a model file, or a Maia-3 model name such as
  // "maia3-79m" (downloaded by the maia3 package) when no such file exists.
  std::string model;
  // -eval-adapter, or empty to look at the file.
  std::string adapter;
  // -eval-python, or empty for "python" (Windows) or "python3".
  std::string python;
  // -eval-work, or empty for eval-<PGN name>-<adapter> in the current folder.
  std::string work_dir;
  // -eval-workers, or 0 for the default of the adapter.
  size_t workers = 0;
  // -max-games-to-convert, or a negative number for no limit.
  int64_t max_games = -1;
  std::string pgn;
  // Everything after "--" on the command line, handed to the labeller as is.
  std::vector<std::string> extra_args;
  // Where to look for the evallabel folder: the folder of this program.
  std::string program_folder;
};

struct LabelPlan {
  // Set when the request cannot be carried out; nothing else is filled in.
  std::string error;
  std::string adapter;
  // "from the file" or "from -eval-adapter", for the message that names it.
  std::string adapter_source;
  std::string work_dir;
  size_t workers = 1;
  // The folder to put on PYTHONPATH, empty when evallabel/ was not found.
  std::string evallabel_folder;
  std::vector<ChildSpec> children;
  std::vector<std::pair<std::string, std::string>> environment;
};

LabelPlan PlanLabelling(const LabelRequest& request);

// Runs the plan: creates the work folder, starts the workers and waits.
// Worker 0 writes to the console, the others to worker-<n>.log in the work
// folder. Returns 0 when every worker ended well, otherwise the exit code to
// give back, after saying what happened.
int RunLabelling(const LabelPlan& plan);

#endif  // TRAININGDATA_TOOL_LABELSTAGE_H
