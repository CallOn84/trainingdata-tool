#include "chess/position.h"
#include "pgn.h"
#include "polyglot_lib.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <filesystem>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <vector>

#include "ChildProcess.h"
#include "ConvertReport.h"
#include "PGNGame.h"
#include "AnnotationShards.h"
#include "AnnotateStage.h"
#include "TrainingDataWriter.h"

constexpr size_t kDefaultFilesPerDir = 10000;
// With no --max-games-to-convert the limit is this, which no input reaches. It
// is a cap, never a target.
constexpr int64_t kNoGameLimit = (std::numeric_limits<int64_t>::max)();
// How often a progress line is printed. Fixed, not an option.
constexpr std::chrono::milliseconds kProgressInterval(10000);
const char *kDefaultBadMoveLog = "bad_moves.log";

inline bool file_exists(const std::string &name) {
  auto s = std::filesystem::status(name);
  return std::filesystem::is_regular_file(s);
}

struct AnnotationSettings {
  AnnotationShards *shards = nullptr;  // null when --annotate is not used
  float alpha = 0.5f;
  // Set while the tool runs the annotation stage itself: before a game is
  // converted, wait until the shard that holds its annotations is finished.
  AnnotationRun *run = nullptr;
};

// How often the tool looks for new shards while it waits for one.
constexpr std::chrono::milliseconds kShardPoll(500);

std::string format_annotation_stats(const AnnotationShards &shards) {
  const AnnotationStats stats = shards.stats();
  std::ostringstream out;
  out << "Annotations: " << stats.games_applied << " games applied, "
      << stats.games_fallback() << " kept the one-hot record (no record "
      << stats.games_no_record << ", ply count "
      << stats.games_ply_count_mismatch << ", move hash "
      << stats.games_hash_mismatch << ", bad index " << stats.games_bad_index
      << "); invalid groups: policy " << stats.invalid_policy << ", root "
      << stats.invalid_root << ", played " << stats.invalid_played << ", best "
      << stats.invalid_best << ".";
  return out.str();
}

// One line that says which game was cut short, why, and where to find it.
// @game_index is the number of the game's output file (and of its record in
// the annotation shards), counting from 0.
std::string format_problem(size_t game_index, const std::string &pgn_file_name,
                           const PGNGame &game, const GameProblem &problem) {
  std::ostringstream out;
  out << "Game " << game_index << " cut short at ply " << problem.ply << " ("
      << problem.positions_kept << " positions kept): ";
  out << (problem.kind == GameProblem::Kind::kIllegalMove
              ? "illegal move"
              : "move not matched by lc0")
      << " \"" << problem.san << "\" [";
  out << std::filesystem::path(pgn_file_name).filename().string() << " line "
      << problem.line << "; " << game.white << " v " << game.black << ", "
      << game.date << ", " << game.site << "]";
  return out.str();
}

// What a call of convert_games did, for the lines printed at its end.
struct ConvertSummary {
  size_t games_read = 0;
  size_t skipped = 0;  // in directories that an earlier run finished
  size_t without_positions = 0;
  size_t cut_short = 0;
  size_t threads = 1;
  double seconds = 0.0;
};

void print_summary(ReportSink &sink, const AnnotationSettings &annotation,
                   const ConvertSummary &summary) {
  const size_t converted = summary.games_read - summary.skipped;
  std::ostringstream line;
  line << "Finished writing " << converted << " games";
  if (summary.seconds > 0.0 && converted > 0) {
    line << " in " << static_cast<int>(summary.seconds + 0.5) << " s ("
         << static_cast<int>(converted / summary.seconds) << " games/s, "
         << summary.threads << (summary.threads == 1 ? " thread" : " threads")
         << ")";
  }
  line << ".";
  sink.Line(line.str());
  if (summary.skipped > 0) {
    sink.Line(std::to_string(summary.skipped) +
              " more games were already in finished directories from an "
              "earlier run and were not converted again.");
  }
  if (summary.without_positions > 0) {
    sink.Line(std::to_string(summary.without_positions) +
              " of them had no positions and got no file, so their numbers "
              "are skipped.");
  }
  if (summary.cut_short > 0) {
    sink.Line("Games cut short by a bad move: " +
              std::to_string(summary.cut_short) + ". Each one is listed in " +
              sink.log_path() + ".");
  } else {
    sink.Line("No game was cut short.");
  }
  if (annotation.shards) sink.Line(format_annotation_stats(*annotation.shards));
}

// A game waiting for a worker, with its position in the input PGN.
struct GameJob {
  size_t id = 0;
  PGNGame game;
};

// A queue between the thread that reads the PGN and the workers. Push waits
// while the queue is full, so a slow disk cannot make the reader run far ahead
// and fill the memory with parsed games.
class JobQueue {
 public:
  explicit JobQueue(size_t capacity) : capacity_(capacity) {}

  // Returns false when the queue was aborted; the job is dropped then.
  bool Push(GameJob&& job) {
    std::unique_lock<std::mutex> lock(mutex_);
    not_full_.wait(lock, [&] { return aborted_ || jobs_.size() < capacity_; });
    if (aborted_) return false;
    jobs_.push_back(std::move(job));
    not_empty_.notify_one();
    return true;
  }

  // Returns nothing when the queue was aborted, or closed and is empty.
  std::optional<GameJob> Pop() {
    std::unique_lock<std::mutex> lock(mutex_);
    not_empty_.wait(lock, [&] { return aborted_ || closed_ || !jobs_.empty(); });
    if (aborted_ || jobs_.empty()) return std::nullopt;
    std::optional<GameJob> job(std::move(jobs_.front()));
    jobs_.pop_front();
    not_full_.notify_one();
    return job;
  }

  // No more jobs will be pushed. Workers finish the jobs that are queued.
  void Close() {
    std::lock_guard<std::mutex> lock(mutex_);
    closed_ = true;
    not_empty_.notify_all();
  }

  // Drops the queued jobs and wakes everybody up.
  void Abort() {
    std::lock_guard<std::mutex> lock(mutex_);
    aborted_ = true;
    jobs_.clear();
    not_empty_.notify_all();
    not_full_.notify_all();
  }

 private:
  const size_t capacity_;
  std::mutex mutex_;
  std::condition_variable not_empty_;
  std::condition_variable not_full_;
  std::deque<GameJob> jobs_;
  bool closed_ = false;
  bool aborted_ = false;
};

// Converts the games of one PGN. One thread reads the file, @threads workers
// turn games into chunks, add the --annotate annotations and write the gzip files. The
// file of a game is named after the game's position in the input, so the output
// does not depend on the number of threads or on which worker finishes first.
// With one thread everything happens on the calling thread.
//
// Games in a directory that an earlier run finished are read but not converted
// again.
//
// @first_file_index is the number of games read from earlier input files.
// At most @max_games games are read from the file. Returns the number of games
// read from this file, @skipped_games of them without work.
size_t convert_games(const std::string &pgn_file_name, Options options,
                     TrainingDataWriter &writer, const AnnotationSettings &annotation,
                     ReportSink &sink, size_t threads, size_t first_file_index,
                     int64_t max_games, size_t *skipped_games) {
  const auto start_time = std::chrono::steady_clock::now();
  std::atomic<size_t> finished{0};
  std::atomic<size_t> skipped{0};
  std::atomic<size_t> without_positions{0};
  std::atomic<size_t> cut_short{0};

  auto process = [&](const GameJob &job) {
    GameProblem problem;
    auto chunks = job.game.getChunks(options, &problem);
    if (problem.kind != GameProblem::Kind::kNone) {
      ++cut_short;
      sink.Problem(format_problem(first_file_index + job.id, pgn_file_name,
                                  job.game, problem));
    }
    if (annotation.shards) {
      annotation.shards->Apply(static_cast<uint32_t>(job.id), chunks, annotation.alpha);
    }
    if (!writer.WriteGame(first_file_index + job.id, chunks)) {
      ++without_positions;
    }
    writer.GameDone(first_file_index + job.id);
    ++finished;
  };

  // Prints a progress line every few seconds, until the function ends.
  ProgressMonitor monitor(
      sink, pgn_file_name, finished, max_games, kProgressInterval,
      annotation.shards ? std::function<std::string()>([&annotation] {
        return format_annotation_stats(*annotation.shards);
      })
                  : nullptr,
      &skipped);

  JobQueue queue(threads * 16);
  std::mutex error_mutex;
  std::exception_ptr error;
  std::vector<std::thread> workers;
  if (threads > 1) {
    for (size_t i = 0; i < threads; ++i) {
      workers.emplace_back([&] {
        while (std::optional<GameJob> job = queue.Pop()) {
          try {
            process(*job);
          } catch (...) {
            {
              std::lock_guard<std::mutex> lock(error_mutex);
              if (!error) error = std::current_exception();
            }
            queue.Abort();  // stops the reader and the other workers
            return;
          }
        }
      });
    }
  }
  auto join_workers = [&] {
    queue.Close();
    for (std::thread &worker : workers) worker.join();
    workers.clear();
  };

  size_t game_count = 0;
  pgn_t pgn[1];
  pgn_open(pgn, pgn_file_name.c_str());
  try {
    for (; pgn_next_game(pgn) && static_cast<int64_t>(game_count) < max_games;
         ++game_count) {
      // The game has to be read even when it is skipped: reading its moves is
      // what moves the PGN reader on to the next game.
      GameJob job{game_count, PGNGame(pgn)};
      if (writer.IsFinished(first_file_index + game_count)) {
        ++skipped;
        continue;
      }
      if (annotation.run) {
        // The reader waits here while the workers finish what is queued.
        annotation.shards->WaitFor(static_cast<uint32_t>(job.id), kShardPoll, [&] {
          if (!annotation.run->finished()) return false;
          // A failed run must not turn the games it did not reach into
          // one-hot records.
          if (annotation.run->Wait() != 0) {
            throw std::runtime_error(
                "Conversion stopped with the annotation stage. Finished "
                "directories are kept.");
          }
          return true;
        });
      }
      if (threads > 1) {
        if (!queue.Push(std::move(job))) break;  // a worker failed
      } else {
        process(job);
      }
    }
  } catch (...) {
    queue.Abort();
    join_workers();
    pgn_close(pgn);
    throw;
  }
  join_workers();
  pgn_close(pgn);
  monitor.Stop();
  if (error) std::rethrow_exception(error);

  ConvertSummary summary;
  summary.games_read = game_count;
  summary.skipped = skipped;
  summary.without_positions = without_positions;
  summary.cut_short = cut_short;
  summary.threads = threads;
  summary.seconds = std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - start_time)
                        .count();
  *skipped_games = skipped;
  print_summary(sink, annotation, summary);
  return game_count;
}

// Returns the value that follows the option at @idx and moves @idx onto it, or
// null with a message when the command line ends there.
const char *option_value(int argc, char *argv[], int &idx) {
  if (idx + 1 >= argc) {
    std::cerr << argv[idx] << " needs a value." << std::endl;
    return nullptr;
  }
  return argv[++idx];
}

// Reads a whole number from @min to @max. Returns false for anything else,
// including signs, spaces and numbers too big to represent.
bool parse_whole_number(const char *text, unsigned long long min,
                        unsigned long long max, unsigned long long *out) {
  if (!std::isdigit(static_cast<unsigned char>(text[0]))) return false;
  char *end = nullptr;
  const unsigned long long value = std::strtoull(text, &end, 10);
  if (*end != '\0' || value < min || value > max) return false;
  *out = value;
  return true;
}

// True when @arg is the short or the long spelling of an option.
bool is_option(const char *arg, const char *short_name, const char *long_name) {
  return 0 == std::strcmp(short_name, arg) || 0 == std::strcmp(long_name, arg);
}

void print_usage(std::ostream &out) {
  out << "Usage: trainingdata-tool [options] games.pgn [more.pgn ...]\n"
         "\n"
         "Converts PGN games to lc0 V6 training data, one gzip file per game in\n"
         "supervised-<n>/ in the current directory, or packed into\n"
         "supervised-<n>.tar with --extension tar. A directory or tar is given\n"
         "that name only when it is complete, so running the same command again\n"
         "in the same folder carries on after the last complete one.\n"
         "\n"
         "Options:\n"
         "  -a, --annotate <engine or folder>\n"
         "                           Add engine annotations to the training data.\n"
         "                           Needs exactly one input PGN.\n"
         "                           An engine (an lc0 net .pb.gz, a Maia-3\n"
         "                           checkpoint .pt or name such as maia3-79m, or a\n"
         "                           Stockfish executable): the tool runs annotate/,\n"
         "                           writing shards to the folder\n"
         "                           annotate-<pgn name>-<engine name> in the current\n"
         "                           directory (about 190 GB for 14 million games),\n"
         "                           and converts each shard as it is finished. Run\n"
         "                           the same command again to carry on.\n"
         "                           A folder: use the finished shards in it (made\n"
         "                           earlier from the same PGN).\n"
         "  --annotate-alpha <0 to 1>\n"
         "                           Weight of the played move in the policy target\n"
         "                           (default 0.5).\n"
         "  --annotate-layer <name>  With an engine: auto-detect (default), maia3, lc0\n"
         "                           or stockfish.\n"
         "  --annotate-workers <1 to 64>\n"
         "                           With an engine: annotation processes. Default:\n"
         "                           1 for maia3, else half the hardware threads.\n"
         "  --                       Everything after it goes to annotate/, for\n"
         "                           example: -- --batch-size 128 --depth 2\n"
         "  -t, --threads <1 to 256> Worker threads (default: all hardware threads).\n"
         "  -l, --log <file>         Where to list games cut short by a bad move\n"
         "                           (default bad_moves.log).\n"
         "  -e, --extension <gz or tar>\n"
         "                           gz (default) writes folders of .gz files. tar\n"
         "                           packs each folder into one uncompressed .tar,\n"
         "                           which lczero-training reads more efficiently.\n"
         "  --files-per-dir <number> Games per output directory or tar (default\n"
         "                           10000).\n"
         "  -v, --verbose            Verbose mode; runs on one thread.\n"
         "  -h, --help               Show this text.\n"
         "\n"
         "Legacy options, kept from the original tool and not needed for normal\n"
         "use:\n"
         "  --lichess-mode            Take the value target from Stockfish evaluations\n"
         "                           in Lichess PGN comments. Cannot be combined with\n"
         "                           --annotate.\n"
         "  --max-games-to-convert <number>\n"
         "                           Stop after this many games from each input PGN.\n";
}

// Everything that changes what the files hold, written to the run file so that
// a folder is only carried on with the same settings.
std::string format_run_settings(const Options &options,
                                const AnnotationSettings &annotation, size_t files_per_dir,
                                ChunkExtension extension, int64_t max_games,
                                const std::vector<std::string> &inputs) {
  std::ostringstream settings;
  settings << "files-per-dir " << files_per_dir << "\n"
           << "lichess-mode " << (options.lichess_mode ? 1 : 0) << "\n"
           << "max-games-to-convert ";
  if (max_games == kNoGameLimit) {
    settings << "none";
  } else {
    settings << max_games;
  }
  settings << "\n";
  if (annotation.shards) {
    settings << "annotate-alpha " << annotation.alpha << "\n";
  } else {
    settings << "annotate-alpha none\n";
  }
  // Left out for gz, so folders made before this option can be carried on.
  if (extension == ChunkExtension::kTar) settings << "extension tar\n";
  for (const std::string &input : inputs) {
    std::error_code size_error;
    const auto size = std::filesystem::file_size(input, size_error);
    settings << "input " << std::filesystem::path(input).filename().string()
             << " " << (size_error ? 0 : static_cast<uint64_t>(size)) << "\n";
  }
  return settings.str();
}

// Says what an earlier run left in the folder, when it left anything.
void print_resume_note(const TrainingDataWriter::PrepareResult &prepared,
                       ChunkExtension extension) {
  const char *finished =
      extension == ChunkExtension::kTar ? ".tar files" : "directories";
  if (prepared.finished == 0 && prepared.removed == 0) return;
  std::cout << "Carrying on: " << prepared.finished
            << " finished " << finished << " found";
  if (prepared.finished > 0) {
    std::cout << " (" << prepared.first_finished << " to "
              << prepared.last_finished << ")";
  }
  std::cout << ", " << prepared.removed
            << " unfinished removed. Games in finished " << finished
            << " are not converted again."
            << std::endl;
}

int main(int argc, char *argv[]) {
  lczero::InitializeMagicBitboards();
  polyglot_init();
  Options options;
  AnnotationSettings annotation;
  size_t files_per_dir = kDefaultFilesPerDir;
  ChunkExtension extension = ChunkExtension::kGz;
  int64_t max_games = kNoGameLimit;
  std::string annotate_path;
  AnnotateRequest request;
  bool annotate_option_given = false;
  std::string log_path = kDefaultBadMoveLog;
  bool alpha_given = false;
  size_t threads = std::max(1u, std::thread::hardware_concurrency());
  for (int idx = 1; idx < argc; ++idx) {
    if (0 == std::strcmp("--", argv[idx])) break;
    if (is_option(argv[idx], "-h", "--help")) {
      print_usage(std::cout);
      return 0;
    }
  }
  std::vector<std::string> inputs;
  for (int idx = 1; idx < argc; ++idx) {
    const char *arg = argv[idx];
    unsigned long long number = 0;
    if (0 == std::strcmp("--", arg)) {
      for (++idx; idx < argc; ++idx) request.extra_args.push_back(argv[idx]);
      annotate_option_given = true;
    } else if (is_option(arg, "-v", "--verbose")) {
      std::cout << "Verbose mode ON" << std::endl;
      options.verbose = true;
    } else if (0 == std::strcmp("--lichess-mode", arg)) {
      std::cout << "Lichess mode ON" << std::endl;
      std::cout << "Note: --lichess-mode is a legacy option, kept from the "
                   "original tool."
                << std::endl;
      options.lichess_mode = true;
    } else if (0 == std::strcmp("--files-per-dir", arg)) {
      const char *value = option_value(argc, argv, idx);
      if (!value) return 1;
      if (!parse_whole_number(value, 1, UINT32_MAX, &number)) {
        std::cerr << "--files-per-dir must be a whole number of at least 1, got '"
                  << value << "'." << std::endl;
        return 1;
      }
      files_per_dir = static_cast<size_t>(number);
      std::cout << "Max files per directory set to: " << files_per_dir
                << std::endl;
    } else if (0 == std::strcmp("--max-games-to-convert", arg)) {
      const char *value = option_value(argc, argv, idx);
      if (!value) return 1;
      if (!parse_whole_number(value, 1, INT64_MAX, &number)) {
        std::cerr << "--max-games-to-convert must be a whole number of at least "
                     "1, got '"
                  << value << "'." << std::endl;
        return 1;
      }
      max_games = static_cast<int64_t>(number);
      std::cout << "Max games to convert set to: " << max_games << std::endl;
      std::cout << "Note: --max-games-to-convert is a legacy option; the tool "
                   "normally converts every game."
                << std::endl;
    } else if (is_option(arg, "-e", "--extension")) {
      const char *value = option_value(argc, argv, idx);
      if (!value) return 1;
      if (std::strcmp(value, "gz") == 0) {
        extension = ChunkExtension::kGz;
      } else if (std::strcmp(value, "tar") == 0) {
        extension = ChunkExtension::kTar;
      } else {
        std::cerr << "--extension must be gz or tar, got '" << value << "'."
                  << std::endl;
        return 1;
      }
    } else if (is_option(arg, "-l", "--log")) {
      const char *value = option_value(argc, argv, idx);
      if (!value) return 1;
      log_path = value;
    } else if (is_option(arg, "-t", "--threads")) {
      const char *value = option_value(argc, argv, idx);
      if (!value) return 1;
      if (!parse_whole_number(value, 1, 256, &number)) {
        std::cerr << "--threads must be a whole number from 1 to 256, got '"
                  << value << "'." << std::endl;
        return 1;
      }
      threads = static_cast<size_t>(number);
    } else if (is_option(arg, "-a", "--annotate")) {
      const char *value = option_value(argc, argv, idx);
      if (!value) return 1;
      annotate_path = value;
    } else if (0 == std::strcmp("--annotate-layer", arg)) {
      const char *value = option_value(argc, argv, idx);
      if (!value) return 1;
      // An empty name means the tool looks at the engine to choose.
      request.layer = std::strcmp(value, "auto-detect") == 0 ? "" : value;
      annotate_option_given = true;
    } else if (0 == std::strcmp("--annotate-workers", arg)) {
      const char *value = option_value(argc, argv, idx);
      if (!value) return 1;
      if (!parse_whole_number(value, 1, 64, &number)) {
        std::cerr << "--annotate-workers must be a whole number from 1 to 64, got '"
                  << value << "'." << std::endl;
        return 1;
      }
      request.workers = static_cast<size_t>(number);
      annotate_option_given = true;
    } else if (0 == std::strcmp("--annotate-alpha", arg)) {
      const char *value = option_value(argc, argv, idx);
      if (!value) return 1;
      char *end = nullptr;
      annotation.alpha = std::strtof(value, &end);
      if (end == value || *end != '\0' || !(annotation.alpha >= 0.0f) ||
          !(annotation.alpha <= 1.0f)) {
        std::cerr << "--annotate-alpha must be a number from 0 to 1, got '" << value
                  << "'." << std::endl;
        return 1;
      }
      alpha_given = true;
    } else if (arg[0] == '-' && arg[1] != '\0') {
      std::cerr << "Unknown option '" << arg
                << "'. Run with -h to list the options." << std::endl;
      return 1;
    } else {
      inputs.push_back(arg);
    }
  }
  if (inputs.empty()) {
    print_usage(std::cerr);
    return 1;
  }
  for (const std::string &input : inputs) {
    if (!file_exists(input)) {
      std::cerr << "Input file not found: " << input << std::endl;
      return 1;
    }
  }

  std::unique_ptr<AnnotationShards> owned_shards;
  std::unique_ptr<AnnotationRun> annotation_run;
  if (!annotate_path.empty()) {
    if (options.lichess_mode) {
      std::cerr << "--annotate cannot be combined with --lichess-mode: both set the "
                   "value targets."
                << std::endl;
      return 1;
    }
    if (inputs.size() != 1) {
      std::cerr << "--annotate needs exactly one input PGN, the file the annotations "
                   "were made from, but "
                << inputs.size() << " were given." << std::endl;
      return 1;
    }
    // A folder holds finished shards. Anything else is a model: the annotation
    // stage runs first and writes the shards the conversion then reads.
    std::string shard_folder = annotate_path;
    if (std::filesystem::is_directory(annotate_path)) {
      if (annotate_option_given) {
        std::cerr << "--annotate-layer, --annotate-workers and '--' apply only "
                     "when --annotate is an engine, and '"
                  << annotate_path << "' is a folder of shards." << std::endl;
        return 1;
      }
    } else {
      request.model = annotate_path;
      request.pgn = inputs[0];
      request.max_games = max_games == kNoGameLimit ? -1 : max_games;
      request.program_folder = ExecutableFolder(argv[0]);
      const AnnotatePlan plan = PlanAnnotation(request);
      if (!plan.error.empty()) {
        std::cerr << plan.error << std::endl;
        return 1;
      }
      shard_folder = plan.work_dir;
      annotation_run = std::make_unique<AnnotationRun>(plan);
      annotation_run->WaitUntilAccepted();
      if (annotation_run->finished() && annotation_run->Wait() != 0) {
        return annotation_run->Wait();
      }
      annotation.run = annotation_run.get();
    }
    try {
      owned_shards = std::make_unique<AnnotationShards>(shard_folder,
                                                        annotation.run != nullptr);
    } catch (const std::exception &e) {
      std::cerr << e.what() << std::endl;
      return 1;
    }
    if (annotation.run && owned_shards->shard_games() == 0) {
      std::cerr << "No manifest.json with \"shard_games\" in '" << shard_folder
                << "': the annotation stage did not write one." << std::endl;
      return 1;
    }
    annotation.shards = owned_shards.get();
    std::cout << "Annotations: ";
    if (annotation.run) {
      std::cout << "games are converted as their shards finish in '";
    } else {
      std::cout << owned_shards->shard_count() << " shards in '";
    }
    std::cout << shard_folder << "', alpha " << annotation.alpha << std::endl;
  } else if (alpha_given) {
    std::cerr << "--annotate-alpha needs --annotate." << std::endl;
    return 1;
  } else if (annotate_option_given) {
    std::cerr << "--annotate-layer, --annotate-workers and '--' need "
                 "--annotate with an engine."
              << std::endl;
    return 1;
  }

  if (options.verbose && threads > 1) {
    std::cout << "Verbose mode prints every move, so it runs on one thread."
              << std::endl;
    threads = 1;
  }
  std::cout << "Threads: " << threads << std::endl;

  // One writer for every input file, and file numbers keep counting up instead
  // of restarting at game_000000.gz for each PGN.
  TrainingDataWriter writer(files_per_dir, extension);
  const TrainingDataWriter::PrepareResult prepared = writer.Prepare(
      format_run_settings(options, annotation, files_per_dir, extension,
                          max_games, inputs));
  if (!prepared.error.empty()) {
    std::cerr << prepared.error << std::endl;
    return 1;
  }
  print_resume_note(prepared, extension);
  std::unique_ptr<ReportSink> sink;
  try {
    sink = std::make_unique<ReportSink>(log_path);
  } catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    return 1;
  }
  std::cout << "Games cut short by a bad move are listed here and in '"
            << log_path << "'." << std::endl;
  size_t games_before = 0;
  size_t games_converted = 0;
  try {
    for (const std::string &input : inputs) {
      if (options.verbose) {
        std::cout << "Opening \'" << input << "\'" << std::endl;
      }
      size_t skipped = 0;
      const size_t games = convert_games(input, options, writer, annotation, *sink,
                                         threads, games_before, max_games,
                                         &skipped);
      games_before += games;
      games_converted += games - skipped;
    }
    writer.Finish();
  } catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    return 1;
  }
  // The workers may still be on shards whose games were already converted.
  if (annotation.run) {
    const int status = annotation.run->Wait();
    if (status != 0) return status;
  }
  // A run that found everything finished converted nothing, and that is fine.
  if (annotation.shards && games_converted > 0 &&
      annotation.shards->stats().games_applied == 0) {
    std::cerr << "No game got annotations. Were the shards made from this PGN?"
              << std::endl;
    return 2;
  }
  return 0;
}
