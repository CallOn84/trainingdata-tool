#ifndef TRAININGDATA_TOOL_CONVERTREPORT_H
#define TRAININGDATA_TOOL_CONVERTREPORT_H

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <functional>
#include <mutex>
#include <string>
#include <thread>

// Everything the converter tells the person while it runs: progress lines and
// one line for every game that had to be cut short. Problem lines also go to a
// log file, so they can be read again after the console is gone.
//
// All methods can be called from several threads; lines never mix.
class ReportSink {
 public:
  // Creates (or empties) the log file. Throws std::runtime_error when it
  // cannot be opened, so a bad path stops the run before any work is done.
  explicit ReportSink(const std::string& log_path);

  // Prints a line to the console.
  void Line(const std::string& text);
  // Prints a line to the console and adds it to the log file.
  void Problem(const std::string& text);

  // Number of problem lines so far.
  size_t problems() const { return problems_; }
  const std::string& log_path() const { return log_path_; }

 private:
  const std::string log_path_;
  std::mutex mutex_;
  std::ofstream log_;
  std::atomic<size_t> problems_{0};
};

// "~45 s left", "~28 min left", "~2 h 05 min left" or "~3 d 4 h left".
std::string format_time_left(double seconds);

// One progress line, such as
// "366000 / 1430294 games (25.6%), 550 games/s, ~32 min left".
// @total is negative while the games are not counted yet; then the line has no
// percentage and no time left. @games_per_second of 0 leaves out the speed.
std::string format_progress(uint64_t finished, int64_t total,
                            double games_per_second);

// Counts the games of a PGN file: the lines that start with "[Event ". It is
// an estimate for the progress line and never decides how many games are read.
// Returns -1 when @stop is set before the end of the file, or when the file
// cannot be read.
int64_t count_games_in_pgn(const std::string& path,
                           const std::atomic<bool>& stop);

// Prints a progress line every @interval while the games of one PGN are
// converted. The speed is the average of the last minute, so it follows what
// the converter does now. A second thread counts the games in the file to give
// a percentage and a time left; until it is done the line shows only the count
// and the speed. Stops when destroyed.
class ProgressMonitor {
 public:
  // @max_games is the cap on games for this file (the count never exceeds it).
  // @every_minute, when set, returns an extra line that is printed about once a
  // minute, for example the eval label statistics.
  // @skipped, when set, counts games that need no work because an earlier run
  // finished them. They count towards the percentage but not towards the speed.
  ProgressMonitor(ReportSink& sink, const std::string& pgn_path,
                  const std::atomic<size_t>& finished, int64_t max_games,
                  std::chrono::milliseconds interval,
                  std::function<std::string()> every_minute = nullptr,
                  const std::atomic<size_t>* skipped = nullptr);
  ~ProgressMonitor();
  ProgressMonitor(const ProgressMonitor&) = delete;
  ProgressMonitor& operator=(const ProgressMonitor&) = delete;

  // Stops both threads. Safe to call twice.
  void Stop();

 private:
  void Run();

  ReportSink& sink_;
  const std::atomic<size_t>& finished_;
  const std::atomic<size_t>* skipped_;
  const int64_t max_games_;
  const std::chrono::milliseconds interval_;
  std::function<std::string()> every_minute_;

  std::atomic<int64_t> counted_{-1};
  std::atomic<bool> stop_counting_{false};
  std::thread counter_;

  std::mutex mutex_;
  std::condition_variable wake_;
  bool stop_ = false;
  std::thread reporter_;
};

#endif
