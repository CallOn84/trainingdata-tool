#include "ConvertReport.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <deque>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

ReportSink::ReportSink(const std::string& log_path)
    : log_path_(log_path), log_(log_path, std::ios::out | std::ios::trunc) {
  if (!log_) {
    throw std::runtime_error("Cannot open the error log '" + log_path + "'.");
  }
}

void ReportSink::Line(const std::string& text) {
  std::lock_guard<std::mutex> lock(mutex_);
  std::cout << text << std::endl;
}

void ReportSink::Problem(const std::string& text) {
  std::lock_guard<std::mutex> lock(mutex_);
  std::cout << text << std::endl;
  log_ << text << std::endl;  // flushed, so a killed run keeps its log
  ++problems_;
}

std::string format_time_left(double seconds) {
  std::ostringstream out;
  out << "~";
  if (seconds < 60.0) {
    out << std::max(1, static_cast<int>(seconds + 0.5)) << " s";
  } else {
    const long minutes = std::lround(seconds / 60.0);
    if (minutes < 60) {
      out << minutes << " min";
    } else if (minutes < 48 * 60) {
      out << minutes / 60 << " h " << std::setw(2) << std::setfill('0')
          << minutes % 60 << " min";
    } else {
      const long hours = std::lround(seconds / 3600.0);
      out << hours / 24 << " d " << hours % 24 << " h";
    }
  }
  out << " left";
  return out.str();
}

std::string format_progress(uint64_t finished, int64_t total,
                            double games_per_second) {
  std::ostringstream out;
  out << finished;
  // A count below what is already done means the estimate is wrong; show
  // no percentage then.
  const bool known = total > 0 && finished <= static_cast<uint64_t>(total);
  if (known) {
    out << " / " << total << " games (" << std::fixed << std::setprecision(1)
        << 100.0 * static_cast<double>(finished) / static_cast<double>(total)
        << "%)";
  } else {
    out << " games";
  }
  if (games_per_second > 0.0) {
    out << ", " << static_cast<long>(games_per_second + 0.5) << " games/s";
    if (known && finished < static_cast<uint64_t>(total)) {
      out << ", "
          << format_time_left(static_cast<double>(total - finished) /
                              games_per_second);
    }
  }
  return out.str();
}

int64_t count_games_in_pgn(const std::string& path,
                           const std::atomic<bool>& stop) {
  std::FILE* file = std::fopen(path.c_str(), "rb");
  if (!file) return -1;
  constexpr std::string_view kMarker = "\n[Event ";
  constexpr size_t kBlock = 4 << 20;
  // The first line of the file has no newline before it.
  std::string window = "\n";
  std::vector<char> block(kBlock);
  int64_t games = 0;
  while (true) {
    if (stop) {
      std::fclose(file);
      return -1;
    }
    const size_t got = std::fread(block.data(), 1, block.size(), file);
    if (got == 0) break;
    // The marker can start in the end of the last block, so the last bytes of
    // it stay in front of the new one. They are too short to hold a marker.
    window.append(block.data(), got);
    size_t pos = 0;
    while ((pos = window.find(kMarker, pos)) != std::string::npos) {
      ++games;
      pos += kMarker.size();
    }
    const size_t keep = std::min(window.size(), kMarker.size() - 1);
    window.erase(0, window.size() - keep);
  }
  std::fclose(file);
  return games;
}

ProgressMonitor::ProgressMonitor(ReportSink& sink, const std::string& pgn_path,
                                 const std::atomic<size_t>& finished,
                                 int64_t max_games,
                                 std::chrono::milliseconds interval,
                                 std::function<std::string()> every_minute,
                                 const std::atomic<size_t>* skipped)
    : sink_(sink),
      finished_(finished),
      skipped_(skipped),
      max_games_(max_games),
      interval_(interval),
      every_minute_(std::move(every_minute)) {
  counter_ = std::thread([this, pgn_path] {
    const int64_t count = count_games_in_pgn(pgn_path, stop_counting_);
    if (count >= 0) counted_ = std::min(count, max_games_);
  });
  reporter_ = std::thread([this] { Run(); });
}

ProgressMonitor::~ProgressMonitor() { Stop(); }

void ProgressMonitor::Stop() {
  stop_counting_ = true;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    stop_ = true;
  }
  wake_.notify_all();
  if (counter_.joinable()) counter_.join();
  if (reporter_.joinable()) reporter_.join();
}

void ProgressMonitor::Run() {
  using Clock = std::chrono::steady_clock;
  const auto window = std::chrono::seconds(60);
  std::deque<std::pair<Clock::time_point, size_t>> samples;
  samples.emplace_back(Clock::now(), 0);
  auto last_extra = Clock::now();

  std::unique_lock<std::mutex> lock(mutex_);
  while (!wake_.wait_for(lock, interval_, [this] { return stop_; })) {
    const auto now = Clock::now();
    const size_t done = finished_;
    samples.emplace_back(now, done);
    while (samples.size() > 2 && now - samples[1].first >= window) {
      samples.pop_front();
    }
    const double seconds =
        std::chrono::duration<double>(now - samples.front().first).count();
    const double speed =
        seconds > 0.0
            ? static_cast<double>(done - samples.front().second) / seconds
            : 0.0;
    const size_t shown = done + (skipped_ ? skipped_->load() : 0);
    sink_.Line(format_progress(shown, counted_, speed));
    if (every_minute_ && now - last_extra >= window) {
      last_extra = now;
      sink_.Line(every_minute_());
    }
  }
}
