#include "TrainingDataWriter.h"

#include <zlib.h>

#include <cctype>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <utility>

#ifdef __linux__
#include <fcntl.h>
#include <unistd.h>
#endif

namespace {

namespace fs = std::filesystem;

constexpr char kTmpSuffix[] = ".tmp";

// Flushes what is written on the file system that holds @path to disk. The
// rename that commits a directory must not reach the disk before the files in
// it do, or a power cut could leave a "finished" directory with cut-off files.
// Only done on Linux; elsewhere the operating system decides when to write.
void FlushFileSystem(const std::string& path) {
#ifdef __linux__
  const int fd = ::open(path.c_str(), O_RDONLY | O_DIRECTORY);
  if (fd >= 0) {
    ::syncfs(fd);
    ::close(fd);
  }
#else
  (void)path;
#endif
}

bool AllDigits(const std::string& text) {
  if (text.empty()) return false;
  for (char c : text) {
    if (!std::isdigit(static_cast<unsigned char>(c))) return false;
  }
  return true;
}

std::string ReadWholeFile(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  std::ostringstream text;
  text << in.rdbuf();
  return text.str();
}

}  // namespace

TrainingDataWriter::TrainingDataWriter(size_t files_per_directory,
                                       std::string directory_prefix)
    : max_files_per_directory(files_per_directory),
      dir_prefix(std::move(directory_prefix)) {}

std::string TrainingDataWriter::DirectoryName(size_t directory_index) const {
  return dir_prefix + std::to_string(directory_index);
}

TrainingDataWriter::PrepareResult TrainingDataWriter::Prepare(
    const std::string& settings) {
  PrepareResult result;
  const fs::path prefix_path(dir_prefix);
  fs::path parent = prefix_path.parent_path();
  if (parent.empty()) parent = ".";
  const std::string stem = prefix_path.filename().string();
  const fs::path run_file = parent / (stem + "run.txt");

  // The numbers of the directories that are there. A name is the prefix, a
  // number, and for an unfinished one ".tmp".
  std::vector<size_t> unfinished;
  if (fs::is_directory(parent)) {
    for (const auto& entry : fs::directory_iterator(parent)) {
      if (!entry.is_directory()) continue;
      std::string name = entry.path().filename().string();
      if (name.rfind(stem, 0) != 0) continue;
      name.erase(0, stem.size());
      bool tmp = false;
      const std::string suffix = kTmpSuffix;
      if (name.size() > suffix.size() &&
          name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0) {
        tmp = true;
        name.erase(name.size() - suffix.size());
      }
      if (!AllDigits(name) || name.size() > 18) continue;
      const size_t number = static_cast<size_t>(std::stoull(name));
      if (tmp) {
        unfinished.push_back(number);
      } else {
        finished_directories_.insert(number);
      }
    }
  }

  // With finished directories the run file must agree with this run. With none
  // there is nothing to protect, so the file is simply written again.
  bool write_run_file = true;
  if (fs::exists(run_file)) {
    std::string before = ReadWholeFile(run_file);
    // Earlier versions called this setting "eval-alpha".
    const size_t old_name = before.find("eval-alpha ");
    if (old_name != std::string::npos) before.replace(old_name, 4, "annotate");
    if (before == settings) {
      write_run_file = false;
    } else if (!finished_directories_.empty()) {
      result.error =
          "The folder was used by a run with other settings, so its finished "
          "directories cannot be mixed with this run.\nEarlier run (" +
          run_file.string() + "):\n" + before + "This run:\n" + settings +
          "Use an empty folder, or remove the " + stem + "<number> directories "
          "and " + run_file.string() + " to start again.";
      finished_directories_.clear();
      return result;
    }
  } else if (!finished_directories_.empty()) {
    result.error =
        "Found " + std::to_string(finished_directories_.size()) + " " + stem +
        "<number> directories but no " + run_file.string() +
        ", so there is no telling how they were made. Use an empty folder, or "
        "remove them to start again.";
    finished_directories_.clear();
    return result;
  }
  if (write_run_file) {
    // The file is renamed into place, so it is either whole or not there.
    const fs::path tmp_file = run_file.string() + kTmpSuffix;
    {
      std::ofstream out(tmp_file, std::ios::binary | std::ios::trunc);
      out << settings;
      out.flush();
      if (!out) {
        result.error = "Cannot write " + tmp_file.string();
        return result;
      }
    }
    fs::rename(tmp_file, run_file);
  }

  for (size_t number : unfinished) {
    fs::remove_all(DirectoryName(number) + kTmpSuffix);
    ++result.removed;
  }
  result.finished = finished_directories_.size();
  if (!finished_directories_.empty()) {
    result.first_finished = *finished_directories_.begin();
    result.last_finished = result.first_finished;
    for (size_t number : finished_directories_) {
      if (number < result.first_finished) result.first_finished = number;
      if (number > result.last_finished) result.last_finished = number;
    }
  }
  return result;
}

bool TrainingDataWriter::IsFinished(size_t file_index) const {
  return finished_directories_.count(file_index / max_files_per_directory) > 0;
}

void TrainingDataWriter::EnsureDirectory(size_t directory_index,
                                         const std::string& directory) {
  std::lock_guard<std::mutex> lock(directories_mutex_);
  if (created_directories_.count(directory_index)) return;
  std::filesystem::create_directories(directory);
  created_directories_.insert(directory_index);
}

bool TrainingDataWriter::WriteGame(
    size_t file_index, const std::vector<lczero::V6TrainingData> &game_chunks) {
  if (game_chunks.empty()) return false;

  const size_t directory_index = file_index / max_files_per_directory;
  const std::string directory = DirectoryName(directory_index) + kTmpSuffix;
  EnsureDirectory(directory_index, directory);
  char file_name[32];
  std::snprintf(file_name, sizeof(file_name), "game_%06zu.gz", file_index);
  const std::string path = directory + "/" + file_name;

  gzFile out = gzopen(path.c_str(), "wb");
  if (!out) throw std::runtime_error("Cannot create gzip file " + path);
  for (const lczero::V6TrainingData &chunk : game_chunks) {
    if (gzwrite(out, &chunk, sizeof(chunk)) !=
        static_cast<int>(sizeof(chunk))) {
      gzclose(out);
      throw std::runtime_error("Unable to write into " + path);
    }
  }
  // gzclose flushes what is left, so it is where a full disk shows up.
  if (gzclose(out) != Z_OK) {
    throw std::runtime_error("Unable to finish " + path);
  }
  return true;
}

void TrainingDataWriter::GameDone(size_t file_index) {
  const size_t directory_index = file_index / max_files_per_directory;
  bool complete = false;
  {
    std::lock_guard<std::mutex> lock(open_mutex_);
    size_t& done = open_directories_[directory_index];
    if (++done == max_files_per_directory) {
      open_directories_.erase(directory_index);
      complete = true;
    }
  }
  if (complete) Commit(directory_index);
}

void TrainingDataWriter::Finish() {
  std::vector<size_t> open;
  {
    std::lock_guard<std::mutex> lock(open_mutex_);
    for (const auto& entry : open_directories_) open.push_back(entry.first);
    open_directories_.clear();
  }
  for (size_t directory_index : open) Commit(directory_index);
}

void TrainingDataWriter::Commit(size_t directory_index) {
  const std::string final_name = DirectoryName(directory_index);
  const std::string tmp_name = final_name + kTmpSuffix;
  if (fs::exists(tmp_name)) {
    FlushFileSystem(tmp_name);
    fs::rename(tmp_name, final_name);
  } else {
    // None of its games had a position, so there are no files to commit. The
    // empty directory still tells the next run that this part is done.
    fs::create_directories(final_name);
  }
}
