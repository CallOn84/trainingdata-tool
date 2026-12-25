#include "TrainingDataWriter.h"

#include <zlib.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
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
constexpr char kTarSuffix[] = ".tar";
constexpr size_t kTarBlock = 512;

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

// Removes @suffix from the end of @name, when it is there and is not the whole
// name.
bool TakeSuffix(std::string& name, const std::string& suffix) {
  if (name.size() <= suffix.size() ||
      name.compare(name.size() - suffix.size(), suffix.size(), suffix) != 0) {
    return false;
  }
  name.erase(name.size() - suffix.size());
  return true;
}

// @path with a "." before its last part.
fs::path Hidden(const fs::path& path) {
  return path.parent_path() / ("." + path.filename().string());
}

// The 512-byte ustar header of a regular file. Owner and time are zero, so the
// same games always give the same bytes. lczero-training reads the size as
// octal digits up to a null byte.
std::string TarHeader(const std::string& name, unsigned long long size) {
  std::string header(kTarBlock, '\0');
  const auto put = [&header](size_t offset, const char* text) {
    std::memcpy(&header[offset], text, std::strlen(text));
  };
  char number[24];
  put(0, name.c_str());
  put(100, "0000644");
  put(108, "0000000");
  put(116, "0000000");
  std::snprintf(number, sizeof(number), "%011llo", size);
  put(124, number);
  put(136, "00000000000");
  put(148, "        ");  // the checksum counts its own field as spaces
  header[156] = '0';     // regular file
  put(257, "ustar");
  put(263, "00");
  unsigned int checksum = 0;
  for (char c : header) checksum += static_cast<unsigned char>(c);
  std::snprintf(number, sizeof(number), "%06o", checksum);
  std::memcpy(&header[148], number, 7);  // six digits and a null; a space stays
  return header;
}

// Writes the files in @directory into the tar @tar_path, in the order of their
// games. Without a directory the tar is empty. Throws std::runtime_error when
// that fails.
void WriteTar(const fs::path& directory, const fs::path& tar_path) {
  std::vector<std::string> names;
  if (fs::is_directory(directory)) {
    for (const auto& entry : fs::directory_iterator(directory)) {
      names.push_back(entry.path().filename().string());
    }
  }
  // game_<index>.gz: a longer name has a larger index.
  std::sort(names.begin(), names.end(),
            [](const std::string& a, const std::string& b) {
              return a.size() != b.size() ? a.size() < b.size() : a < b;
            });

  std::ofstream out(tar_path, std::ios::binary | std::ios::trunc);
  const std::string zeros(2 * kTarBlock, '\0');
  for (const std::string& name : names) {
    const std::string data = ReadWholeFile(directory / name);
    if (data.empty()) {
      throw std::runtime_error("Unable to read " + (directory / name).string());
    }
    out << TarHeader(name, data.size()) << data;
    out.write(zeros.data(),
              (kTarBlock - data.size() % kTarBlock) % kTarBlock);
  }
  out.write(zeros.data(), zeros.size());  // two empty blocks end a tar
  out.close();
  if (!out) throw std::runtime_error("Unable to write " + tar_path.string());
}

}  // namespace

TrainingDataWriter::TrainingDataWriter(size_t files_per_directory,
                                       ChunkExtension extension,
                                       std::string directory_prefix)
    : max_files_per_directory(files_per_directory),
      extension_(extension),
      dir_prefix(std::move(directory_prefix)) {}

std::string TrainingDataWriter::DirectoryName(size_t directory_index) const {
  return dir_prefix + std::to_string(directory_index);
}

std::string TrainingDataWriter::WorkDirectoryName(
    size_t directory_index) const {
  const std::string name = DirectoryName(directory_index) + kTmpSuffix;
  return extension_ == ChunkExtension::kTar ? Hidden(name).string() : name;
}

TrainingDataWriter::PrepareResult TrainingDataWriter::Prepare(
    const std::string& settings) {
  PrepareResult result;
  const fs::path prefix_path(dir_prefix);
  fs::path parent = prefix_path.parent_path();
  if (parent.empty()) parent = ".";
  const std::string stem = prefix_path.filename().string();
  const fs::path run_file = parent / (stem + "run.txt");

  // What earlier runs left there. A finished block is a directory or a tar
  // named the prefix and a number. Unfinished ones end in ".tmp", and those of
  // a tar run also start with ".".
  std::vector<fs::path> unfinished;
  std::unordered_set<size_t> unfinished_numbers;
  if (fs::is_directory(parent)) {
    for (const auto& entry : fs::directory_iterator(parent)) {
      const bool directory = entry.is_directory();
      std::string name = entry.path().filename().string();
      const bool hidden = !name.empty() && name.front() == '.';
      if (hidden) name.erase(0, 1);
      if (name.rfind(stem, 0) != 0) continue;
      name.erase(0, stem.size());
      const bool tmp = TakeSuffix(name, kTmpSuffix);
      const bool tar = TakeSuffix(name, kTarSuffix);
      // A tar is a file, everything else is a directory, and only unfinished
      // ones are hidden.
      if (tar == directory || (hidden && !tmp)) continue;
      if (!AllDigits(name) || name.size() > 18) continue;
      const size_t number = static_cast<size_t>(std::stoull(name));
      if (tmp) {
        unfinished.push_back(entry.path());
        unfinished_numbers.insert(number);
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
          "or .tar files and " + run_file.string() + " to start again.";
      finished_directories_.clear();
      return result;
    }
  } else if (!finished_directories_.empty()) {
    result.error =
        "Found " + std::to_string(finished_directories_.size()) + " " + stem +
        "<number> directories or .tar files but no " + run_file.string() +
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

  for (const fs::path& path : unfinished) fs::remove_all(path);
  // A run stopped right after writing a tar leaves the tar and its directory:
  // that block is finished, so it is not counted as removed.
  for (size_t number : unfinished_numbers) {
    if (!finished_directories_.count(number)) ++result.removed;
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
  const std::string directory = WorkDirectoryName(directory_index);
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
  if (extension_ == ChunkExtension::kTar) {
    CommitTar(directory_index);
    return;
  }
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

void TrainingDataWriter::CommitTar(size_t directory_index) {
  const fs::path directory = WorkDirectoryName(directory_index);
  const fs::path tar = DirectoryName(directory_index) + kTarSuffix;
  const fs::path tmp = Hidden(tar.string() + kTmpSuffix);
  // With no game with a position the tar is empty. It still tells the next run
  // that this part is done.
  WriteTar(directory, tmp);
  fs::path parent = tmp.parent_path();
  if (parent.empty()) parent = ".";
  FlushFileSystem(parent.string());
  fs::rename(tmp, tar);
  fs::remove_all(directory);
}
