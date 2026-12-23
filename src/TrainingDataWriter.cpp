#include "TrainingDataWriter.h"

#include <zlib.h>

#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <utility>

TrainingDataWriter::TrainingDataWriter(size_t max_files_per_directory,
                                       std::string dir_prefix)
    : max_files_per_directory(max_files_per_directory),
      dir_prefix(std::move(dir_prefix)) {}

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
  const std::string directory = dir_prefix + std::to_string(directory_index);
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
