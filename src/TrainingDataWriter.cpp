#include "TrainingDataWriter.h"

#include <zlib.h>

#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <utility>

TrainingDataWriter::TrainingDataWriter(size_t max_files_per_directory,
                                       std::string dir_prefix)
    : files_written(0),
      max_files_per_directory(max_files_per_directory),
      dir_prefix(std::move(dir_prefix)) {}

void TrainingDataWriter::WriteGame(
    const std::vector<lczero::V6TrainingData> &game_chunks) {
  if (game_chunks.empty()) return;

  // Same layout as before: <dir_prefix><n>/game_<id>.gz in the working
  // directory.
  const std::string directory =
      dir_prefix + std::to_string(files_written / max_files_per_directory);
  std::filesystem::create_directories(directory);
  char file_name[32];
  std::snprintf(file_name, sizeof(file_name), "game_%06zu.gz", files_written);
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
  gzclose(out);
  files_written++;
}
