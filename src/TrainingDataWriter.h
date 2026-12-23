#ifndef TRAININGDATA_TOOL_TRAININGDATAWRITER_H
#define TRAININGDATA_TOOL_TRAININGDATAWRITER_H

#include <cstddef>
#include <mutex>
#include <string>
#include <unordered_set>
#include <vector>

#include "trainingdata/trainingdata_v6.h"

class TrainingDataWriter {
 public:
  explicit TrainingDataWriter(size_t max_files_per_directory,
                              std::string dir_prefix = "supervised-");

  // Writes every chunk of one game into its own file, because lczero-training's
  // rescorer expects one game per file. The file is
  // <dir_prefix><file_index / max_files_per_directory>/game_<file_index>.gz.
  // The name depends only on @file_index, so the output is the same whatever
  // order the games are written in. Returns false, writing nothing, when the
  // game has no chunks.
  //
  // Can be called from several threads at once, for different file indices.
  // Throws std::runtime_error when the file cannot be written.
  bool WriteGame(size_t file_index,
                 const std::vector<lczero::V6TrainingData>& game_chunks);

 private:
  void EnsureDirectory(size_t directory_index, const std::string& directory);

  const size_t max_files_per_directory;
  const std::string dir_prefix;
  std::mutex directories_mutex_;
  std::unordered_set<size_t> created_directories_;
};

#endif
