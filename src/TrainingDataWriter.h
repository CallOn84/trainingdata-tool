#ifndef TRAININGDATA_TOOL_TRAININGDATAWRITER_H
#define TRAININGDATA_TOOL_TRAININGDATAWRITER_H

#include <string>
#include <vector>

#include "trainingdata/trainingdata_v6.h"

class TrainingDataWriter {
 public:
  explicit TrainingDataWriter(size_t max_files_per_directory,
                              std::string dir_prefix = "supervised-");

  // Writes every chunk of one game into its own file, because lczero-training's
  // rescorer expects one game per file.
  void WriteGame(const std::vector<lczero::V6TrainingData>& game_chunks);

 private:
  size_t files_written;
  size_t max_files_per_directory;
  const std::string dir_prefix;
};

#endif
