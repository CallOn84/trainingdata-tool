#ifndef TRAININGDATA_TOOL_TRAININGDATAWRITER_H
#define TRAININGDATA_TOOL_TRAININGDATAWRITER_H

#include <cstddef>
#include <filesystem>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "trainingdata/trainingdata_v6.h"

// How a finished block of games is left on disk.
enum class ChunkExtension {
  kGz,   // a directory, <dir_prefix><n>, of one .gz file per game
  kTar,  // an uncompressed tar, <dir_prefix><n>.tar, of the same .gz files
};

// Writes the games of a run, one gzip file per game, and commits them one
// directory at a time so that a run that was stopped can carry on.
//
// A directory holds the games from <n> * max_files_per_directory up to the next
// multiple, counted by the game's position in the input. Its files are written
// into <dir_prefix><n>.tmp. When every game of the directory is done, the
// folder is renamed to <dir_prefix><n>. A folder without ".tmp" is finished and
// complete; one with ".tmp" was cut off and is thrown away at the next start.
//
// With ChunkExtension::kTar the block is packed into <dir_prefix><n>.tar when
// its games are done, and the directory is removed. What is not finished yet
// has a name starting with ".", which lczero-training does not read:
// .<dir_prefix><n>.tmp for the directory and .<dir_prefix><n>.tar.tmp for the
// tar being written.
class TrainingDataWriter {
 public:
  explicit TrainingDataWriter(size_t files_per_directory,
                              ChunkExtension extension = ChunkExtension::kGz,
                              std::string directory_prefix = "supervised-");

  struct PrepareResult {
    std::string error;       // not empty when the run must not start
    size_t finished = 0;     // finished directories found
    size_t removed = 0;      // unfinished directories thrown away
    size_t first_finished = 0;  // numbers of the first and last finished one
    size_t last_finished = 0;
  };

  // Looks at the output folder before the run starts. @settings describes
  // everything that changes what the files contain; it is kept in
  // <dir_prefix>run.txt. A folder that holds finished directories is used again
  // only when its run file says the same, because directories made with other
  // settings would end up mixed with the new ones. Removes the unfinished
  // directories and remembers the finished ones for IsFinished.
  // Call once, before any other method.
  PrepareResult Prepare(const std::string& settings);

  // True when the directory that holds @file_index was finished by an earlier
  // run, so the game does not need to be converted again.
  bool IsFinished(size_t file_index) const;

  // Writes every chunk of one game into its own file, because lczero-training's
  // rescorer expects one game per file. The file is
  // <dir_prefix><file_index / max_files_per_directory>.tmp/game_<file_index>.gz
  // until the directory is committed. The name depends only on @file_index, so
  // the output is the same whatever order the games are written in. Returns
  // false, writing nothing, when the game has no chunks.
  //
  // Can be called from several threads at once, for different file indices.
  // Throws std::runtime_error when the file cannot be written.
  bool WriteGame(size_t file_index,
                 const std::vector<lczero::V6TrainingData>& game_chunks);

  // Says that the game at @file_index is done, whether or not it got a file.
  // The call that completes a directory commits it. Throws std::runtime_error
  // when that fails.
  void GameDone(size_t file_index);

  // Commits the directories that are still open, the last one of an input when
  // it holds fewer games than the others. Call after every game of the run was
  // done, never after a failure.
  void Finish();

 private:
  void EnsureDirectory(size_t directory_index, const std::string& directory);
  std::string DirectoryName(size_t directory_index) const;
  // Where the games of a directory are written until it is committed.
  std::string WorkDirectoryName(size_t directory_index) const;
  void Commit(size_t directory_index);
  void CommitTar(size_t directory_index);

  const size_t max_files_per_directory;
  const ChunkExtension extension_;
  const std::string dir_prefix;
  std::unordered_set<size_t> finished_directories_;  // set by Prepare only
  std::mutex directories_mutex_;
  std::unordered_set<size_t> created_directories_;
  std::mutex open_mutex_;
  // Games done so far in each directory that is not committed yet.
  std::unordered_map<size_t, size_t> open_directories_;
};

#endif
