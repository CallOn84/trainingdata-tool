#ifndef TRAININGDATA_TOOL_ANNOTATIONSHARDS_H
#define TRAININGDATA_TOOL_ANNOTATIONSHARDS_H

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "trainingdata/trainingdata_v6.h"

// Reads the annotation shards (annotate_*.bin) written by the Python annotation stage and
// merges their annotations into the V6 records the tool builds from a PGN. Used by
// --annotate.
//
// A shard holds, for every ply of a game, the annotations an engine gave to
// the position: a probability for each legal move, win/draw/loss for the
// position, for the position after the played move, and optionally for the
// position after the engine's best move. The file format is described in
// annotate/shards.py of the annotation stage. All values are from the point of
// view of the side to move, so nothing is negated here.
//
// Apply() can be called from several threads at once. Games may arrive in any
// order; shards are loaded when first needed and the last few stay cached.
//
// While the annotation stage is still running, Rescan() finds the shards that
// finished since the last look and WaitFor() waits for the shard of a game, so
// the games of a PGN can be converted as their annotations appear.

// "shard_games" in the manifest.json of a shard folder, or 0 when the folder has
// no manifest or it does not say.
uint32_t ReadShardGames(const std::string& directory);

enum class AnnotationOutcome {
  kApplied,
  kNoRecord,          // the shards have no record for this game
  kPlyCountMismatch,  // the record has a different number of plies
  kHashMismatch,      // the played moves differ from the ones that were annotated
  kBadIndex,          // an annotation points at a slot that is not a legal move
};

struct AnnotationStats {
  uint64_t games_applied = 0;
  uint64_t games_no_record = 0;
  uint64_t games_ply_count_mismatch = 0;
  uint64_t games_hash_mismatch = 0;
  uint64_t games_bad_index = 0;
  uint64_t positions_applied = 0;
  // Groups that failed validation and fell back to what the tool writes
  // without an engine. Counted per position.
  uint64_t invalid_policy = 0;
  uint64_t invalid_root = 0;
  uint64_t invalid_played = 0;
  uint64_t invalid_best = 0;

  uint64_t games_fallback() const {
    return games_no_record + games_ply_count_mismatch + games_hash_mismatch +
           games_bad_index;
  }
};

class AnnotationShards {
 public:
  // Indexes every finished shard (annotate_*.bin) in @directory.
  // Throws std::runtime_error when the directory holds none (unless
  // @allow_empty, for an annotation stage that has not finished a shard yet) or a
  // header is wrong.
  explicit AnnotationShards(const std::string& directory, bool allow_empty = false);

  size_t shard_count() const;

  // Games per shard, from manifest.json in the shard folder, or 0 when the
  // folder has no manifest or it does not say.
  uint32_t shard_games() const { return shard_games_; }

  // Indexes the shards that finished since the last scan and returns how many
  // that are. Can be called while other threads call Apply().
  size_t Rescan();

  // True when the finished shard that holds the range of @ordinal is there. A
  // later shard says nothing about an earlier one: with several annotation
  // processes they finish out of order. Needs shard_games().
  bool Covers(uint32_t ordinal) const;

  // Returns when Covers(@ordinal), scanning the folder every @poll, or when
  // @finished says the annotation stage has ended, so no more shards will come.
  // @finished may throw, to give the wait up.
  void WaitFor(uint32_t ordinal, std::chrono::milliseconds poll,
               const std::function<bool()>& finished);

  // Overwrites annotations in the V6 records of one game. @ordinal is the position
  // of the game in the PGN the shards were made from, counting from 0.
  //
  // @chunks must hold exactly one record per ply and have been built by
  // PGNGame::getChunks without lichess mode. @alpha is the weight of the move
  // that was played: probabilities = alpha * one-hot(played move) +
  // (1 - alpha) * engine distribution.
  //
  // Nothing is changed unless the whole game checks out (same number of
  // plies, same played moves, every annotation on a legal move), so a game either
  // gets all its annotations or keeps what the tool wrote without an
  // engine. The returned outcome says which.
  AnnotationOutcome Apply(uint32_t ordinal,
                       std::vector<lczero::V6TrainingData>& chunks,
                       float alpha);

  // A snapshot of the counters so far.
  AnnotationStats stats() const;

 private:
  struct ShardInfo {
    std::string path;
    uint32_t first_game = 0;
  };
  struct GameRef {
    size_t offset = 0;  // of the first ply record, in Shard::data
    uint32_t ply_count = 0;
    uint64_t move_hash = 0;
  };
  // One shard file read into memory, with an index of its games.
  struct Shard {
    std::vector<uint8_t> data;
    std::unordered_map<uint32_t, GameRef> games;
  };
  struct AtomicStats {
    std::atomic<uint64_t> games_applied{0};
    std::atomic<uint64_t> games_no_record{0};
    std::atomic<uint64_t> games_ply_count_mismatch{0};
    std::atomic<uint64_t> games_hash_mismatch{0};
    std::atomic<uint64_t> games_bad_index{0};
    std::atomic<uint64_t> positions_applied{0};
    std::atomic<uint64_t> invalid_policy{0};
    std::atomic<uint64_t> invalid_root{0};
    std::atomic<uint64_t> invalid_played{0};
    std::atomic<uint64_t> invalid_best{0};
  };

  AnnotationOutcome ApplyGame(uint32_t ordinal,
                           std::vector<lczero::V6TrainingData>& chunks,
                           float alpha);
  // The shard that holds @ordinal, loaded if needed, or null when no shard
  // starts at or before it. @ref is null when the shard has no such game.
  std::shared_ptr<const Shard> Find(uint32_t ordinal, const GameRef** ref);
  std::shared_ptr<const Shard> GetShard(const ShardInfo& info);
  std::shared_ptr<const Shard> LoadShard(const ShardInfo& info) const;

  const std::string directory_;
  uint32_t shard_games_ = 0;
  std::mutex rescan_mutex_;  // one scan at a time
  mutable std::shared_mutex shards_mutex_;
  std::vector<ShardInfo> shards_;  // sorted by first_game; only Rescan adds
  // Recently loaded shards, oldest first, by the first game of the shard.
  // Threads convert games that are close together in the PGN, so two shards are
  // in use at most; the third entry is slack. A thread that still uses an
  // evicted shard keeps it alive.
  static constexpr size_t kCachedShards = 3;
  std::mutex cache_mutex_;
  std::deque<std::pair<uint32_t, std::shared_ptr<const Shard>>> cache_;
  AtomicStats stats_;
};

#endif
