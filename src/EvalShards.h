#ifndef TRAININGDATA_TOOL_EVALSHARDS_H
#define TRAININGDATA_TOOL_EVALSHARDS_H

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "trainingdata/trainingdata_v6.h"

// Reads the label shards (eval_*.bin) written by the Python labelling stage and
// merges their labels into the V6 records the tool builds from a PGN. Used by
// -eval.
//
// A shard holds, for every ply of a game, the labels an engine gave to
// the position: a probability for each legal move, win/draw/loss for the
// position, for the position after the played move, and optionally for the
// position after the engine's best move. The file format is described in
// evallabel/shards.py of the labelling stage. All values are from the point of
// view of the side to move, so nothing is negated here.
//
// Apply() can be called from several threads at once. Games may arrive in any
// order; shards are loaded when first needed and the last few stay cached.

enum class EvalOutcome {
  kApplied,
  kNoRecord,          // the shards have no record for this game
  kPlyCountMismatch,  // the record has a different number of plies
  kHashMismatch,      // the played moves differ from the ones that were labelled
  kBadIndex,          // a label points at a slot that is not a legal move
};

struct EvalStats {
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

class EvalShards {
 public:
  // Indexes every finished shard (eval_*.bin) in @directory.
  // Throws
  // std::runtime_error when the directory holds none or a header is wrong.
  explicit EvalShards(const std::string& directory);

  size_t shard_count() const { return shards_.size(); }

  // Overwrites labels in the V6 records of one game. @ordinal is the position
  // of the game in the PGN the shards were made from, counting from 0.
  //
  // @chunks must hold exactly one record per ply and have been built by
  // PGNGame::getChunks without lichess mode. @alpha is the weight of the move
  // that was played: probabilities = alpha * one-hot(played move) +
  // (1 - alpha) * eval distribution.
  //
  // Nothing is changed unless the whole game checks out (same number of
  // plies, same played moves, every label on a legal move), so a game either
  // gets all its eval labels or keeps what the tool wrote without an
  // engine. The returned outcome says which.
  EvalOutcome Apply(uint32_t ordinal,
                       std::vector<lczero::V6TrainingData>& chunks,
                       float alpha);

  // A snapshot of the counters so far.
  EvalStats stats() const;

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

  EvalOutcome ApplyGame(uint32_t ordinal,
                           std::vector<lczero::V6TrainingData>& chunks,
                           float alpha);
  // The shard that holds @ordinal, loaded if needed, or null when no shard
  // starts at or before it. @ref is null when the shard has no such game.
  std::shared_ptr<const Shard> Find(uint32_t ordinal, const GameRef** ref);
  std::shared_ptr<const Shard> GetShard(size_t shard_index);
  std::shared_ptr<const Shard> LoadShard(size_t shard_index) const;

  std::vector<ShardInfo> shards_;  // sorted by first_game, never changes
  // Recently loaded shards, oldest first. Threads convert games that are close
  // together in the PGN, so two shards are in use at most; the third entry is
  // slack. A thread that still uses an evicted shard keeps it alive.
  static constexpr size_t kCachedShards = 3;
  std::mutex cache_mutex_;
  std::deque<std::pair<size_t, std::shared_ptr<const Shard>>> cache_;
  AtomicStats stats_;
};

#endif
