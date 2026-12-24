#include "AnnotationShards.h"

#include <algorithm>
#include <bit>
#include <bitset>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <thread>
#include <unordered_set>

static_assert(std::endian::native == std::endian::little,
              "Shard files are little endian and are read with memcpy.");

namespace {

constexpr char kMagic[4] = {'T', 'S', 'C', '1'};
constexpr uint8_t kVersion = 1;
constexpr size_t kHeaderSize = 16;
constexpr size_t kGameHeaderSize = 16;
constexpr size_t kPolicySize = 1858;

// Ply record groups, as in annotate/shards.py.
constexpr uint8_t kGroupPolicy = 1;
constexpr uint8_t kGroupRoot = 2;
constexpr uint8_t kGroupPlayed = 4;
constexpr uint8_t kGroupBestIdx = 8;
constexpr uint8_t kGroupBest = 16;
constexpr uint8_t kKnownGroups = 31;

// Win/draw/loss must be non-negative and add up to one within this margin.
constexpr float kWdlTolerance = 2e-3f;
// The probabilities of a ply are stored as half floats and must add up to one
// within this margin.
constexpr float kPolicySumTolerance = 1e-2f;

template <typename T>
T Read(const uint8_t* p) {
  T value;
  std::memcpy(&value, p, sizeof(T));
  return value;
}

float HalfToFloat(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  int exponent = (h >> 10) & 0x1f;
  uint32_t mantissa = h & 0x3ffu;
  uint32_t bits;
  if (exponent == 0) {
    if (mantissa == 0) {
      bits = sign;
    } else {
      // Subnormal half: shift until the leading bit reaches bit 10.
      exponent = 1;
      while ((mantissa & 0x400u) == 0) {
        mantissa <<= 1;
        --exponent;
      }
      mantissa &= 0x3ffu;
      bits = sign | (static_cast<uint32_t>(exponent + 112) << 23) |
             (mantissa << 13);
    }
  } else if (exponent == 31) {
    bits = sign | 0x7f800000u | (mantissa << 13);
  } else {
    bits = sign | (static_cast<uint32_t>(exponent + 112) << 23) |
           (mantissa << 13);
  }
  float result;
  std::memcpy(&result, &bits, sizeof(result));
  return result;
}

// FNV-1a 64 over the played move indices as little endian u16, in game order.
// Must match annotate/moves.py fnv1a64.
constexpr uint64_t kFnvOffset = 0xcbf29ce484222325ull;
constexpr uint64_t kFnvPrime = 0x100000001b3ull;

uint64_t HashPlayedMoves(const std::vector<lczero::V6TrainingData>& chunks) {
  uint64_t h = kFnvOffset;
  for (const auto& chunk : chunks) {
    h = (h ^ (chunk.played_idx & 0xffu)) * kFnvPrime;
    h = (h ^ (chunk.played_idx >> 8)) * kFnvPrime;
  }
  return h;
}

// One ply record, pointing into the shard buffer.
struct AnnotationPly {
  uint8_t groups = 0;
  float root[3] = {0, 0, 0};
  float played[3] = {0, 0, 0};
  float best[3] = {0, 0, 0};
  uint16_t best_idx = 0;
  const uint8_t* policy = nullptr;  // policy_count x (u16 index, f16 prob)
  uint8_t policy_count = 0;
};

// Parses one ply record. Returns the position after it, or nullptr when the
// record does not fit before @end or has a group this reader does not know.
const uint8_t* ParsePly(const uint8_t* p, const uint8_t* end, AnnotationPly* ply) {
  if (p >= end) return nullptr;
  ply->groups = *p++;
  if (ply->groups & ~kKnownGroups) return nullptr;
  auto read_wdl = [&](float* out) {
    if (end - p < 12) return false;
    std::memcpy(out, p, 12);
    p += 12;
    return true;
  };
  if ((ply->groups & kGroupRoot) && !read_wdl(ply->root)) return nullptr;
  if ((ply->groups & kGroupPlayed) && !read_wdl(ply->played)) return nullptr;
  if (ply->groups & kGroupBestIdx) {
    if (end - p < 2) return nullptr;
    ply->best_idx = Read<uint16_t>(p);
    p += 2;
  }
  if ((ply->groups & kGroupBest) && !read_wdl(ply->best)) return nullptr;
  if (ply->groups & kGroupPolicy) {
    if (end - p < 1) return nullptr;
    ply->policy_count = *p++;
    const size_t bytes = static_cast<size_t>(ply->policy_count) * 4;
    if (static_cast<size_t>(end - p) < bytes) return nullptr;
    ply->policy = p;
    p += bytes;
  }
  return p;
}

bool ValidWdl(const float* wdl) {
  for (int i = 0; i < 3; ++i) {
    if (!std::isfinite(wdl[i]) || wdl[i] < -kWdlTolerance) return false;
  }
  return std::fabs(wdl[0] + wdl[1] + wdl[2] - 1.0f) <= kWdlTolerance;
}

// Finished shards are called annotate_<first game>.bin. Shards written by
// earlier versions start with "eval_" and are read too.
bool IsShardFile(const std::string& name) {
  return (name.rfind("annotate_", 0) == 0 || name.rfind("eval_", 0) == 0) &&
         name.size() >= 10 && name.compare(name.size() - 4, 4, ".bin") == 0;
}

}  // namespace

AnnotationShards::AnnotationShards(const std::string& directory, bool allow_empty)
    : directory_(directory) {
  namespace fs = std::filesystem;
  if (!fs::is_directory(directory)) {
    throw std::runtime_error("Annotation shard folder not found: " + directory);
  }
  Rescan();
  if (shards_.empty() && !allow_empty) {
    throw std::runtime_error("No annotate_*.bin shards found in " + directory);
  }
  // "shard_games": 10000 in manifest.json. A plain search is enough for the one
  // number the tool needs from it.
  std::ifstream manifest(fs::path(directory) / "manifest.json");
  if (manifest) {
    std::string text((std::istreambuf_iterator<char>(manifest)),
                     std::istreambuf_iterator<char>());
    const std::string key = "\"shard_games\"";
    const size_t at = text.find(key);
    if (at != std::string::npos) {
      size_t pos = text.find(':', at + key.size());
      if (pos != std::string::npos) {
        ++pos;
        while (pos < text.size() && text[pos] == ' ') ++pos;
        unsigned long long value = 0;
        bool digits = false;
        while (pos < text.size() && text[pos] >= '0' && text[pos] <= '9' &&
               value < 4000000000ull) {
          value = value * 10 + static_cast<unsigned>(text[pos] - '0');
          digits = true;
          ++pos;
        }
        if (digits && value > 0 && value < 4000000000ull) {
          shard_games_ = static_cast<uint32_t>(value);
        }
      }
    }
  }
}

size_t AnnotationShards::shard_count() const {
  std::shared_lock<std::shared_mutex> lock(shards_mutex_);
  return shards_.size();
}

size_t AnnotationShards::Rescan() {
  namespace fs = std::filesystem;
  std::lock_guard<std::mutex> scan_lock(rescan_mutex_);
  std::unordered_set<std::string> known;
  {
    std::shared_lock<std::shared_mutex> lock(shards_mutex_);
    for (const ShardInfo& shard : shards_) known.insert(shard.path);
  }
  std::vector<ShardInfo> added;
  for (const auto& entry : fs::directory_iterator(directory_)) {
    if (!entry.is_regular_file()) continue;
    const std::string name = entry.path().filename().string();
    // Unfinished shards are called annotate_*.bin.tmp and are skipped here, as are
    // manifest.json and the .stats.json files.
    if (!IsShardFile(name)) continue;
    const std::string path = entry.path().string();
    if (known.count(path)) continue;
    std::ifstream in(entry.path(), std::ios::binary);
    uint8_t header[kHeaderSize];
    if (!in.read(reinterpret_cast<char*>(header), kHeaderSize)) {
      throw std::runtime_error("Cannot read the header of " + path);
    }
    if (std::memcmp(header, kMagic, 4) != 0 || header[4] != kVersion) {
      throw std::runtime_error(path + " is not a version 1 shard file");
    }
    ShardInfo shard;
    shard.path = path;
    shard.first_game = Read<uint32_t>(header + 8);
    added.push_back(std::move(shard));
  }
  if (added.empty()) return 0;

  std::unique_lock<std::shared_mutex> lock(shards_mutex_);
  for (ShardInfo& shard : added) shards_.push_back(std::move(shard));
  std::sort(shards_.begin(), shards_.end(),
            [](const ShardInfo& a, const ShardInfo& b) {
              return a.first_game < b.first_game;
            });
  for (size_t i = 1; i < shards_.size(); ++i) {
    if (shards_[i].first_game == shards_[i - 1].first_game) {
      throw std::runtime_error("Two shards start at game " +
                               std::to_string(shards_[i].first_game) + ": " +
                               shards_[i - 1].path + " and " + shards_[i].path);
    }
  }
  return added.size();
}

bool AnnotationShards::Covers(uint32_t ordinal) const {
  std::shared_lock<std::shared_mutex> lock(shards_mutex_);
  auto it = std::upper_bound(shards_.begin(), shards_.end(), ordinal,
                             [](uint32_t value, const ShardInfo& shard) {
                               return value < shard.first_game;
                             });
  if (it == shards_.begin()) return false;
  // A shard that starts after the game means the annotation stage went past it.
  if (it != shards_.end()) return true;
  const ShardInfo& newest = *(it - 1);
  return shard_games_ == 0 ||
         static_cast<uint64_t>(ordinal) <
             static_cast<uint64_t>(newest.first_game) + shard_games_;
}

void AnnotationShards::WaitFor(uint32_t ordinal, std::chrono::milliseconds poll,
                         const std::function<void(uint32_t)>& on_wait) {
  if (Covers(ordinal)) return;
  using Clock = std::chrono::steady_clock;
  auto last_report = Clock::now();
  if (on_wait) on_wait(ordinal);
  while (true) {
    Rescan();
    if (Covers(ordinal)) return;
    std::this_thread::sleep_for(poll);
    const auto now = Clock::now();
    if (on_wait && now - last_report >= std::chrono::seconds(10)) {
      last_report = now;
      on_wait(ordinal);
    }
  }
}

std::shared_ptr<const AnnotationShards::Shard> AnnotationShards::LoadShard(
    const ShardInfo& info) const {
  std::ifstream in(info.path, std::ios::binary | std::ios::ate);
  if (!in) throw std::runtime_error("Cannot open " + info.path);
  const std::streamsize size = in.tellg();
  if (size < static_cast<std::streamsize>(kHeaderSize)) {
    throw std::runtime_error(info.path + " is too short");
  }
  in.seekg(0);
  auto shard = std::make_shared<Shard>();
  std::vector<uint8_t>& data = shard->data;
  data.resize(static_cast<size_t>(size));
  if (!in.read(reinterpret_cast<char*>(data.data()), size)) {
    throw std::runtime_error("Cannot read " + info.path);
  }
  if (std::memcmp(data.data(), kMagic, 4) != 0 || data[4] != kVersion) {
    throw std::runtime_error(info.path + " is not a version 1 shard file");
  }
  const uint32_t game_count = Read<uint32_t>(data.data() + 12);

  // Index the games. Skipping a ply needs its group bits, so this parses every
  // record once; the games themselves are parsed again when they are used.
  shard->games.reserve(game_count);
  const uint8_t* p = data.data() + kHeaderSize;
  const uint8_t* end = data.data() + data.size();
  for (uint32_t g = 0; g < game_count; ++g) {
    if (end - p < static_cast<std::ptrdiff_t>(kGameHeaderSize)) {
      throw std::runtime_error(info.path + " is truncated in a game header");
    }
    GameRef ref;
    const uint32_t ordinal = Read<uint32_t>(p);
    ref.ply_count = Read<uint32_t>(p + 4);
    ref.move_hash = Read<uint64_t>(p + 8);
    p += kGameHeaderSize;
    ref.offset = static_cast<size_t>(p - data.data());
    for (uint32_t i = 0; i < ref.ply_count; ++i) {
      AnnotationPly ply;
      p = ParsePly(p, end, &ply);
      if (!p) {
        throw std::runtime_error(info.path + " is truncated or corrupt in game " +
                                 std::to_string(ordinal));
      }
    }
    if (!shard->games.emplace(ordinal, ref).second) {
      throw std::runtime_error(info.path + " holds game " +
                               std::to_string(ordinal) + " twice");
    }
  }
  if (p != end) {
    throw std::runtime_error(info.path + " has trailing bytes after its games");
  }
  return shard;
}

std::shared_ptr<const AnnotationShards::Shard> AnnotationShards::GetShard(
    const ShardInfo& info) {
  // A shard is loaded while the lock is held, so threads that need the same
  // shard wait for it instead of reading the file again.
  std::lock_guard<std::mutex> lock(cache_mutex_);
  for (const auto& entry : cache_) {
    if (entry.first == info.first_game) return entry.second;
  }
  std::shared_ptr<const Shard> shard = LoadShard(info);
  cache_.emplace_back(info.first_game, shard);
  if (cache_.size() > kCachedShards) cache_.pop_front();
  return shard;
}

std::shared_ptr<const AnnotationShards::Shard> AnnotationShards::Find(
    uint32_t ordinal, const GameRef** ref) {
  *ref = nullptr;
  ShardInfo info;
  {
    // The shard with the largest first_game that is not after the ordinal.
    std::shared_lock<std::shared_mutex> lock(shards_mutex_);
    auto it = std::upper_bound(shards_.begin(), shards_.end(), ordinal,
                               [](uint32_t value, const ShardInfo& shard) {
                                 return value < shard.first_game;
                               });
    if (it == shards_.begin()) return nullptr;
    info = *(it - 1);
  }
  std::shared_ptr<const Shard> shard = GetShard(info);
  auto found = shard->games.find(ordinal);
  if (found != shard->games.end()) *ref = &found->second;
  return shard;
}

AnnotationStats AnnotationShards::stats() const {
  AnnotationStats result;
  result.games_applied = stats_.games_applied.load();
  result.games_no_record = stats_.games_no_record.load();
  result.games_ply_count_mismatch = stats_.games_ply_count_mismatch.load();
  result.games_hash_mismatch = stats_.games_hash_mismatch.load();
  result.games_bad_index = stats_.games_bad_index.load();
  result.positions_applied = stats_.positions_applied.load();
  result.invalid_policy = stats_.invalid_policy.load();
  result.invalid_root = stats_.invalid_root.load();
  result.invalid_played = stats_.invalid_played.load();
  result.invalid_best = stats_.invalid_best.load();
  return result;
}

AnnotationOutcome AnnotationShards::Apply(
    uint32_t ordinal, std::vector<lczero::V6TrainingData>& chunks,
    float alpha) {
  const AnnotationOutcome outcome = ApplyGame(ordinal, chunks, alpha);
  switch (outcome) {
    case AnnotationOutcome::kApplied:
      ++stats_.games_applied;
      stats_.positions_applied += chunks.size();
      break;
    case AnnotationOutcome::kNoRecord:
      ++stats_.games_no_record;
      break;
    case AnnotationOutcome::kPlyCountMismatch:
      ++stats_.games_ply_count_mismatch;
      break;
    case AnnotationOutcome::kHashMismatch:
      ++stats_.games_hash_mismatch;
      break;
    case AnnotationOutcome::kBadIndex:
      ++stats_.games_bad_index;
      break;
  }
  return outcome;
}

AnnotationOutcome AnnotationShards::ApplyGame(
    uint32_t ordinal, std::vector<lczero::V6TrainingData>& chunks,
    float alpha) {
  if (chunks.empty()) return AnnotationOutcome::kNoRecord;
  const GameRef* ref = nullptr;
  // Keeps the shard alive while this thread reads the game.
  const std::shared_ptr<const Shard> shard = Find(ordinal, &ref);
  if (!ref) return AnnotationOutcome::kNoRecord;
  if (ref->ply_count != chunks.size()) return AnnotationOutcome::kPlyCountMismatch;
  if (ref->move_hash != HashPlayedMoves(chunks)) {
    return AnnotationOutcome::kHashMismatch;
  }

  // Parse the whole game first, so that a bad annotation leaves every record of the
  // game untouched.
  std::vector<AnnotationPly> plies(chunks.size());
  const uint8_t* p = shard->data.data() + ref->offset;
  const uint8_t* end = shard->data.data() + shard->data.size();
  for (AnnotationPly& ply : plies) {
    p = ParsePly(p, end, &ply);
    if (!p) throw std::runtime_error("Annotation shard changed while it was read");
  }

  for (size_t i = 0; i < chunks.size(); ++i) {
    const lczero::V6TrainingData& chunk = chunks[i];
    const AnnotationPly& ply = plies[i];
    if (ply.groups & kGroupBestIdx) {
      if (ply.best_idx >= kPolicySize || chunk.probabilities[ply.best_idx] < 0) {
        return AnnotationOutcome::kBadIndex;
      }
    }
    if (ply.groups & kGroupPolicy) {
      // The annotations must cover exactly the legal moves: no illegal slot, no
      // repeated slot, and no legal move left out.
      size_t legal = 0;
      for (float probability : chunk.probabilities) legal += probability >= 0;
      if (ply.policy_count != legal) return AnnotationOutcome::kBadIndex;
      std::bitset<kPolicySize> seen;
      for (size_t k = 0; k < ply.policy_count; ++k) {
        const uint16_t index = Read<uint16_t>(ply.policy + 4 * k);
        if (index >= kPolicySize || chunk.probabilities[index] < 0 ||
            seen[index]) {
          return AnnotationOutcome::kBadIndex;
        }
        seen[index] = true;
      }
    }
  }

  // Counted here and added to the shared counters once, when the game is done.
  uint64_t invalid_policy = 0, invalid_root = 0, invalid_played = 0,
           invalid_best = 0;
  for (size_t i = 0; i < chunks.size(); ++i) {
    lczero::V6TrainingData& chunk = chunks[i];
    const AnnotationPly& ply = plies[i];

    if (ply.groups & kGroupPolicy) {
      float sum = 0.0f;
      bool valid = true;
      for (size_t k = 0; k < ply.policy_count; ++k) {
        const float probability = HalfToFloat(Read<uint16_t>(ply.policy + 4 * k + 2));
        if (!std::isfinite(probability) || probability < 0.0f) valid = false;
        sum += probability;
      }
      if (valid && std::fabs(sum - 1.0f) <= kPolicySumTolerance) {
        for (float& probability : chunk.probabilities) {
          if (probability >= 0) probability = 0.0f;
        }
        for (size_t k = 0; k < ply.policy_count; ++k) {
          const uint16_t index = Read<uint16_t>(ply.policy + 4 * k);
          const float probability =
              HalfToFloat(Read<uint16_t>(ply.policy + 4 * k + 2));
          chunk.probabilities[index] = (1.0f - alpha) * probability / sum;
        }
        chunk.probabilities[chunk.played_idx] += alpha;
      } else {
        ++invalid_policy;
      }
    }

    // Without an engine the tool writes the same value for root, best and
    // played. A missing or invalid group keeps that rule: best and played
    // follow the root value.
    if (ply.groups & kGroupRoot) {
      if (ValidWdl(ply.root)) {
        chunk.root_q = chunk.best_q = chunk.played_q = ply.root[0] - ply.root[2];
        chunk.root_d = chunk.best_d = chunk.played_d = ply.root[1];
      } else {
        ++invalid_root;
      }
    }
    if (ply.groups & kGroupPlayed) {
      if (ValidWdl(ply.played)) {
        chunk.played_q = ply.played[0] - ply.played[2];
        chunk.played_d = ply.played[1];
      } else {
        ++invalid_played;
      }
    }
    if (ply.groups & kGroupBest) {
      if (ValidWdl(ply.best)) {
        chunk.best_q = ply.best[0] - ply.best[2];
        chunk.best_d = ply.best[1];
      } else {
        ++invalid_best;
      }
    }
    if (ply.groups & kGroupBestIdx) chunk.best_idx = ply.best_idx;
  }
  stats_.invalid_policy += invalid_policy;
  stats_.invalid_root += invalid_root;
  stats_.invalid_played += invalid_played;
  stats_.invalid_best += invalid_best;
  return AnnotationOutcome::kApplied;
}
