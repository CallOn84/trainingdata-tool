#if !defined(PGN_GAME_H_INCLUDED)
#define PGN_GAME_H_INCLUDED

#include "neural/encoder.h"
#include "neural/network.h"
#include "pgn.h"
#include "polyglot_lib.h"
#include "PGNMoveInfo.h"
#include "trainingdata/trainingdata_v6.h"

#include <string>
#include <vector>

class PGNMoveInfo;

struct Options {
  bool verbose = false;
  bool lichess_mode = false;
};

// What stopped a game before its last move. getChunks keeps the positions
// it built up to that point.
struct GameProblem {
  enum class Kind {
    kNone,
    kIllegalMove,    // the move is not legal in the position
    kUnmatchedMove,  // the move is legal, but lc0 does not list it
  };
  Kind kind = Kind::kNone;
  size_t ply = 0;             // number of the move that failed, from 1
  size_t positions_kept = 0;  // positions built before it
  std::string san;
  int line = -1;  // line of the move in the PGN file
};

struct PGNGame {
  char result[PGN_STRING_SIZE];
  char fen[PGN_STRING_SIZE];
  // Header tags, to say which game a message is about.
  std::string white;
  std::string black;
  std::string date;
  std::string site;
  std::vector<PGNMoveInfo> moves;

  explicit PGNGame(pgn_t* pgn);
  // When @problem is given and the game stops early, it says why.
  std::vector<lczero::V6TrainingData> getChunks(
      Options options, GameProblem* problem = nullptr) const;
};

#endif
