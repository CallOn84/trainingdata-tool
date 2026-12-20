#include "chess/position.h"
#include "pgn.h"
#include "polyglot_lib.h"

#include <cstring>
#include <filesystem>
#include <iostream>

#include "PGNGame.h"
#include "TrainingDataWriter.h"

size_t max_files_per_directory = 10000;
int64_t max_games_to_convert = 10000000;

inline bool file_exists(const std::string &name) {
  auto s = std::filesystem::status(name);
  return std::filesystem::is_regular_file(s);
}

void convert_games(const std::string &pgn_file_name, Options options,
                   TrainingDataWriter &writer) {
  int game_id = 0;
  pgn_t pgn[1];
  pgn_open(pgn, pgn_file_name.c_str());
  while (pgn_next_game(pgn) && game_id < max_games_to_convert) {
    PGNGame game(pgn);
    writer.WriteGame(game.getChunks(options));
    game_id++;
    if (game_id % 1000 == 0) {
      std::cout << game_id << " games written." << std::endl;
    }
  }
  std::cout << "Finished writing " << game_id << " games." << std::endl;
  pgn_close(pgn);
}

int main(int argc, char *argv[]) {
  lczero::InitializeMagicBitboards();
  polyglot_init();
  Options options;
  for (size_t idx = 0; idx < argc; ++idx) {
    for (const char *removed :
         {"-deduplication-mode", "-dedup-uniq-buffersize", "-dedup-q-ratio",
          "-chunks-per-file"}) {
      if (0 == std::strcmp(removed, argv[idx])) {
        std::cerr << removed
                  << " was removed: every game is now written to its own file."
                  << std::endl;
        return 1;
      }
    }
    if (0 == static_cast<std::string>("-v").compare(argv[idx])) {
      std::cout << "Verbose mode ON" << std::endl;
      options.verbose = true;
    } else if (0 ==
               static_cast<std::string>("-lichess-mode").compare(argv[idx])) {
      std::cout << "Lichess mode ON" << std::endl;
      options.lichess_mode = true;
    } else if (0 ==
               static_cast<std::string>("-files-per-dir").compare(argv[idx])) {
      max_files_per_directory = std::atoi(argv[idx + 1]);
      std::cout << "Max files per directory set to: " << max_files_per_directory
                << std::endl;
    } else if (0 == static_cast<std::string>("-max-games-to-convert")
                        .compare(argv[idx])) {
      max_games_to_convert = std::atoi(argv[idx + 1]);
      std::cout << "Max games to convert set to: " << max_games_to_convert
                << std::endl;
    }
  }

  // One writer for every input file, so file numbers keep counting up instead of
  // restarting at game_000000.gz for each PGN.
  TrainingDataWriter writer(max_files_per_directory);
  for (size_t idx = 1; idx < argc; ++idx) {
    if (!file_exists(argv[idx])) continue;
    if (options.verbose) {
      std::cout << "Opening \'" << argv[idx] << "\'" << std::endl;
    }
    convert_games(argv[idx], options, writer);
  }
}
