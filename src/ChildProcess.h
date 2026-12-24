#ifndef TRAININGDATA_TOOL_CHILDPROCESS_H
#define TRAININGDATA_TOOL_CHILDPROCESS_H

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

// One program to start. @args is the whole command line: the program first
// (looked up on PATH when it has no folder), then its arguments, passed as they
// are with no shell in between. The program's output goes to the console of
// this tool, or to @log_path (appended to, created when missing) when that is
// not empty.
struct ChildSpec {
  std::vector<std::string> args;
  std::string log_path;
};

struct ChildResult {
  // True when every program started and ended with exit code 0.
  bool ok = true;
  // The program that failed (its position in the list) and why. @message is
  // set when it could not be started or was stopped by a signal.
  size_t failed = 0;
  int exit_code = 0;
  std::string message;
};

// Starts all programs at once and waits for them. When one fails, the others
// are stopped and the result says which one failed. @environment is set in
// this process before the programs start, so each of them sees it.
//
// While the programs run, Ctrl+C does not end this tool: the programs get it
// from the console and end themselves, and this function returns the failure.
//
// The programs end with this tool, also when it is killed: an annotation run that
// outlives the tool would keep the GPU busy with nobody to read its output.
ChildResult RunChildren(
    const std::vector<ChildSpec>& specs,
    const std::vector<std::pair<std::string, std::string>>& environment);

// The folder of the running executable, or an empty string when it cannot be
// found. @argv0 is the fallback on systems with no better way to ask.
std::string ExecutableFolder(const char* argv0);

#endif  // TRAININGDATA_TOOL_CHILDPROCESS_H
