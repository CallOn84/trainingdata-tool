#include "ChildProcess.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <system_error>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#ifdef __linux__
#include <sys/prctl.h>
#endif
#endif

namespace {

void SetEnvironment(
    const std::vector<std::pair<std::string, std::string>>& environment) {
  for (const auto& [name, value] : environment) {
#ifdef _WIN32
    _putenv_s(name.c_str(), value.c_str());
#else
    setenv(name.c_str(), value.c_str(), 1);
#endif
  }
}

}  // namespace

#ifdef _WIN32

namespace {

std::wstring Widen(const std::string& text) {
  if (text.empty()) return std::wstring();
  const int size = MultiByteToWideChar(CP_ACP, 0, text.data(),
                                       static_cast<int>(text.size()), nullptr, 0);
  std::wstring wide(static_cast<size_t>(size), L'\0');
  MultiByteToWideChar(CP_ACP, 0, text.data(), static_cast<int>(text.size()),
                      wide.data(), size);
  return wide;
}

// Quotes one argument the way CommandLineToArgvW and the C runtime read it
// back: backslashes only count in front of a quote.
std::wstring QuoteArgument(const std::wstring& arg) {
  if (!arg.empty() && arg.find_first_of(L" \t\n\v\"") == std::wstring::npos) {
    return arg;
  }
  std::wstring quoted = L"\"";
  for (auto it = arg.begin();; ++it) {
    size_t backslashes = 0;
    while (it != arg.end() && *it == L'\\') {
      ++it;
      ++backslashes;
    }
    if (it == arg.end()) {
      quoted.append(backslashes * 2, L'\\');
      break;
    }
    if (*it == L'"') {
      quoted.append(backslashes * 2 + 1, L'\\');
      quoted.push_back(L'"');
    } else {
      quoted.append(backslashes, L'\\');
      quoted.push_back(*it);
    }
  }
  quoted.push_back(L'"');
  return quoted;
}

std::string LastErrorText(DWORD code) {
  char* buffer = nullptr;
  const DWORD size = FormatMessageA(
      FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM |
          FORMAT_MESSAGE_IGNORE_INSERTS,
      nullptr, code, 0, reinterpret_cast<char*>(&buffer), 0, nullptr);
  std::string text = size ? std::string(buffer, size) : "error " + std::to_string(code);
  if (buffer) LocalFree(buffer);
  while (!text.empty() && (text.back() == '\n' || text.back() == '\r' ||
                           text.back() == ' ' || text.back() == '.')) {
    text.pop_back();
  }
  return text;
}

// Ctrl+C reaches every process on the console. This tool stays and reports
// what the programs did.
BOOL WINAPI ConsoleHandler(DWORD type) {
  return type == CTRL_C_EVENT || type == CTRL_BREAK_EVENT;
}

struct Handle {
  HANDLE value = nullptr;
  Handle() = default;
  explicit Handle(HANDLE h) : value(h) {}
  Handle(const Handle&) = delete;
  Handle& operator=(const Handle&) = delete;
  ~Handle() {
    if (value && value != INVALID_HANDLE_VALUE) CloseHandle(value);
  }
};

}  // namespace

ChildResult RunChildren(
    const std::vector<ChildSpec>& specs,
    const std::vector<std::pair<std::string, std::string>>& environment) {
  ChildResult result;
  SetEnvironment(environment);

  // Every program and everything it starts belongs to this job, and the job
  // ends with this tool.
  Handle job(CreateJobObjectW(nullptr, nullptr));
  if (job.value) {
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits = {};
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    SetInformationJobObject(job.value, JobObjectExtendedLimitInformation,
                            &limits, sizeof(limits));
  }
  SetConsoleCtrlHandler(ConsoleHandler, TRUE);

  std::vector<Handle> processes(specs.size());
  std::vector<bool> running(specs.size(), false);
  size_t running_count = 0;
  bool failed = false;
  auto fail = [&](size_t index, int code, const std::string& message) {
    if (failed) return;
    failed = true;
    result.ok = false;
    result.failed = index;
    result.exit_code = code;
    result.message = message;
    if (job.value) TerminateJobObject(job.value, 1);
  };

  for (size_t i = 0; i < specs.size() && !failed; ++i) {
    const ChildSpec& spec = specs[i];
    std::wstring command;
    for (const std::string& arg : spec.args) {
      if (!command.empty()) command += L' ';
      command += QuoteArgument(Widen(arg));
    }
    SECURITY_ATTRIBUTES inherit = {sizeof(inherit), nullptr, TRUE};
    Handle log;
    STARTUPINFOW startup = {};
    startup.cb = sizeof(startup);
    startup.dwFlags = STARTF_USESTDHANDLES;
    startup.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
    startup.hStdOutput = GetStdHandle(STD_OUTPUT_HANDLE);
    startup.hStdError = GetStdHandle(STD_ERROR_HANDLE);
    if (!spec.log_path.empty()) {
      log.value = CreateFileW(Widen(spec.log_path).c_str(), FILE_APPEND_DATA,
                              FILE_SHARE_READ | FILE_SHARE_WRITE, &inherit,
                              OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
      if (log.value == INVALID_HANDLE_VALUE) {
        fail(i, 1, "cannot open " + spec.log_path + ": " + LastErrorText(GetLastError()));
        break;
      }
      startup.hStdOutput = log.value;
      startup.hStdError = log.value;
    }
    PROCESS_INFORMATION info = {};
    // Suspended until it is in the job, so nothing it starts can get out.
    if (!CreateProcessW(nullptr, command.data(), nullptr, nullptr, TRUE,
                        CREATE_SUSPENDED, nullptr, nullptr, &startup, &info)) {
      fail(i, 1,
           "cannot start '" + spec.args[0] + "': " + LastErrorText(GetLastError()));
      break;
    }
    if (job.value) AssignProcessToJobObject(job.value, info.hProcess);
    ResumeThread(info.hThread);
    CloseHandle(info.hThread);
    processes[i].value = info.hProcess;
    running[i] = true;
    ++running_count;
  }

  while (running_count > 0) {
    for (size_t i = 0; i < specs.size(); ++i) {
      if (!running[i]) continue;
      if (WaitForSingleObject(processes[i].value, 0) != WAIT_OBJECT_0) continue;
      DWORD code = 0;
      GetExitCodeProcess(processes[i].value, &code);
      running[i] = false;
      --running_count;
      if (code != 0) {
        std::string message;
        if (code >= 0xC0000000u) {
          char hex[32];
          std::snprintf(hex, sizeof(hex), "0x%08lX", static_cast<unsigned long>(code));
          message = "ended abnormally (code " + std::string(hex) + ", for example Ctrl+C)";
        }
        fail(i, static_cast<int>(code), message);
      }
    }
    if (running_count > 0) Sleep(100);
  }
  SetConsoleCtrlHandler(ConsoleHandler, FALSE);
  return result;
}

std::string ExecutableFolder(const char* argv0) {
  (void)argv0;
  wchar_t buffer[32768];
  const DWORD size = GetModuleFileNameW(nullptr, buffer, 32768);
  if (size == 0 || size >= 32768) return std::string();
  std::error_code error;
  const std::filesystem::path folder =
      std::filesystem::path(std::wstring(buffer, size)).parent_path();
  return folder.string();
}

#else  // POSIX

namespace {

void DoNothing(int) {}

// Ctrl+C reaches every process of the terminal's foreground group. This tool
// stays and reports what the programs did; a handler (not "ignore") is used
// because a handler is reset when a program is started, "ignore" would not be.
class InterruptHandler {
 public:
  InterruptHandler() {
    struct sigaction action = {};
    action.sa_handler = DoNothing;
    sigemptyset(&action.sa_mask);
    action.sa_flags = SA_RESTART;  // the tool may be writing files meanwhile
    sigaction(SIGINT, &action, &previous_);
  }
  ~InterruptHandler() { sigaction(SIGINT, &previous_, nullptr); }
  InterruptHandler(const InterruptHandler&) = delete;
  InterruptHandler& operator=(const InterruptHandler&) = delete;

 private:
  struct sigaction previous_ = {};
};

// Starts one program. Returns its process id, or -1 with @error set. Returns
// only after the program has really started, so a missing program is reported
// here and not as an exit code.
pid_t Spawn(const ChildSpec& spec, std::string* error) {
  int log_fd = -1;
  if (!spec.log_path.empty()) {
    log_fd = open(spec.log_path.c_str(), O_WRONLY | O_CREAT | O_APPEND, 0644);
    if (log_fd < 0) {
      *error = "cannot open " + spec.log_path + ": " + std::strerror(errno);
      return -1;
    }
  }
  int report[2];
  if (pipe(report) != 0) {
    *error = std::string("pipe failed: ") + std::strerror(errno);
    if (log_fd >= 0) close(log_fd);
    return -1;
  }
  fcntl(report[1], F_SETFD, FD_CLOEXEC);

  std::vector<char*> argv;
  for (const std::string& arg : spec.args) {
    argv.push_back(const_cast<char*>(arg.c_str()));
  }
  argv.push_back(nullptr);

  const pid_t parent = getpid();
  const pid_t pid = fork();
  if (pid == 0) {
    // Only calls that are safe between fork and exec from here on.
#ifdef __linux__
    prctl(PR_SET_PDEATHSIG, SIGTERM);
    if (getppid() != parent) _exit(1);
#else
    (void)parent;
#endif
    if (log_fd >= 0) {
      dup2(log_fd, 1);
      dup2(log_fd, 2);
      close(log_fd);
    }
    close(report[0]);
    execvp(argv[0], argv.data());
    const int code = errno;
    const ssize_t ignored = write(report[1], &code, sizeof(code));
    (void)ignored;
    _exit(127);
  }
  if (log_fd >= 0) close(log_fd);
  close(report[1]);
  if (pid < 0) {
    *error = std::string("fork failed: ") + std::strerror(errno);
    close(report[0]);
    return -1;
  }
  int exec_error = 0;
  ssize_t got;
  do {
    got = read(report[0], &exec_error, sizeof(exec_error));
  } while (got < 0 && errno == EINTR);
  close(report[0]);
  if (got == static_cast<ssize_t>(sizeof(exec_error))) {
    int status = 0;
    waitpid(pid, &status, 0);
    *error = "cannot start '" + spec.args[0] + "': " + std::strerror(exec_error);
    return -1;
  }
  return pid;
}

}  // namespace

ChildResult RunChildren(
    const std::vector<ChildSpec>& specs,
    const std::vector<std::pair<std::string, std::string>>& environment) {
  ChildResult result;
  SetEnvironment(environment);
  InterruptHandler interrupt_handler;

  std::vector<pid_t> pids(specs.size(), -1);
  size_t running_count = 0;
  bool failed = false;
  auto stop_others = [&] {
    for (pid_t pid : pids) {
      if (pid > 0) kill(pid, SIGTERM);
    }
  };
  auto fail = [&](size_t index, int code, const std::string& message) {
    if (failed) return;
    failed = true;
    result.ok = false;
    result.failed = index;
    result.exit_code = code;
    result.message = message;
    stop_others();
  };

  for (size_t i = 0; i < specs.size() && !failed; ++i) {
    std::string error;
    pids[i] = Spawn(specs[i], &error);
    if (pids[i] < 0) {
      fail(i, 1, error);
    } else {
      ++running_count;
    }
  }

  while (running_count > 0) {
    int status = 0;
    const pid_t done = waitpid(-1, &status, 0);
    if (done < 0) {
      if (errno == EINTR) continue;
      break;
    }
    for (size_t i = 0; i < pids.size(); ++i) {
      if (pids[i] != done) continue;
      pids[i] = -1;
      --running_count;
      if (WIFEXITED(status) && WEXITSTATUS(status) != 0) {
        fail(i, WEXITSTATUS(status), "");
      } else if (WIFSIGNALED(status)) {
        fail(i, 128 + WTERMSIG(status),
             "stopped by signal " + std::to_string(WTERMSIG(status)) +
                 " (for example Ctrl+C)");
      }
      break;
    }
  }
  return result;
}

std::string ExecutableFolder(const char* argv0) {
  std::error_code error;
  std::filesystem::path exe;
#ifdef __linux__
  exe = std::filesystem::read_symlink("/proc/self/exe", error);
  if (error) exe.clear();
#endif
  if (exe.empty() && argv0 && *argv0) {
    exe = std::filesystem::absolute(argv0, error);
  }
  return exe.empty() ? std::string() : exe.parent_path().string();
}

#endif
