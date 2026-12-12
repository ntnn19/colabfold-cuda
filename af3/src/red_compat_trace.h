// Added by Biomni. SPDX-License-Identifier: Apache-2.0
// Host-only, header-only native diagnostics. Little-endian IEEE754 binary32 /
// uint32 payloads; no append, overwrite, framework, or device pointer access.
#ifndef AF3_RED_COMPAT_TRACE_H_
#define AF3_RED_COMPAT_TRACE_H_

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <fcntl.h>
#include <unistd.h>

namespace af3compat {

struct Trace {
  std::string dir;
  uint64_t seed;
  int group;

  Trace(std::string directory, uint64_t inputSeed, int inputGroup)
      : dir(std::move(directory)), seed(inputSeed), group(inputGroup) {
    if (group < 0) throw std::invalid_argument("Negative AF3 trace group");
    if (!dir.empty()) std::filesystem::create_directories(dir);
  }

  void floats(const char* stage, int step, const float* data, std::size_t n) const {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559,
                  "AF3 tracing requires IEEE754 binary32");
    write(stage, step, data, n, "f32");
  }
  void words(const char* stage, int step, const uint32_t* data, std::size_t n) const {
    static_assert(sizeof(uint32_t) == 4, "AF3 tracing requires uint32");
    write(stage, step, data, n, "u32");
  }

 private:
  void write(const char* stage, int step, const void* data, std::size_t n,
             const char* extension) const {
    if (dir.empty()) return;
    if (!stage || std::strlen(stage) < 3 || stage[0] < '0' || stage[0] > '9' ||
        stage[1] < '0' || stage[1] > '9' || stage[2] != '_')
      throw std::invalid_argument("AF3 trace stage needs a two-digit prefix");
    for (const char* c = stage; *c; ++c)
      if (!((*c >= 'a' && *c <= 'z') || (*c >= 'A' && *c <= 'Z') ||
            (*c >= '0' && *c <= '9') || *c == '_' || *c == '-'))
        throw std::invalid_argument("Unsafe AF3 trace stage");
    if (n && !data) throw std::invalid_argument("Null AF3 trace data");
    char prefix[96], suffix[48];
    std::snprintf(prefix, sizeof(prefix), "%04d_seed_%llu_", group,
                  static_cast<unsigned long long>(seed));
    std::snprintf(suffix, sizeof(suffix), "_step_%04d.%s", step, extension);
    const std::filesystem::path path =
        std::filesystem::path(dir) / (std::string(prefix) + stage + suffix);
    // Exclusive creation is atomic, including simultaneous duplicate writers.
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0644);
    if (fd < 0)
      throw std::runtime_error("AF3 trace refuses existing/unwritable file " +
                               path.string() + ": " + std::strerror(errno));
    try {
      unsigned char bytes[4096];
      const auto* input = static_cast<const unsigned char*>(data);
      for (std::size_t at = 0; at < n;) {
        const std::size_t count = std::min<std::size_t>(n - at, sizeof(bytes) / 4);
        for (std::size_t i = 0; i < count; ++i) {
          uint32_t word;
          std::memcpy(&word, input + (at + i) * 4, 4);
          for (unsigned int b = 0; b < 4; ++b)
            bytes[i * 4 + b] = static_cast<unsigned char>(word >> (8 * b));
        }
        std::size_t done = 0;
        while (done < count * 4) {
          const ssize_t written = ::write(fd, bytes + done, count * 4 - done);
          if (written < 0 && errno == EINTR) continue;
          if (written <= 0) throw std::runtime_error("AF3 trace write failed: " + path.string());
          done += static_cast<std::size_t>(written);
        }
        at += count;
      }
    } catch (...) {
      ::close(fd);
      ::unlink(path.c_str());  // only our own exclusively created partial file
      throw;
    }
    if (::close(fd) != 0)
      throw std::runtime_error("AF3 trace close failed: " + path.string());
  }
};

}  // namespace af3compat
#endif  // AF3_RED_COMPAT_TRACE_H_
