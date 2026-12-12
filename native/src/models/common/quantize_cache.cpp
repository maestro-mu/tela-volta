#include "models/common/quantize.h"

#include "core/log.h"
#include "core/os.h"

#include <charconv>
#include <format>

namespace tela::quant {
namespace {

bool parse_u64(std::string_view sv, std::uint64_t& out) {
  if (sv.empty()) return false;
  const auto [end, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), out);
  return ec == std::errc{} && end == sv.data() + sv.size();
}

std::optional<std::uint64_t> parse_tmp_pid(std::string_view filename) {
  constexpr std::string_view k_marker = ".tmp.";
  const std::size_t pos = filename.rfind(k_marker);
  if (pos == std::string_view::npos) return std::nullopt;
  const std::string_view rest = filename.substr(pos + k_marker.size());
  const std::size_t dot = rest.find('.');
  std::uint64_t pid = 0, seq = 0;
  if (dot != std::string_view::npos && !parse_u64(rest.substr(dot + 1), seq)) return std::nullopt;
  if (!parse_u64(dot == std::string_view::npos ? rest : rest.substr(0, dot), pid) || pid == 0) return std::nullopt;
  return pid;
}

}

std::size_t sweep_stale_temps(const std::filesystem::path& cache_dir, std::string_view log_tag) noexcept {
  std::error_code ec;
  if (cache_dir.empty() || !std::filesystem::is_directory(cache_dir, ec) || ec) return 0;
  std::size_t removed = 0;
  for (const auto& entry : std::filesystem::directory_iterator(cache_dir, ec)) {
    if (ec) break;
    std::error_code file_ec;
    if (!entry.is_regular_file(file_ec) || file_ec) continue;
    const auto pid_opt = parse_tmp_pid(entry.path().filename().string());
    if (!pid_opt || os::is_process_alive(*pid_opt)) continue;
    if (std::filesystem::remove(entry.path(), file_ec) && !file_ec) ++removed;
  }
  if (removed > 0) log(log_tag, std::format("swept {} stale orphan .tmp file(s) from {}", removed, cache_dir.string()));
  return removed;
}

}
