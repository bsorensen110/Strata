#pragma once

#include <filesystem>
#include <string>

namespace strata::loop_bench {

bool make_fixture(const std::filesystem::path& dir, const std::filesystem::path& model,
                  const std::filesystem::path& pack, const std::filesystem::path& adapter,
                  int tokens, std::string& error);
bool validate_fixture(const std::filesystem::path& dir, std::string& error);
bool run_bench(const std::filesystem::path& dir, std::string& error);

}  // namespace strata::loop_bench
