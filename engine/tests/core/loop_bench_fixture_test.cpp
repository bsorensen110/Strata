#include "gguf_fixture.hpp"
#include "../../tools/loop_bench/fixture.hpp"
#include "loop_session.hpp"

#include <array>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;

namespace {
int failures = 0;
void check(bool value, const std::string& message) {
    if (!value) {
        std::fprintf(stderr, "FAIL: %s\n", message.c_str());
        ++failures;
    }
}

int run(const std::vector<std::string>& args) {
    const pid_t pid = fork();
    if (pid < 0) return -1;
    if (pid == 0) {
        std::vector<char*> argv;
        for (const auto& arg : args) argv.push_back(const_cast<char*>(arg.c_str()));
        argv.push_back(nullptr);
        execv(argv[0], argv.data());
        _exit(127);
    }
    int status = 0;
    if (waitpid(pid, &status, 0) != pid || !WIFEXITED(status)) return -1;
    return WEXITSTATUS(status);
}

bool same_file(const fs::path& a, const fs::path& b) {
    if (fs::file_size(a) != fs::file_size(b)) return false;
    std::ifstream x(a, std::ios::binary), y(b, std::ios::binary);
    std::array<char, 65536> bx{}, by{};
    while (x && y) {
        x.read(bx.data(), bx.size()); y.read(by.data(), by.size());
        if (x.gcount() != y.gcount() || std::memcmp(bx.data(), by.data(), size_t(x.gcount())) != 0) return false;
    }
    return x.eof() && y.eof();
}

bool helper_accepts_state(const fs::path& path, std::string& error) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) { error = "cannot read state"; return false; }
    const auto size = in.tellg();
    if (size <= 0) { error = "empty state"; return false; }
    std::vector<uint8_t> image(static_cast<size_t>(size));
    in.seekg(0);
    if (!in.read(reinterpret_cast<char*>(image.data()), size)) { error = "short state read"; return false; }
    seabraid::helper::LoopBootstrapV2View view{};
    if (seabraid::helper::loop_parse_bootstrap_v2(image.data(), image.size(), view, error) !=
        seabraid::helper::LoopProtocolParseStatus::kOk) return false;
    seabraid::helper::LoopStateBanks banks;
    return banks.bootstrap(view.state_image, view.state_bytes, 1, 1, error);
}

std::vector<fixture::Kv> metadata() {
    const std::string p = "qwen4exp.";
    return {fixture::str("general.architecture", "qwen4exp"),
            fixture::u32(p + "block_count", 48), fixture::u32(p + "embedding_length", 2560),
            fixture::u32(p + "attention.head_count", 24), fixture::u32(p + "attention.head_count_kv", 2),
            fixture::u32(p + "attention.key_length", 256), fixture::u32(p + "attention.value_length", 256),
            fixture::u32(p + "expert_count", 512), fixture::u32(p + "expert_used_count", 10),
            fixture::u32(p + "expert_feed_forward_length", 640),
            fixture::u32(p + "expert_shared_feed_forward_length", 640),
            fixture::u32(p + "ssm.conv_kernel", 4), fixture::u32(p + "ssm.state_size", 128),
            fixture::u32(p + "ssm.group_count", 16), fixture::u32(p + "ssm.time_step_rank", 48),
            fixture::u32(p + "ssm.inner_size", 6144), fixture::u32(p + "full_attention_interval", 4),
            fixture::u32(p + "hyper_connection.count", 4), fixture::u32(p + "hyper_connection.low_rank", 320),
            fixture::u32(p + "attention.indexer.head_count", 4), fixture::u32(p + "attention.indexer.key_length", 128),
            fixture::f32(p + "rope.freq_base", 1000000.0f),
            fixture::str_array("tokenizer.ggml.tokens", {"a", "b"})};
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) return 1;
    const fs::path root = fs::temp_directory_path() /
        ("strata-loop-fixture-" + std::to_string(getpid()) + "-" +
         std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directory(root);
    const fs::path model = root / "model.gguf", pack = root / "pack", adapter = root / "adapter.ckpt";
    fs::create_directory(pack);
    std::ofstream(adapter) << "fixture";
    fixture::write(model, metadata(), {});
    const std::string bench = argv[1], one = (root / "one").string(), two = (root / "two").string();
    const auto generate = [&](const std::string& dir) {
        return run({bench, "--make-fixture", dir, "--model", model.string(), "--pack", pack.string(),
                    "--adapter", adapter.string(), "--t", "16"});
    };
    check(run({bench, "--make-fixture", (root / "invalid").string(), "--model", model.string(), "--pack",
               pack.string(), "--adapter", adapter.string(), "--t", "17"}) != 0,
          "out-of-range token count is refused");
    check(generate(one) == 0, "first CLI fixture generation");
    check(generate(two) == 0, "second CLI fixture generation");
    if (!failures) {
        for (const char* name : {"geometry.json", "bench_meta.json", "activations.bin",
                                 "state.lsb2", "rope.rcp1", "positions.lph2"})
            check(same_file(fs::path(one) / "inputs" / name, fs::path(two) / "inputs" / name),
                  std::string("deterministic bytes: ") + name);
        std::string error;
        const bool helper_ok = helper_accepts_state(fs::path(one) / "inputs" / "state.lsb2", error);
        check(helper_ok, "helper state-bank parser accepts fixture: " + error);
        check(run({bench, "--dry-run", one}) == 0, "CLI dry run accepts generated fixture");
        check(generate(one) != 0, "refuse to overwrite existing fixture");
        {
            std::ofstream out(fs::path(one) / "inputs" / "geometry.json");
            out << "{\"tokens\":16,\"pass\":1,\"generation\":1,\"pos0\":0,\"hidden\":2560,"
                   "\"expert_slots\":160,\"extra\":1}";
        }
        check(run({bench, "--dry-run", one}) != 0, "helper oracle rejects extra geometry key");
        {
            std::ofstream out(fs::path(one) / "inputs" / "geometry.json");
            out << "{\"tokens\":16,\"pass\":1,\"generation\":1,\"pos0\":0,\"hidden\":2560,"
                   "\"expert_slots\":160,\"tokens\":16}";
        }
        check(run({bench, "--dry-run", one}) != 0, "helper oracle rejects duplicate geometry key");
        fs::copy_file(fs::path(two) / "inputs" / "geometry.json", fs::path(one) / "inputs" / "geometry.json",
                      fs::copy_options::overwrite_existing);
        {
            std::fstream pos(fs::path(one) / "inputs" / "positions.lph2", std::ios::binary | std::ios::in | std::ios::out);
            pos.seekp(12);
            pos.put(2);
        }
        check(run({bench, "--dry-run", one}) != 0, "stale positions are rejected");
        fs::remove(adapter);
        check(run({bench, "--dry-run", two}) != 0, "missing adapter path is rejected");
        check(run({bench, "--bench", two}) != 0, "unfinished eager path explicitly refuses execution");
    }
    std::error_code ec;
    fs::remove_all(root, ec);
    check(!ec, "clean up test directory");
    return failures ? 1 : 0;
}
