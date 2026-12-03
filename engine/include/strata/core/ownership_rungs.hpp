#pragma once
// The live RungIO implementations behind the ownership map (ownership_map.hpp): the engine's own expert cache (card 1)
// and a card reached through RemoteExperts over a seabraid channel.  The map decides the order and the recovery; these
// only move bytes and report which of the four IoStatus cases happened.
//
// DESIGN GATE
//   Owner    : "how a slot of THIS kind of rung is read, written and checked".  The residency tables stay with their
//              owners (host_res and the device tables: the engine; held[]: RemoteExperts); these adapters only call them.
//   Contract : PrimaryRung, RemoteRung, FallbackRung below.  ENGINE THREAD ONLY, at a quiet window boundary: no layer request in flight
//              (RemoteExperts' fence drains its own), no adapt copy in flight (the caller checks), no other writer.
//   Size     : header <= 130, cpp <= 220 (the pyramid's FallbackRung: ~30 + ~40).
//   Failure  : never throws, never aborts.  A write that started and did not complete is kFailed with the rung's view
//              unchanged (the map then rewrites the staged blob or closes the rung); a channel timeout is kTimeout (the
//              card is already closed by RemoteExperts).
//   Checker  : the map's own test drives fake rungs through every status (tests/core/ownership_map_test.cpp); these two
//              need a GPU and are exercised by the live A/B (round line, card-closed line).  NOT host-tested.
//   Finish   : a live --retier-promote round line with committed pairs and zero STALE.
#include "strata/core/ownership_map.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace strata::core {
class ExpertCache;
class ExpertSource;
class FileExpertSource;
class RemoteExperts;

// Card 1: the engine's own cache.  `host_res` is the table the engine routes from (slot index or kNotResident per cell,
// layer-major); `publish(err)` pushes it to the device tables (the engine's res_upload).  Each write drains the device
// first and verifies the slot by read-back, so kOk means the bytes behind the new owner are the staged blob's.
class PrimaryRung : public RungIO {
public:
    PrimaryRung(ExpertCache& cache, std::vector<int32_t>& host_res, int64_t n_expert, std::function<bool(std::string&)> publish)
        : cache_(cache), res_(host_res), n_expert_(n_expert), publish_(std::move(publish)) {}
    IoStatus stage(int32_t layer, int32_t expert, std::vector<uint8_t>& out, std::string& err) override;
    IoStatus replace(int32_t layer, int32_t old_e, int32_t new_e, const std::vector<uint8_t>& bytes, std::string& err) override;

private:
    ExpertCache& cache_;
    std::vector<int32_t>& res_;
    int64_t n_expert_;
    std::function<bool(std::string&)> publish_;
};

// A card behind a seabraid channel.  stage() borrows the blob through the prompt path's cache read (copy_cached_blobs);
// replace() is ONE same-layer kTierSwap through seabraid_retier (drain, fence, ack, held[] adopted and checked).  The
// staged bytes are not sent: the channel has no blob-load op yet (channel v7's kTierLoadFromBlob, design M4), so the
// card reads the new expert from its own copy of the same pack.
class RemoteRung : public RungIO {
public:
    RemoteRung(RemoteExperts& re, ExpertSource& src, bool send_bytes = true)
        : re_(re), src_(src), send_bytes_(send_bytes) {}
    IoStatus stage(int32_t layer, int32_t expert, std::vector<uint8_t>& out, std::string& err) override;
    IoStatus replace(int32_t layer, int32_t old_e, int32_t new_e, const std::vector<uint8_t>& bytes, std::string& err) override;
    void set_file_moves(FileMover* mover, ReadCheck* check) { mover_ = mover; check_ = check; }
    IoStatus replace_from_fallback(int32_t layer, int32_t old_e, int32_t new_e, std::string& err) override;
    bool reads_files() const override { return mover_ != nullptr && mover_->active(); }
    int64_t file_reference_asks() const { return file_reference_asks_; }
    int64_t file_byte_fallbacks() const { return file_byte_fallbacks_; }

private:
    RemoteExperts& re_;
    ExpertSource& src_;
    bool send_bytes_;
    FileMover* mover_ = nullptr;
    ReadCheck* check_ = nullptr;
    int64_t file_reference_asks_ = 0, file_byte_fallbacks_ = 0;
};

class FallbackRung : public RungIO {
public:
    FallbackRung(FileExpertSource& src, bool excludes_helper_ram)
        : src_(src), excludes_helper_ram_(excludes_helper_ram) {}
    IoStatus stage(int32_t layer, int32_t expert, std::vector<uint8_t>& out, std::string& err) override;
    IoStatus replace(int32_t layer, int32_t old_e, int32_t new_e, const std::vector<uint8_t>& bytes, std::string& err) override;
    int64_t ram_hits() const { return ram_hits_; }
    int64_t file_reads() const { return file_reads_; }
    int64_t ram_installs() const { return ram_installs_; }
    int64_t ram_install_misses() const { return ram_install_misses_; }
    void set_read_check(ReadCheck* check) { check_ = check; }

private:
    FileExpertSource& src_;
    bool excludes_helper_ram_;
    int64_t ram_hits_ = 0, file_reads_ = 0, ram_installs_ = 0, ram_install_misses_ = 0;
    ReadCheck* check_ = nullptr;
};

// The ownership snapshot of a two-card engine as routing really resolves it today: card 1 (rung 0) if the engine's own
// table has the cell (seabraid_helper_begin skips anything card 1 holds, so card 1 wins a duplicate), else card 2 (rung 1) if
// the channel card holds it, else the fallback (rung 2).  `both` (optional) counts cells held by both cards: a wasted
// slot, not a second owner.  Engine thread (it reads the card's held[] view).
std::vector<int8_t> derive_rungs(const std::vector<int32_t>& host_res, const RemoteExperts& card2, int64_t layers, int64_t experts,
                                 int64_t* both);

}  // namespace strata::core
