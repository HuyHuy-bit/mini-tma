#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include "Vgpu.h"
#include "verilated.h"

namespace {

constexpr int kAddrBits = 16;
constexpr int kDataBits = 16;
constexpr int kChannels = 4;
constexpr int kProgAddrBits = 8;
constexpr int kProgDataBits = 16;
constexpr int kProgChannels = 1;
constexpr size_t kMemSize = 1u << kAddrBits;
constexpr size_t kProgSize = 1u << kProgAddrBits;

class DramTiming {
 public:
  DramTiming(int channels, int64_t latency, int64_t credit_per_cycle, int64_t cost_per_request)
      : channels_(channels),
        latency_(latency),
        credit_per_cycle_(credit_per_cycle),
        cost_per_request_(cost_per_request),
        has_seen_(channels, false),
        first_seen_(channels, 0),
        ready_(channels, false) {}

  std::vector<bool> step(const std::vector<bool>& valid) {
    for (int ch = 0; ch < channels_; ++ch) {
      if (!valid[ch]) {
        has_seen_[ch] = false;
        first_seen_[ch] = 0;
        ready_[ch] = false;
      } else if (!has_seen_[ch]) {
        has_seen_[ch] = true;
        first_seen_[ch] = cycle_;
      }
    }

    int64_t cap = credit_per_cycle_ + cost_per_request_ - 1;
    credit_ = std::min(credit_ + credit_per_cycle_, cap);

    std::vector<std::pair<int64_t, int>> due;
    due.reserve(channels_);
    for (int ch = 0; ch < channels_; ++ch) {
      if (valid[ch] && !ready_[ch] && (cycle_ - first_seen_[ch] >= latency_)) {
        due.emplace_back(first_seen_[ch], ch);
      }
    }
    std::sort(due.begin(), due.end());

    for (const auto& item : due) {
      int ch = item.second;
      if (credit_ < cost_per_request_) {
        break;
      }
      credit_ -= cost_per_request_;
      ready_[ch] = true;
      ++requests_;
    }

    ++cycle_;
    return ready_;
  }

  int64_t requests() const { return requests_; }

 private:
  int channels_;
  int64_t latency_;
  int64_t credit_per_cycle_;
  int64_t cost_per_request_;
  int64_t credit_ = 0;
  int64_t cycle_ = 0;
  int64_t requests_ = 0;
  std::vector<bool> has_seen_;
  std::vector<int64_t> first_seen_;
  std::vector<bool> ready_;
};

// Match test/helpers/memory.py MSB-first channel slicing:
// channel 0 is at the MSBs ((channels - 1) * width), channel (channels - 1) at LSBs (0).
inline uint16_t unpack_u16(uint64_t packed, int ch, int channels, int width) {
  int shift = (channels - 1 - ch) * width;
  uint64_t mask = (width == 64) ? ~0ULL : ((1ULL << width) - 1ULL);
  return static_cast<uint16_t>((packed >> shift) & mask);
}

inline bool unpack_bit(uint8_t packed, int ch, int channels) {
  int shift = channels - 1 - ch;
  return ((packed >> shift) & 1U) != 0U;
}

inline void pack_u16(uint64_t& dst, int ch, int channels, int width, uint16_t val) {
  int shift = (channels - 1 - ch) * width;
  dst |= (static_cast<uint64_t>(val) << shift);
}

inline void pack_bit(uint8_t& dst, int ch, int channels, bool val) {
  if (val) {
    int shift = channels - 1 - ch;
    dst |= static_cast<uint8_t>(1U << shift);
  }
}

std::vector<uint16_t> load_hex_file(const std::string& path, size_t max_len) {
  std::ifstream in(path);
  if (!in) {
    std::cerr << "Failed to open input file: " << path << "\n";
    std::exit(2);
  }
  std::vector<uint16_t> out(max_len, 0);
  size_t idx = 0;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty()) continue;
    uint32_t v = static_cast<uint32_t>(std::stoul(line, nullptr, 16));
    if (idx < max_len) {
      out[idx++] = static_cast<uint16_t>(v & 0xFFFFU);
    }
  }
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);

  std::string prog_path;
  std::string data_in_path;
  std::string data_out_path;
  uint16_t threads = 0;
  int64_t latency = 0;
  int64_t bw_num = kChannels;
  int64_t bw_den = 1;
  uint64_t max_cycles = 5000000ULL;
  bool debug = false;

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) {
        std::cerr << "Missing value for " << arg << "\n";
        std::exit(2);
      }
      return argv[++i];
    };
    if (arg == "--prog") prog_path = next();
    else if (arg == "--data-in") data_in_path = next();
    else if (arg == "--data-out") data_out_path = next();
    else if (arg == "--threads") threads = static_cast<uint16_t>(std::stoul(next()));
    else if (arg == "--latency") latency = std::stoll(next());
    else if (arg == "--bw-num") bw_num = std::stoll(next());
    else if (arg == "--bw-den") bw_den = std::stoll(next());
    else if (arg == "--max-cycles") max_cycles = std::stoull(next());
    else if (arg == "--debug") debug = true;
  }

  if (prog_path.empty() || data_in_path.empty() || threads == 0) {
    std::cerr << "Usage: --prog <hex> --data-in <hex> --threads <n> [--data-out <hex>] "
                 "[--latency N] [--bw-num N --bw-den D] [--max-cycles N]\n";
    return 2;
  }

  std::vector<uint16_t> prog_mem = load_hex_file(prog_path, kProgSize);
  std::vector<uint16_t> data_mem = load_hex_file(data_in_path, kMemSize);

  DramTiming prog_timing(kProgChannels, 0, kProgChannels, 1);
  DramTiming data_timing(kChannels, latency, bw_num, bw_den);

  Vgpu* dut = new Vgpu;
  auto tick = [&]() {
    dut->clk = 1;
    dut->eval();
    dut->clk = 0;
    dut->eval();
  };

  dut->clk = 0;
  dut->start = 0;
  dut->reset = 1;
  dut->device_control_write_enable = 0;
  dut->device_control_data = 0;
  dut->program_mem_read_ready = 0;
  dut->program_mem_read_data = 0;
  dut->data_mem_read_ready = 0;
  dut->data_mem_read_data = 0;
  dut->data_mem_write_ready = 0;
  dut->eval();
  tick();

  dut->reset = 0;
  dut->device_control_write_enable = 1;
  dut->device_control_data = threads;
  dut->eval();
  tick();

  dut->device_control_write_enable = 0;
  dut->start = 1;
  dut->eval();

  uint64_t cycles = 0;
  struct PrevOutputs {
    uint8_t done = 0;
    uint8_t data_mem_read_valid = 0;
    uint64_t data_mem_read_address = 0;
    uint8_t data_mem_write_valid = 0;
    uint64_t data_mem_write_address = 0;
    uint64_t data_mem_write_data = 0;
    uint8_t program_mem_read_valid = 0;
    uint16_t program_mem_read_address = 0;
  } prev;
  // Snapshot initial post-reset outputs (matching state before cycle 0 in test/helpers/setup.py).
  prev.done = dut->done;
  prev.data_mem_read_valid = dut->data_mem_read_valid;
  prev.data_mem_read_address = dut->data_mem_read_address;
  prev.data_mem_write_valid = dut->data_mem_write_valid;
  prev.data_mem_write_address = dut->data_mem_write_address;
  prev.data_mem_write_data = dut->data_mem_write_data;
  prev.program_mem_read_valid = dut->program_mem_read_valid;
  prev.program_mem_read_address = dut->program_mem_read_address;

  while (prev.done != 1) {
    if (cycles >= max_cycles) {
      std::cerr << "TIMEOUT after " << cycles << " cycles\n";
      delete dut;
      return 3;
    }

    // Data memory step (matching test/helpers/memory.py on pre-ReadOnly settled outputs)
    std::vector<bool> d_rvalid(kChannels, false);
    std::vector<bool> d_wvalid(kChannels, false);
    std::vector<bool> d_req(kChannels, false);
    std::vector<uint16_t> d_raddr(kChannels, 0);
    std::vector<uint16_t> d_waddr(kChannels, 0);
    std::vector<uint16_t> d_wdata(kChannels, 0);
    for (int ch = 0; ch < kChannels; ++ch) {
      d_rvalid[ch] = unpack_bit(prev.data_mem_read_valid, ch, kChannels);
      d_wvalid[ch] = unpack_bit(prev.data_mem_write_valid, ch, kChannels);
      d_req[ch] = d_rvalid[ch] || d_wvalid[ch];
      d_raddr[ch] = unpack_u16(prev.data_mem_read_address, ch, kChannels, kAddrBits);
      d_waddr[ch] = unpack_u16(prev.data_mem_write_address, ch, kChannels, kAddrBits);
      d_wdata[ch] = unpack_u16(prev.data_mem_write_data, ch, kChannels, kDataBits);
    }

    std::vector<bool> d_ready = data_timing.step(d_req);
    uint8_t d_rready_packed = 0;
    uint8_t d_wready_packed = 0;
    uint64_t d_rdata_packed = 0;
    for (int ch = 0; ch < kChannels; ++ch) {
      bool rr = d_ready[ch] && d_rvalid[ch];
      bool wr = d_ready[ch] && d_wvalid[ch];
      pack_bit(d_rready_packed, ch, kChannels, rr);
      pack_bit(d_wready_packed, ch, kChannels, wr);
      uint16_t rval = rr ? data_mem[d_raddr[ch]] : 0;
      pack_u16(d_rdata_packed, ch, kChannels, kDataBits, rval);
      if (wr) {
        data_mem[d_waddr[ch]] = d_wdata[ch];
      }
    }
    dut->data_mem_read_ready = d_rready_packed;
    dut->data_mem_read_data = d_rdata_packed;
    dut->data_mem_write_ready = d_wready_packed;

    // Program memory step
    std::vector<bool> p_req(kProgChannels, false);
    for (int ch = 0; ch < kProgChannels; ++ch) {
      p_req[ch] = unpack_bit(prev.program_mem_read_valid, ch, kProgChannels);
    }
    std::vector<bool> p_ready = prog_timing.step(p_req);
    uint8_t p_rready_packed = 0;
    uint16_t p_rdata_packed = 0;
    for (int ch = 0; ch < kProgChannels; ++ch) {
      bool rr = p_ready[ch] && p_req[ch];
      pack_bit(p_rready_packed, ch, kProgChannels, rr);
      uint16_t addr = unpack_u16(prev.program_mem_read_address, ch, kProgChannels, kProgAddrBits);
      uint16_t word = (rr && addr < kProgSize) ? prog_mem[addr] : 0;
      p_rdata_packed |= static_cast<uint16_t>(word) << ((kProgChannels - 1 - ch) * kProgDataBits);
    }
    dut->program_mem_read_ready = p_rready_packed;
    dut->program_mem_read_data = p_rdata_packed;

    // Settle combinational logic (matches await ReadOnly() before next RisingEdge)
    dut->eval();
    prev.done = dut->done;
    prev.data_mem_read_valid = dut->data_mem_read_valid;
    prev.data_mem_read_address = dut->data_mem_read_address;
    prev.data_mem_write_valid = dut->data_mem_write_valid;
    prev.data_mem_write_address = dut->data_mem_write_address;
    prev.data_mem_write_data = dut->data_mem_write_data;
    prev.program_mem_read_valid = dut->program_mem_read_valid;
    prev.program_mem_read_address = dut->program_mem_read_address;

    tick();
    ++cycles;
  }

  if (!data_out_path.empty()) {
    std::ofstream out(data_out_path);
    if (!out) {
      std::cerr << "Failed to open output file: " << data_out_path << "\n";
      delete dut;
      return 2;
    }
    for (size_t i = 0; i < kMemSize; ++i) {
      out << std::hex << data_mem[i] << "\n";
    }
  }

  std::cout << "cycles=" << cycles << " requests=" << data_timing.requests() << "\n";
  delete dut;
  return 0;
}
