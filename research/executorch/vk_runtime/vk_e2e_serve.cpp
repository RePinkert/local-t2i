#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include <nlohmann/json.hpp>

#include <executorch/extension/module/module.h>
#include <executorch/extension/tensor/tensor.h>
#include <executorch/runtime/backend/interface.h>
#include <executorch/runtime/core/error.h>
#include <executorch/runtime/core/evalue.h>
#include <executorch/runtime/core/exec_aten/exec_aten.h>
#include <executorch/runtime/platform/runtime.h>

using json = nlohmann::json;
using executorch::aten::ScalarType;
using executorch::aten::SizesType;
using executorch::extension::Module;
using executorch::extension::TensorPtr;
using executorch::extension::make_tensor_ptr;
using executorch::runtime::EValue;
using executorch::runtime::Error;

namespace {

long long parse_proc_kb(const std::string& path, const std::string& prefix) {
  std::ifstream ifs(path);
  if (!ifs) {
    return -1;
  }
  std::string line;
  while (std::getline(ifs, line)) {
    if (line.rfind(prefix, 0) == 0) {
      std::istringstream iss(line.substr(prefix.size()));
      long long val = -1;
      if (iss >> val) {
        return val;
      }
      return -1;
    }
  }
  return -1;
}

std::vector<uint8_t> read_binary(const std::string& path) {
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs) {
    throw std::runtime_error("cannot open: " + path);
  }
  const auto sz = ifs.tellg();
  std::vector<uint8_t> buf(static_cast<size_t>(sz));
  ifs.seekg(0, std::ios::beg);
  if (sz > 0 && !ifs.read(reinterpret_cast<char*>(buf.data()), sz)) {
    throw std::runtime_error("cannot read: " + path);
  }
  return buf;
}

ScalarType parse_dtype(const std::string& dt) {
  if (dt == "float32") return ScalarType::Float;
  if (dt == "float16") return ScalarType::Half;
  if (dt == "bfloat16") return ScalarType::BFloat16;
  if (dt == "bool") return ScalarType::Bool;
  if (dt == "int64") return ScalarType::Long;
  if (dt == "int32") return ScalarType::Int;
  if (dt == "uint8") return ScalarType::Byte;
  throw std::runtime_error("unsupported dtype: " + dt);
}

float half_to_float(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h >> 15) << 31;
  uint32_t exp = (h >> 10) & 0x1F;
  uint32_t mant = h & 0x03FF;
  uint32_t bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      exp = 1;
      while ((mant & 0x0400) == 0) {
        mant <<= 1;
        --exp;
      }
      mant &= 0x03FF;
      bits = sign | ((exp + 112) << 23) | (mant << 13);
    }
  } else if (exp == 0x1F) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 112) << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

void write_tensor_f32(const executorch::aten::Tensor& t, const std::string& path) {
  const size_t n = static_cast<size_t>(t.numel());
  std::vector<float> out(n);
  const auto st = t.scalar_type();
  if (st == ScalarType::Float) {
    const float* p = t.const_data_ptr<float>();
    std::copy(p, p + n, out.begin());
  } else if (st == ScalarType::Half) {
    const uint16_t* p = reinterpret_cast<const uint16_t*>(t.const_data_ptr());
    for (size_t i = 0; i < n; ++i) out[i] = half_to_float(p[i]);
  } else if (st == ScalarType::BFloat16) {
    const uint16_t* p = reinterpret_cast<const uint16_t*>(t.const_data_ptr());
    for (size_t i = 0; i < n; ++i) {
      uint32_t bits = static_cast<uint32_t>(p[i]) << 16;
      std::memcpy(&out[i], &bits, sizeof(float));
    }
  } else {
    throw std::runtime_error("unsupported output dtype: " + std::to_string(static_cast<int>(st)));
  }
  std::ofstream ofs(path, std::ios::binary);
  if (!ofs) {
    throw std::runtime_error("cannot write: " + path);
  }
  if (n > 0) {
    ofs.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(n * sizeof(float)));
  }
}

}

int main() {
  executorch::runtime::runtime_init();
  auto* vk = executorch::runtime::get_backend_class("VulkanBackend");
  if (vk == nullptr || !vk->is_available()) {
    std::cout << json{{"ok", false}, {"error", "VulkanBackend not available"}}.dump() << std::endl;
    return 2;
  }

  std::unordered_map<std::string, std::unique_ptr<Module>> mods;
  std::string line;
  while (std::getline(std::cin, line)) {
    if (line.empty()) continue;
    json resp;
    try {
      json req = json::parse(line);
      const std::string op = req.at("op").get<std::string>();
      if (op == "quit") {
        mods.clear();
        resp = {{"ok", true}, {"vm_hwm_kb", parse_proc_kb("/proc/self/status", "VmHWM:")}};
        std::cout << resp.dump() << std::endl;
        return 0;
      } else if (op == "load") {
        const std::string handle = req.at("handle").get<std::string>();
        const std::string path = req.at("pte").get<std::string>();
        const auto t0 = std::chrono::steady_clock::now();
        auto mod = std::make_unique<Module>(path, Module::LoadMode::Mmap);
        Error err = mod->load_forward();
        const auto t1 = std::chrono::steady_clock::now();
        if (err != Error::Ok) {
          throw std::runtime_error("load_forward failed: " + std::string(executorch::runtime::to_string(err)));
        }
        mods[handle] = std::move(mod);
        resp = {
            {"ok", true},
            {"load_ms", std::round(std::chrono::duration<double, std::milli>(t1 - t0).count() * 10.0) / 10.0},
            {"vm_hwm_kb", parse_proc_kb("/proc/self/status", "VmHWM:")},
        };
      } else if (op == "unload") {
        const std::string handle = req.at("handle").get<std::string>();
        mods.erase(handle);
        resp = {{"ok", true}, {"vm_hwm_kb", parse_proc_kb("/proc/self/status", "VmHWM:")}};
      } else if (op == "forward") {
        const std::string handle = req.at("handle").get<std::string>();
        auto it = mods.find(handle);
        if (it == mods.end()) {
          throw std::runtime_error("unknown handle: " + handle);
        }
        std::vector<std::vector<uint8_t>> bufs;
        std::vector<TensorPtr> tps;
        std::vector<EValue> evs;
        const auto& inputs = req.at("inputs");
        bufs.reserve(inputs.size());
        tps.reserve(inputs.size());
        evs.reserve(inputs.size());
        for (const auto& sp : inputs) {
          std::vector<SizesType> shape;
          for (const auto& d : sp.at("shape")) shape.push_back(static_cast<SizesType>(d.get<int64_t>()));
          bufs.push_back(read_binary(sp.at("file").get<std::string>()));
          TensorPtr tp = make_tensor_ptr(shape, bufs.back().data(), parse_dtype(sp.at("dtype").get<std::string>()));
          evs.emplace_back(tp);
          tps.push_back(std::move(tp));
        }
        const auto f0 = std::chrono::steady_clock::now();
        auto res = it->second->forward(evs);
        const auto f1 = std::chrono::steady_clock::now();
        if (!res.ok()) {
          throw std::runtime_error("forward failed: " + std::string(executorch::runtime::to_string(res.error())));
        }
        const auto& outs = req.at("outputs");
        const auto& got = res.get();
        if (got.size() < outs.size()) {
          throw std::runtime_error("output count mismatch");
        }
        json shapes = json::array();
        for (size_t i = 0; i < outs.size(); ++i) {
          const auto& ot = got[i].toTensor();
          write_tensor_f32(ot, outs[i].get<std::string>());
          json sh = json::array();
          for (auto d : ot.sizes()) sh.push_back(static_cast<int64_t>(d));
          shapes.push_back(sh);
        }
        resp = {
            {"ok", true},
            {"ms", std::round(std::chrono::duration<double, std::milli>(f1 - f0).count() * 10.0) / 10.0},
            {"shapes", shapes},
            {"vm_hwm_kb", parse_proc_kb("/proc/self/status", "VmHWM:")},
        };
      } else {
        throw std::runtime_error("unknown op: " + op);
      }
    } catch (const std::exception& e) {
      resp = {{"ok", false}, {"error", e.what()}};
    }
    std::cout << resp.dump() << std::endl;
  }
  return 0;
}
