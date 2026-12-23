#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

#include <nlohmann/json.hpp>

#include <executorch/extension/module/module.h>
#include <executorch/extension/tensor/tensor.h>
#include <executorch/runtime/backend/interface.h>
#include <executorch/runtime/core/error.h>
#include <executorch/runtime/core/evalue.h>
#include <executorch/runtime/core/exec_aten/exec_aten.h>
#include <executorch/runtime/core/exec_aten/util/scalar_type_util.h>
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

std::vector<uint8_t> read_binary(const std::string& path) {
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs) {
    throw std::runtime_error("cannot open file: " + path);
  }
  const auto sz = ifs.tellg();
  if (sz < 0) {
    throw std::runtime_error("cannot stat file: " + path);
  }
  std::vector<uint8_t> buf(static_cast<size_t>(sz));
  ifs.seekg(0, std::ios::beg);
  if (sz > 0 && !ifs.read(reinterpret_cast<char*>(buf.data()), sz)) {
    throw std::runtime_error("cannot read file: " + path);
  }
  return buf;
}

std::string read_text(const std::string& path) {
  auto buf = read_binary(path);
  return std::string(buf.begin(), buf.end());
}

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

std::string parent_dir(const std::string& path) {
  const auto pos = path.find_last_of("/\\");
  if (pos == std::string::npos) {
    return ".";
  }
  return path.substr(0, pos);
}

ScalarType parse_dtype(const std::string& dt) {
  if (dt == "float32" || dt == "torch.float32") {
    return ScalarType::Float;
  }
  if (dt == "float16" || dt == "torch.float16") {
    return ScalarType::Half;
  }
  if (dt == "bfloat16" || dt == "torch.bfloat16") {
    return ScalarType::BFloat16;
  }
  if (dt == "bool" || dt == "torch.bool") {
    return ScalarType::Bool;
  }
  if (dt == "int64" || dt == "torch.int64") {
    return ScalarType::Long;
  }
  if (dt == "int32" || dt == "torch.int32") {
    return ScalarType::Int;
  }
  if (dt == "uint8" || dt == "torch.uint8") {
    return ScalarType::Byte;
  }
  throw std::runtime_error("unsupported input dtype: " + dt);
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
      bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
  } else if (exp == 0x1F) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

float bfloat16_to_float(uint16_t b) {
  const uint32_t bits = static_cast<uint32_t>(b) << 16;
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

std::vector<float> tensor_to_floats(const executorch::aten::Tensor& t) {
  const size_t n = static_cast<size_t>(t.numel());
  std::vector<float> out(n);
  const auto st = t.scalar_type();
  if (st == ScalarType::Float) {
    const float* p = t.const_data_ptr<float>();
    std::copy(p, p + n, out.begin());
    return out;
  }
  if (st == ScalarType::Half) {
    const uint16_t* p = reinterpret_cast<const uint16_t*>(t.const_data_ptr());
    for (size_t i = 0; i < n; ++i) {
      out[i] = half_to_float(p[i]);
    }
    return out;
  }
  if (st == ScalarType::BFloat16) {
    const uint16_t* p = reinterpret_cast<const uint16_t*>(t.const_data_ptr());
    for (size_t i = 0; i < n; ++i) {
      out[i] = bfloat16_to_float(p[i]);
    }
    return out;
  }
  throw std::runtime_error("unsupported output dtype code: " + std::to_string(static_cast<int>(st)));
}

double compute_mae(const std::vector<float>& ref, const std::vector<float>& got) {
  const size_t n = std::min(ref.size(), got.size());
  if (n == 0) {
    return -1.0;
  }
  double sum = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double d = std::abs(static_cast<double>(ref[i]) - static_cast<double>(got[i]));
    if (std::isnan(d) || std::isinf(d)) {
      return 999.0;
    }
    sum += d;
  }
  return sum / static_cast<double>(n);
}

std::string err_name(Error e) {
  return std::string(executorch::runtime::to_string(e)) + " (" + std::to_string(static_cast<int>(e)) + ")";
}

std::vector<float> bytes_to_floats(const std::vector<uint8_t>& raw) {
  const size_t n = raw.size() / sizeof(float);
  std::vector<float> out(n);
  if (n > 0) {
    std::memcpy(out.data(), raw.data(), n * sizeof(float));
  }
  return out;
}

json run_case(const std::string& base_dir, const json& item, int warm_runs) {
  json res;
  const std::string name = item.at("name").get<std::string>();
  const std::string pte_name = item.at("pte").get<std::string>();
  const std::string pte_path = base_dir + "/" + pte_name;
  res["name"] = name;
  res["pte"] = pte_name;
  std::cerr << "[probe] running " << name << " ..." << std::endl;

  try {
    std::ifstream sz_in(pte_path, std::ios::binary | std::ios::ate);
    if (!sz_in) {
      throw std::runtime_error("missing pte file: " + pte_path);
    }
    res["pte_bytes"] = static_cast<long long>(sz_in.tellg());
    sz_in.close();

    std::unique_ptr<Module> mod;
    const auto t0 = std::chrono::steady_clock::now();
    if (item.contains("data_map") && item["data_map"].is_string() && !item["data_map"].get<std::string>().empty()) {
      const std::string ptd_path = base_dir + "/" + item["data_map"].get<std::string>();
      mod = std::make_unique<Module>(pte_path, ptd_path, Module::LoadMode::Mmap);
    } else {
      mod = std::make_unique<Module>(pte_path, Module::LoadMode::Mmap);
    }
    const Error load_err = mod->load_forward();
    const auto t1 = std::chrono::steady_clock::now();
    res["load_ms"] = std::round(std::chrono::duration<double, std::milli>(t1 - t0).count() * 10.0) / 10.0;
    if (load_err != Error::Ok) {
      res["status"] = "err";
      res["stage"] = "load_forward";
      res["error"] = err_name(load_err);
      return res;
    }

    std::vector<std::vector<uint8_t>> input_bufs;
    std::vector<TensorPtr> input_tensors;
    std::vector<EValue> evs;
    const auto& in_specs = item.at("inputs");
    input_bufs.reserve(in_specs.size());
    input_tensors.reserve(in_specs.size());
    evs.reserve(in_specs.size());

    for (const auto& spec : in_specs) {
      const std::string fn = spec.at("file").get<std::string>();
      const std::string dt = spec.at("dtype").get<std::string>();
      std::vector<SizesType> shape;
      for (const auto& d : spec.at("shape")) {
        shape.push_back(static_cast<SizesType>(d.get<int64_t>()));
      }
      input_bufs.push_back(read_binary(base_dir + "/" + fn));
      TensorPtr tp = make_tensor_ptr(shape, input_bufs.back().data(), parse_dtype(dt));
      evs.emplace_back(tp);
      input_tensors.push_back(std::move(tp));
    }

    const auto f0 = std::chrono::steady_clock::now();
    auto first_res = mod->forward(evs);
    const auto f1 = std::chrono::steady_clock::now();
    res["first_ms"] = std::round(std::chrono::duration<double, std::milli>(f1 - f0).count() * 10.0) / 10.0;
    if (!first_res.ok()) {
      res["status"] = "err";
      res["stage"] = "first_forward";
      res["error"] = err_name(first_res.error());
      return res;
    }

    double sum_ms = 0.0;
    double min_ms = std::numeric_limits<double>::max();
    std::vector<EValue> last_out = std::move(first_res.get());
    for (int r = 0; r < warm_runs; ++r) {
      const auto r0 = std::chrono::steady_clock::now();
      auto run_res = mod->forward(evs);
      const auto r1 = std::chrono::steady_clock::now();
      if (!run_res.ok()) {
        res["status"] = "err";
        res["stage"] = "warm_forward";
        res["error"] = err_name(run_res.error());
        return res;
      }
      last_out = std::move(run_res.get());
      const double dt = std::chrono::duration<double, std::milli>(r1 - r0).count();
      sum_ms += dt;
      if (dt < min_ms) {
        min_ms = dt;
      }
    }
    if (warm_runs > 0) {
      res["warm_avg_ms"] = std::round((sum_ms / warm_runs) * 10.0) / 10.0;
      res["warm_min_ms"] = std::round(min_ms * 10.0) / 10.0;
    }

    double max_mae = 0.0;
    if (item.contains("outputs")) {
      const auto& ref_files = item.at("outputs");
      const size_t check_n = std::min(ref_files.size(), last_out.size());
      res["output_count"] = last_out.size();
      res["output_dtypes"] = json::array();
      for (size_t j = 0; j < check_n; ++j) {
        const auto& ot = last_out[j].toTensor();
        res["output_dtypes"].push_back(static_cast<int>(ot.scalar_type()));
        const auto ref = bytes_to_floats(read_binary(base_dir + "/" + ref_files[j].get<std::string>()));
        const auto got = tensor_to_floats(ot);
        if (ref.size() != got.size()) {
          res["status"] = "err";
          res["stage"] = "mae_shape";
          res["error"] = "output size mismatch: ref=" + std::to_string(ref.size()) + " got=" + std::to_string(got.size());
          return res;
        }
        const double mae = compute_mae(ref, got);
        if (mae > max_mae) {
          max_mae = mae;
        }
      }
    }
    res["mae"] = max_mae;
    res["status"] = "ok";
    std::cerr << "[probe] " << name << " ok load=" << res["load_ms"] << "ms first=" << res["first_ms"]
              << "ms warm=" << (res.contains("warm_avg_ms") ? res["warm_avg_ms"].get<double>() : 0.0)
              << "ms mae=" << max_mae << std::endl;
  } catch (const std::exception& e) {
    res["status"] = "err";
    res["error"] = e.what();
    std::cerr << "[probe] " << name << " err: " << e.what() << std::endl;
  }
  return res;
}

std::unordered_set<std::string> split_csv(const std::string& s) {
  std::unordered_set<std::string> out;
  std::istringstream iss(s);
  std::string tok;
  while (std::getline(iss, tok, ',')) {
    if (!tok.empty()) {
      out.insert(tok);
    }
  }
  return out;
}

}

int main(int argc, char** argv) {
  executorch::runtime::runtime_init();

  std::string manifest_path;
  std::string single_pte;
  std::string data_map_path;
  std::string out_path;
  std::string only_csv;
  int warm_runs = 5;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--manifest" && i + 1 < argc) {
      manifest_path = argv[++i];
    } else if (arg == "--pte" && i + 1 < argc) {
      single_pte = argv[++i];
    } else if (arg == "--data-map" && i + 1 < argc) {
      data_map_path = argv[++i];
    } else if (arg == "--out" && i + 1 < argc) {
      out_path = argv[++i];
    } else if (arg == "--only" && i + 1 < argc) {
      only_csv = argv[++i];
    } else if (arg == "--runs" && i + 1 < argc) {
      warm_runs = std::atoi(argv[++i]);
    } else {
      std::cerr << "Usage: vk_probe_runner (--manifest path | --pte path) [--data-map ptd] [--runs N] [--only a,b] [--out report.json]\n";
      return 2;
    }
  }

  json root;
  root["ctx"] = "shell";
  auto* vk_backend = executorch::runtime::get_backend_class("VulkanBackend");
  root["vulkan_backend_registered"] = (vk_backend != nullptr);
  root["vulkan_backend_available"] = (vk_backend != nullptr && vk_backend->is_available());
  root["mem_total_kb"] = parse_proc_kb("/proc/meminfo", "MemTotal:");
  root["mem_avail_kb_before"] = parse_proc_kb("/proc/meminfo", "MemAvailable:");
  root["results"] = json::array();

  if (!single_pte.empty()) {
    try {
      const auto t0 = std::chrono::steady_clock::now();
      std::unique_ptr<Module> mod;
      if (!data_map_path.empty()) {
        mod = std::make_unique<Module>(single_pte, data_map_path, Module::LoadMode::Mmap);
      } else {
        mod = std::make_unique<Module>(single_pte, Module::LoadMode::Mmap);
      }
      const Error err = mod->load_forward();
      const auto t1 = std::chrono::steady_clock::now();
      json res;
      res["pte"] = single_pte;
      res["load_ms"] = std::round(std::chrono::duration<double, std::milli>(t1 - t0).count() * 10.0) / 10.0;
      if (err == Error::Ok) {
        res["status"] = "ok";
      } else {
        res["status"] = "err";
        res["error"] = err_name(err);
      }
      root["results"].push_back(res);
    } catch (const std::exception& e) {
      json res;
      res["pte"] = single_pte;
      res["status"] = "err";
      res["error"] = e.what();
      root["results"].push_back(res);
    }
  } else if (!manifest_path.empty()) {
    const std::string base_dir = parent_dir(manifest_path);
    const json manifest = json::parse(read_text(manifest_path));
    const auto only = split_csv(only_csv);
    for (const auto& item : manifest.at("cases")) {
      const std::string name = item.at("name").get<std::string>();
      if (!only.empty() && only.count(name) == 0) {
        continue;
      }
      root["results"].push_back(run_case(base_dir, item, warm_runs));
    }
  } else {
    std::cerr << "Error: pass --manifest or --pte\n";
    return 2;
  }

  root["vm_hwm_kb"] = parse_proc_kb("/proc/self/status", "VmHWM:");
  root["mem_avail_kb_after"] = parse_proc_kb("/proc/meminfo", "MemAvailable:");

  const std::string dumped = root.dump(2);
  if (!out_path.empty()) {
    std::ofstream ofs(out_path);
    if (!ofs) {
      std::cerr << "Error: cannot write " << out_path << "\n";
      return 1;
    }
    ofs << dumped << "\n";
  }
  std::cout << dumped << std::endl;

  for (const auto& r : root["results"]) {
    if (r.value("status", "err") != "ok") {
      return 1;
    }
  }
  return 0;
}
