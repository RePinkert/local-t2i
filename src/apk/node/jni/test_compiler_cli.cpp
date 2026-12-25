#include "at2i_compiler_core.hpp"

#include <atomic>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <string>
#include <unistd.h>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: test_compiler_cli <inspect|compile-pte|compile-embed|compile-vae-bn|repack|sha256|hadamard-test> ..." << std::endl;
        return 2;
    }
    std::string cmd = argv[1];
    std::atomic<bool> cancel{false};
    std::string err;

    if (cmd == "inspect") {
        int fd = ::open(argv[2], O_RDONLY);
        if (fd < 0) {
            std::cerr << "open failed" << std::endl;
            return 1;
        }
        std::cout << at2i::inspect_safetensors_fd(fd, argv[2], -1) << std::endl;
        ::close(fd);
        return 0;
    }
    if (cmd == "sha256") {
        int fd = ::open(argv[2], O_RDONLY);
        if (fd < 0) {
            return 1;
        }
        std::string hex = at2i::sha256_fd(fd, nullptr, &cancel, err);
        ::close(fd);
        if (hex.empty()) {
            std::cerr << err << std::endl;
            return 1;
        }
        std::cout << hex << std::endl;
        return 0;
    }
    if (cmd == "compile-pte" && argc >= 6) {
        int fd = ::open(argv[2], O_RDONLY);
        if (fd < 0) return 1;
        int layer_base = std::stoi(argv[5]);
        std::string pfx = argc >= 7 ? argv[6] : "";
        bool has_cr = argc >= 8;
        bool force_cr = argc >= 8 && std::string(argv[7]) == "1";
        int gs = argc >= 9 ? std::stoi(argv[8]) : 256;
        bool ok = at2i::compile_pte_from_fd(fd, argv[3], argv[4], layer_base, pfx, has_cr, force_cr, gs, nullptr, &cancel, err);
        ::close(fd);
        if (!ok) {
            std::cerr << err << std::endl;
            return 1;
        }
        std::cout << "OK" << std::endl;
        return 0;
    }
    if (cmd == "compile-embed" && argc >= 4) {
        int fd = ::open(argv[2], O_RDONLY);
        if (fd < 0) return 1;
        std::string pfx = argc >= 5 ? argv[4] : "";
        bool has_cr = argc >= 6;
        bool force_cr = argc >= 6 && std::string(argv[5]) == "1";
        int gs = argc >= 7 ? std::stoi(argv[6]) : 256;
        bool ok = at2i::compile_embed_bin_fd(fd, argv[3], pfx, has_cr, force_cr, gs, nullptr, &cancel, err);
        ::close(fd);
        if (!ok) {
            std::cerr << err << std::endl;
            return 1;
        }
        std::cout << "OK" << std::endl;
        return 0;
    }
    if (cmd == "compile-vae-bn" && argc >= 4) {
        int fd = ::open(argv[2], O_RDONLY);
        if (fd < 0) return 1;
        std::string pfx = argc >= 5 ? argv[4] : "";
        bool ok = at2i::compile_vae_bn_fd(fd, argv[3], pfx, err);
        ::close(fd);
        if (!ok) {
            std::cerr << err << std::endl;
            return 1;
        }
        std::cout << "OK" << std::endl;
        return 0;
    }
    if (cmd == "repack" && argc >= 6) {
        bool ok = at2i::repack_dit_resolution(argv[2], argv[3], argv[4], argv[5], nullptr, &cancel, err);
        if (!ok) {
            std::cerr << err << std::endl;
            return 1;
        }
        std::cout << "OK" << std::endl;
        return 0;
    }
    if (cmd == "repack-quant" && argc >= 6) {
        bool ok = at2i::repack_quant(argv[2], argv[3], argv[4], argv[5], nullptr, &cancel, err);
        if (!ok) {
            std::cerr << err << std::endl;
            return 1;
        }
        std::cout << "OK" << std::endl;
        return 0;
    }
    if (cmd == "compile-lora-from-pte" && argc >= 8) {
        int layer_base = std::stoi(argv[5]);
        std::vector<at2i::LoraSpec> loras;
        for (int i = 6; i + 1 < argc; i += 2) {
            int lfd = ::open(argv[i], O_RDONLY);
            if (lfd < 0) return 1;
            at2i::LoraSpec sp;
            sp.fd = lfd;
            sp.strength = std::stof(argv[i + 1]);
            loras.push_back(sp);
        }
        bool ok = at2i::compile_dit_lora_from_pte(argv[2], argv[3], argv[4], layer_base, loras, nullptr, &cancel, err);
        for (const auto& sp : loras) ::close(sp.fd);
        if (!ok) {
            std::cerr << err << std::endl;
            return 1;
        }
        std::cout << "OK" << std::endl;
        return 0;
    }
    if (cmd == "hadamard-test" && argc >= 6) {
        int rows = std::stoi(argv[3]);
        int cols = std::stoi(argv[4]);
        int gs = std::stoi(argv[5]);
        std::vector<float> buf(static_cast<size_t>(rows) * cols);
        std::ifstream ifs(argv[2], std::ios::binary);
        ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size() * 4));
        at2i::inverse_regular_hadamard_rows(buf.data(), rows, cols, gs);
        std::ofstream ofs(argv[2], std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size() * 4));
        return 0;
    }
    std::cerr << "bad args" << std::endl;
    return 2;
}
