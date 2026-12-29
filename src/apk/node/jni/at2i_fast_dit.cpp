#include "at2i_fast_dit.hpp"

#include <android/log.h>
#include <arm_neon.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace at2i {
namespace {

struct ANeuralNetworksDevice;
struct ANeuralNetworksModel;
struct ANeuralNetworksCompilation;
struct ANeuralNetworksExecution;
struct ANeuralNetworksMemory;

struct ANeuralNetworksOperandType {
    int32_t type;
    uint32_t dimensionCount;
    const uint32_t* dimensions;
    float scale;
    int32_t zeroPoint;
};

constexpr int32_t kNnNoError = 0;
constexpr int32_t kNnInt32 = 1;
constexpr int32_t kNnTensorInt32 = 4;
constexpr int32_t kNnTensorQuant8Asymm = 5;
constexpr int32_t kNnTensorQuant8AsymmSigned = 14;
constexpr int32_t kNnOpFullyConnected = 9;
constexpr int32_t kNnFusedNone = 0;
constexpr int32_t kNnPreferSustainedSpeed = 2;
constexpr int32_t kNnDevAccelerator = 4;

struct NnApi {
    bool loaded = false;
    bool ok = false;
    void* lib_nn = nullptr;
    void* lib_and = nullptr;

    int (*getDeviceCount)(uint32_t*) = nullptr;
    int (*getDevice)(uint32_t, ANeuralNetworksDevice**) = nullptr;
    int (*deviceGetName)(const ANeuralNetworksDevice*, const char**) = nullptr;
    int (*deviceGetType)(const ANeuralNetworksDevice*, int32_t*) = nullptr;
    int (*modelCreate)(ANeuralNetworksModel**) = nullptr;
    void (*modelFree)(ANeuralNetworksModel*) = nullptr;
    int (*modelAddOperand)(ANeuralNetworksModel*, const ANeuralNetworksOperandType*) = nullptr;
    int (*modelSetOperandValue)(ANeuralNetworksModel*, int32_t, const void*, size_t) = nullptr;
    int (*modelAddOperation)(ANeuralNetworksModel*, int32_t, uint32_t, const uint32_t*, uint32_t, const uint32_t*) = nullptr;
    int (*modelIdentifyInputsAndOutputs)(ANeuralNetworksModel*, uint32_t, const uint32_t*, uint32_t, const uint32_t*) = nullptr;
    int (*modelFinish)(ANeuralNetworksModel*) = nullptr;
    int (*modelGetSupported)(const ANeuralNetworksModel*, const ANeuralNetworksDevice* const*, uint32_t, bool*) = nullptr;
    int (*compCreateForDevices)(const ANeuralNetworksModel*, const ANeuralNetworksDevice* const*, uint32_t, ANeuralNetworksCompilation**) = nullptr;
    void (*compFree)(ANeuralNetworksCompilation*) = nullptr;
    int (*compSetPreference)(ANeuralNetworksCompilation*, int32_t) = nullptr;
    int (*compFinish)(ANeuralNetworksCompilation*) = nullptr;
    int (*execCreate)(const ANeuralNetworksCompilation*, ANeuralNetworksExecution**) = nullptr;
    void (*execFree)(ANeuralNetworksExecution*) = nullptr;
    int (*execSetReusable)(ANeuralNetworksExecution*, bool) = nullptr;
    int (*execSetInputFromMemory)(ANeuralNetworksExecution*, int32_t, const ANeuralNetworksOperandType*, const ANeuralNetworksMemory*, size_t, size_t) = nullptr;
    int (*execSetOutputFromMemory)(ANeuralNetworksExecution*, int32_t, const ANeuralNetworksOperandType*, const ANeuralNetworksMemory*, size_t, size_t) = nullptr;
    int (*execCompute)(ANeuralNetworksExecution*) = nullptr;
    int (*memCreateFromFd)(size_t, int, int, size_t, ANeuralNetworksMemory**) = nullptr;
    void (*memFree)(ANeuralNetworksMemory*) = nullptr;
    int (*shmCreate)(const char*, size_t) = nullptr;
};

std::mutex g_nn_mu;
NnApi g_nn;

bool init_nnapi() {
    std::lock_guard<std::mutex> lk(g_nn_mu);
    if (g_nn.loaded) return g_nn.ok;
    g_nn.loaded = true;
    g_nn.lib_nn = dlopen("libneuralnetworks.so", RTLD_NOW);
    g_nn.lib_and = dlopen("libandroid.so", RTLD_NOW);
    if (!g_nn.lib_nn || !g_nn.lib_and) return false;
    auto sym_nn = [&](const char* name) { return dlsym(g_nn.lib_nn, name); };
    g_nn.getDeviceCount = reinterpret_cast<decltype(g_nn.getDeviceCount)>(sym_nn("ANeuralNetworks_getDeviceCount"));
    g_nn.getDevice = reinterpret_cast<decltype(g_nn.getDevice)>(sym_nn("ANeuralNetworks_getDevice"));
    g_nn.deviceGetName = reinterpret_cast<decltype(g_nn.deviceGetName)>(sym_nn("ANeuralNetworksDevice_getName"));
    g_nn.deviceGetType = reinterpret_cast<decltype(g_nn.deviceGetType)>(sym_nn("ANeuralNetworksDevice_getType"));
    g_nn.modelCreate = reinterpret_cast<decltype(g_nn.modelCreate)>(sym_nn("ANeuralNetworksModel_create"));
    g_nn.modelFree = reinterpret_cast<decltype(g_nn.modelFree)>(sym_nn("ANeuralNetworksModel_free"));
    g_nn.modelAddOperand = reinterpret_cast<decltype(g_nn.modelAddOperand)>(sym_nn("ANeuralNetworksModel_addOperand"));
    g_nn.modelSetOperandValue = reinterpret_cast<decltype(g_nn.modelSetOperandValue)>(sym_nn("ANeuralNetworksModel_setOperandValue"));
    g_nn.modelAddOperation = reinterpret_cast<decltype(g_nn.modelAddOperation)>(sym_nn("ANeuralNetworksModel_addOperation"));
    g_nn.modelIdentifyInputsAndOutputs = reinterpret_cast<decltype(g_nn.modelIdentifyInputsAndOutputs)>(sym_nn("ANeuralNetworksModel_identifyInputsAndOutputs"));
    g_nn.modelFinish = reinterpret_cast<decltype(g_nn.modelFinish)>(sym_nn("ANeuralNetworksModel_finish"));
    g_nn.modelGetSupported = reinterpret_cast<decltype(g_nn.modelGetSupported)>(sym_nn("ANeuralNetworksModel_getSupportedOperationsForDevices"));
    g_nn.compCreateForDevices = reinterpret_cast<decltype(g_nn.compCreateForDevices)>(sym_nn("ANeuralNetworksCompilation_createForDevices"));
    g_nn.compFree = reinterpret_cast<decltype(g_nn.compFree)>(sym_nn("ANeuralNetworksCompilation_free"));
    g_nn.compSetPreference = reinterpret_cast<decltype(g_nn.compSetPreference)>(sym_nn("ANeuralNetworksCompilation_setPreference"));
    g_nn.compFinish = reinterpret_cast<decltype(g_nn.compFinish)>(sym_nn("ANeuralNetworksCompilation_finish"));
    g_nn.execCreate = reinterpret_cast<decltype(g_nn.execCreate)>(sym_nn("ANeuralNetworksExecution_create"));
    g_nn.execFree = reinterpret_cast<decltype(g_nn.execFree)>(sym_nn("ANeuralNetworksExecution_free"));
    g_nn.execSetReusable = reinterpret_cast<decltype(g_nn.execSetReusable)>(sym_nn("ANeuralNetworksExecution_setReusable"));
    g_nn.execSetInputFromMemory = reinterpret_cast<decltype(g_nn.execSetInputFromMemory)>(sym_nn("ANeuralNetworksExecution_setInputFromMemory"));
    g_nn.execSetOutputFromMemory = reinterpret_cast<decltype(g_nn.execSetOutputFromMemory)>(sym_nn("ANeuralNetworksExecution_setOutputFromMemory"));
    g_nn.execCompute = reinterpret_cast<decltype(g_nn.execCompute)>(sym_nn("ANeuralNetworksExecution_compute"));
    g_nn.memCreateFromFd = reinterpret_cast<decltype(g_nn.memCreateFromFd)>(sym_nn("ANeuralNetworksMemory_createFromFd"));
    g_nn.memFree = reinterpret_cast<decltype(g_nn.memFree)>(sym_nn("ANeuralNetworksMemory_free"));
    g_nn.shmCreate = reinterpret_cast<decltype(g_nn.shmCreate)>(dlsym(g_nn.lib_and, "ASharedMemory_create"));

    g_nn.ok = g_nn.getDeviceCount && g_nn.getDevice && g_nn.deviceGetName && g_nn.deviceGetType
        && g_nn.modelCreate && g_nn.modelFree && g_nn.modelAddOperand && g_nn.modelSetOperandValue
        && g_nn.modelAddOperation && g_nn.modelIdentifyInputsAndOutputs && g_nn.modelFinish
        && g_nn.modelGetSupported && g_nn.compCreateForDevices && g_nn.compFree
        && g_nn.compSetPreference && g_nn.compFinish && g_nn.execCreate && g_nn.execFree
        && g_nn.execSetInputFromMemory && g_nn.execSetOutputFromMemory && g_nn.execCompute
        && g_nn.memCreateFromFd && g_nn.memFree && g_nn.shmCreate;
    return g_nn.ok;
}

ANeuralNetworksDevice* find_mtk_npu() {
    if (!init_nnapi()) return nullptr;
    uint32_t count = 0;
    if (g_nn.getDeviceCount(&count) != kNnNoError) return nullptr;
    ANeuralNetworksDevice* fallback = nullptr;
    for (uint32_t i = 0; i < count; ++i) {
        ANeuralNetworksDevice* d = nullptr;
        if (g_nn.getDevice(i, &d) != kNnNoError || !d) continue;
        const char* name = nullptr;
        int32_t type = 0;
        g_nn.deviceGetName(d, &name);
        g_nn.deviceGetType(d, &type);
        if (!name || type != kNnDevAccelerator) continue;
        std::string sn(name);
        if (sn.find("neuron") != std::string::npos) return d;
        if (sn.find("mdla") != std::string::npos && !fallback) fallback = d;
    }
    return fallback;
}

struct ShmBuf {
    int fd = -1;
    size_t bytes = 0;
    void* ptr = nullptr;
    ANeuralNetworksMemory* mem = nullptr;

    bool init(const char* name, size_t sz) {
        release();
        bytes = (sz + 4095) & ~size_t(4095);
        if (bytes == 0) bytes = 4096;
        fd = g_nn.shmCreate(name, bytes);
        if (fd < 0) return false;
        ptr = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (ptr == MAP_FAILED) {
            ptr = nullptr;
            ::close(fd);
            fd = -1;
            return false;
        }
        if (g_nn.memCreateFromFd(bytes, PROT_READ | PROT_WRITE, fd, 0, &mem) != kNnNoError) {
            ::munmap(ptr, bytes);
            ptr = nullptr;
            ::close(fd);
            fd = -1;
            return false;
        }
        return true;
    }

    void release() {
        if (mem) { g_nn.memFree(mem); mem = nullptr; }
        if (ptr) { ::munmap(ptr, bytes); ptr = nullptr; }
        if (fd >= 0) { ::close(fd); fd = -1; }
        bytes = 0;
    }

    ~ShmBuf() { release(); }
};

struct FcDynOp {
    ANeuralNetworksModel* model = nullptr;
    ANeuralNetworksCompilation* comp = nullptr;
    ANeuralNetworksExecution* exec = nullptr;
    ShmBuf si;
    ShmBuf sw;
    ShmBuf so;
    uint32_t M = 0;
    uint32_t N = 0;
    uint32_t K = 0;

    bool init(
        ANeuralNetworksDevice* dev,
        uint32_t m, uint32_t n, uint32_t k,
        int32_t ttype,
        float in_sc, int32_t in_zp,
        float w_sc, int32_t w_zp,
        float out_sc, int32_t out_zp,
        bool alloc_bufs = true) {
        release();
        M = m; N = n; K = k;
        if (g_nn.modelCreate(&model) != kNnNoError) return false;
        uint32_t di[2] = {M, K};
        uint32_t dw[2] = {N, K};
        uint32_t db[1] = {N};
        uint32_t do_[2] = {M, N};
        ANeuralNetworksOperandType ti{ttype, 2, di, in_sc, in_zp};
        ANeuralNetworksOperandType tw{ttype, 2, dw, w_sc, w_zp};
        ANeuralNetworksOperandType tb{kNnTensorInt32, 1, db, in_sc * w_sc, 0};
        ANeuralNetworksOperandType tf{kNnInt32, 0, nullptr, 0.0f, 0};
        ANeuralNetworksOperandType to{ttype, 2, do_, out_sc, out_zp};
        g_nn.modelAddOperand(model, &ti);
        g_nn.modelAddOperand(model, &tw);
        g_nn.modelAddOperand(model, &tb);
        g_nn.modelAddOperand(model, &tf);
        g_nn.modelAddOperand(model, &to);
        std::vector<int32_t> bias(N, 0);
        int32_t fuse = kNnFusedNone;
        g_nn.modelSetOperandValue(model, 2, bias.data(), sizeof(int32_t) * N);
        g_nn.modelSetOperandValue(model, 3, &fuse, sizeof(fuse));
        uint32_t oi[4] = {0, 1, 2, 3};
        uint32_t oo[1] = {4};
        uint32_t mi[2] = {0, 1};
        uint32_t mo[1] = {4};
        if (g_nn.modelAddOperation(model, kNnOpFullyConnected, 4, oi, 1, oo) != kNnNoError) { release(); return false; }
        g_nn.modelIdentifyInputsAndOutputs(model, 2, mi, 1, mo);
        if (g_nn.modelFinish(model) != kNnNoError) { release(); return false; }
        bool sup[1] = {false};
        if (g_nn.modelGetSupported(model, &dev, 1, sup) != kNnNoError || !sup[0]) { release(); return false; }
        if (g_nn.compCreateForDevices(model, &dev, 1, &comp) != kNnNoError) { release(); return false; }
        g_nn.compSetPreference(comp, kNnPreferSustainedSpeed);
        if (g_nn.compFinish(comp) != kNnNoError) { release(); return false; }
        if (alloc_bufs) {
            if (!si.init("fi", static_cast<size_t>(M) * K)
                || !sw.init("fw", static_cast<size_t>(N) * K)
                || !so.init("fo", static_cast<size_t>(M) * N)) {
                release();
                return false;
            }
            if (g_nn.execCreate(comp, &exec) != kNnNoError) { release(); return false; }
            if (g_nn.execSetReusable) g_nn.execSetReusable(exec, true);
            g_nn.execSetInputFromMemory(exec, 0, nullptr, si.mem, 0, static_cast<size_t>(M) * K);
            g_nn.execSetInputFromMemory(exec, 1, nullptr, sw.mem, 0, static_cast<size_t>(N) * K);
            g_nn.execSetOutputFromMemory(exec, 0, nullptr, so.mem, 0, static_cast<size_t>(M) * N);
        }
        return true;
    }

    int run() {
        int rc = g_nn.execCompute(exec);
        if (rc != kNnNoError) {
            __android_log_print(ANDROID_LOG_ERROR, "at2i_fast_dit", "fc exec rc=%d", rc);
        }
        return rc;
    }

    void release() {
        if (exec) { g_nn.execFree(exec); exec = nullptr; }
        if (comp) { g_nn.compFree(comp); comp = nullptr; }
        if (model) { g_nn.modelFree(model); model = nullptr; }
        si.release();
        sw.release();
        so.release();
    }

    ~FcDynOp() { release(); }
};

struct AttnWorker {
    FcDynOp qkt_base;
    FcDynOp pv_base;
    ShmBuf q_shm;
    ShmBuf k_shm;
    ShmBuf v_shm;
    ShmBuf o_shm;
    ShmBuf s_shm;
    ShmBuf p_shm;
    ANeuralNetworksExecution* qkt_exec = nullptr;
    ANeuralNetworksExecution* pv_exec = nullptr;

    bool init(ANeuralNetworksDevice* dev, uint32_t mq, uint32_t kt) {
        release();
        if (!qkt_base.init(dev, mq, kt, 128, kNnTensorQuant8AsymmSigned,
                           1.0f / 127.0f, 0, 1.0f / 127.0f, 0, 16.0f / 127.0f, 0, false)) {
            return false;
        }
        if (!pv_base.init(dev, mq, 128, kt, kNnTensorQuant8Asymm,
                          1.0f / 255.0f, 0, 1.0f / 127.0f, 128, 3.0f / 127.0f, 128, false)) {
            release();
            return false;
        }
        if (!q_shm.init("aq", static_cast<size_t>(mq) * 128)
            || !k_shm.init("ak", static_cast<size_t>(kt) * 128)
            || !v_shm.init("av", static_cast<size_t>(128) * kt)
            || !o_shm.init("ao", static_cast<size_t>(mq) * 128)
            || !s_shm.init("as", static_cast<size_t>(mq) * kt)
            || !p_shm.init("ap", static_cast<size_t>(mq) * kt)) {
            release();
            return false;
        }
        if (g_nn.execCreate(qkt_base.comp, &qkt_exec) != kNnNoError) { release(); return false; }
        if (g_nn.execSetReusable) g_nn.execSetReusable(qkt_exec, true);
        g_nn.execSetInputFromMemory(qkt_exec, 0, nullptr, q_shm.mem, 0, static_cast<size_t>(mq) * 128);
        g_nn.execSetInputFromMemory(qkt_exec, 1, nullptr, k_shm.mem, 0, static_cast<size_t>(kt) * 128);
        g_nn.execSetOutputFromMemory(qkt_exec, 0, nullptr, s_shm.mem, 0, static_cast<size_t>(mq) * kt);

        if (g_nn.execCreate(pv_base.comp, &pv_exec) != kNnNoError) { release(); return false; }
        if (g_nn.execSetReusable) g_nn.execSetReusable(pv_exec, true);
        g_nn.execSetInputFromMemory(pv_exec, 0, nullptr, p_shm.mem, 0, static_cast<size_t>(mq) * kt);
        g_nn.execSetInputFromMemory(pv_exec, 1, nullptr, v_shm.mem, 0, static_cast<size_t>(128) * kt);
        g_nn.execSetOutputFromMemory(pv_exec, 0, nullptr, o_shm.mem, 0, static_cast<size_t>(mq) * 128);
        return true;
    }

    void release() {
        if (qkt_exec) { g_nn.execFree(qkt_exec); qkt_exec = nullptr; }
        if (pv_exec) { g_nn.execFree(pv_exec); pv_exec = nullptr; }
        q_shm.release(); k_shm.release(); v_shm.release(); o_shm.release();
        s_shm.release();
        p_shm.release();
        qkt_base.release();
        pv_base.release();
    }

    ~AttnWorker() { release(); }
};

struct LayerView {
    const float* norm1;
    const float* norm2;
    const float* q_norm;
    const float* k_norm;
    const float* q_sc;
    const int8_t* q_w;
    const float* k_sc;
    const int8_t* k_w;
    const float* v_sc;
    const int8_t* v_w;
    const float* o_sc;
    const int8_t* o_w;
    const float* up_sc;
    const int8_t* up_w;
    const float* dn_sc;
    const int8_t* dn_w0;
    const int8_t* dn_w1;
};

static double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

struct AttentionAffinityMasks {
    cpu_set_t little{};
    cpu_set_t big{};
    bool valid = false;
};

static AttentionAffinityMasks detect_attention_affinity_masks() {
    AttentionAffinityMasks masks;
    CPU_ZERO(&masks.little);
    CPU_ZERO(&masks.big);
    cpu_set_t allowed{};
    if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) return masks;
    long long freq[CPU_SETSIZE] = {};
    long long min_freq = -1;
    long long max_freq = 0;
    for (int c = 0; c < CPU_SETSIZE; ++c) {
        if (!CPU_ISSET(c, &allowed)) continue;
        char path[128];
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", c);
        FILE* file = fopen(path, "r");
        if (!file) return masks;
        long long value = 0;
        int scanned = fscanf(file, "%lld", &value);
        fclose(file);
        if (scanned != 1 || value <= 0) return masks;
        freq[c] = value;
        if (min_freq < 0 || value < min_freq) min_freq = value;
        if (value > max_freq) max_freq = value;
    }
    if (min_freq <= 0 || max_freq * 10 <= min_freq * 12) return masks;
    int little_count = 0;
    int big_count = 0;
    for (int c = 0; c < CPU_SETSIZE; ++c) {
        if (!CPU_ISSET(c, &allowed) || freq[c] <= 0) continue;
        if (freq[c] * 10 <= min_freq * 12) {
            CPU_SET(c, &masks.little);
            ++little_count;
        } else {
            CPU_SET(c, &masks.big);
            ++big_count;
        }
    }
    masks.valid = little_count > 0 && big_count > 0;
    return masks;
}

static inline float32x4_t fast_exp_neg_neon(float32x4_t x) {
    x = vmaxq_f32(x, vdupq_n_f32(-16.0f));
    float32x4_t z = vmulq_n_f32(x, 1.44269504f);
    float32x4_t fl = vrndmq_f32(z);
    float32x4_t f = vsubq_f32(z, fl);
    float32x4_t p = vmlaq_f32(vdupq_n_f32(0.2402265f), f, vdupq_n_f32(0.0555041f));
    p = vmlaq_f32(vdupq_n_f32(0.6931472f), f, p);
    p = vmlaq_f32(vdupq_n_f32(1.0f), f, p);
    int32x4_t e = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(fl), vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(e));
}

struct ThreadPool {
    std::vector<std::thread> workers;
    std::mutex mu;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::function<void(int)> cur_fn;
    int cur_n = 0;
    int next_idx = 0;
    int active_rem = 0;
    uint64_t gen = 0;
    bool stop = false;

    void init(int num_threads) {
        if (!workers.empty()) return;
        workers.reserve(static_cast<size_t>(num_threads));
        for (int i = 0; i < num_threads; ++i) {
            workers.emplace_back([this]() {
                uint64_t my_gen = 0;
                while (true) {
                    int tid = -1;
                    std::function<void(int)> fn;
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv_work.wait(lk, [&]() { return stop || (gen != my_gen && next_idx < cur_n); });
                        if (stop) return;
                        my_gen = gen;
                        tid = next_idx++;
                        fn = cur_fn;
                    }
                    fn(tid);
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        if (--active_rem == 0) {
                            cv_done.notify_one();
                        }
                    }
                }
            });
        }
    }

    template <typename Fn>
    void run_n(int n, Fn&& fn) {
        if (n <= 0) return;
        if (n == 1) {
            fn(0);
            return;
        }
        if (workers.empty()) init(10);
        int run_cnt = std::min(n, static_cast<int>(workers.size()));
        {
            std::lock_guard<std::mutex> lk(mu);
            cur_fn = [&](int tid) { fn(tid); };
            cur_n = run_cnt;
            next_idx = 0;
            active_rem = run_cnt;
            ++gen;
        }
        cv_work.notify_all();
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [&]() { return active_rem == 0; });
        cur_fn = nullptr;
    }

    template <typename Fn>
    void parallel_for(int count, int num_threads, Fn&& fn) {
        if (count <= 0) return;
        int nt = std::min(num_threads, count);
        if (nt <= 1) {
            fn(0, count);
            return;
        }
        run_n(nt, [&](int t) {
            int s = (count * t) / nt;
            int e = (count * (t + 1)) / nt;
            fn(s, e);
        });
    }

    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv_work.notify_all();
        for (auto& w : workers) {
            if (w.joinable()) w.join();
        }
    }
};

static void quant_fp16_rows_to_i8_neon(const __fp16* src, int8_t* dst, float* row_sx, int rows, int pad_rows, int cols) {
    for (int r = 0; r < rows; ++r) {
        const __fp16* rp = src + static_cast<size_t>(r) * cols;
        int8_t* dp = dst + static_cast<size_t>(r) * cols;
        float32x4_t vmax = vdupq_n_f32(1e-8f);
        for (int c = 0; c + 8 <= cols; c += 8) {
            float16x8_t h = vld1q_f16(rp + c);
            vmax = vmaxq_f32(vmax, vmaxq_f32(vabsq_f32(vcvt_f32_f16(vget_low_f16(h))), vabsq_f32(vcvt_f32_f16(vget_high_f16(h)))));
        }
        float mx = vmaxvq_f32(vmax);
        row_sx[r] = mx / 127.0f;
        float32x4_t vinv = vdupq_n_f32(127.0f / mx);
        for (int c = 0; c + 8 <= cols; c += 8) {
            float16x8_t h = vld1q_f16(rp + c);
            int32x4_t qlo = vcvtnq_s32_f32(vmulq_f32(vcvt_f32_f16(vget_low_f16(h)), vinv));
            int32x4_t qhi = vcvtnq_s32_f32(vmulq_f32(vcvt_f32_f16(vget_high_f16(h)), vinv));
            int16x8_t q16 = vcombine_s16(vqmovn_s32(qlo), vqmovn_s32(qhi));
            int8x8_t q8 = vmax_s8(vmin_s8(vqmovn_s16(q16), vdup_n_s8(127)), vdup_n_s8(-127));
            vst1_s8(dp + c, q8);
        }
    }
    if (pad_rows > rows) {
        std::memset(dst + static_cast<size_t>(rows) * cols, 0, static_cast<size_t>(pad_rows - rows) * cols);
    }
}

static void quant_fp16_strided_to_i8_neon(
    const __fp16* src, int row_stride, int col_off,
    int8_t* dst, float* row_sx, int rows, int pad_rows, int cols) {
    for (int r = 0; r < rows; ++r) {
        const __fp16* rp = src + static_cast<size_t>(r) * row_stride + col_off;
        int8_t* dp = dst + static_cast<size_t>(r) * cols;
        float32x4_t vmax = vdupq_n_f32(1e-8f);
        for (int c = 0; c + 8 <= cols; c += 8) {
            float16x8_t h = vld1q_f16(rp + c);
            vmax = vmaxq_f32(vmax, vmaxq_f32(vabsq_f32(vcvt_f32_f16(vget_low_f16(h))), vabsq_f32(vcvt_f32_f16(vget_high_f16(h)))));
        }
        float mx = vmaxvq_f32(vmax);
        row_sx[r] = mx / 127.0f;
        float32x4_t vinv = vdupq_n_f32(127.0f / mx);
        for (int c = 0; c + 8 <= cols; c += 8) {
            float16x8_t h = vld1q_f16(rp + c);
            int32x4_t qlo = vcvtnq_s32_f32(vmulq_f32(vcvt_f32_f16(vget_low_f16(h)), vinv));
            int32x4_t qhi = vcvtnq_s32_f32(vmulq_f32(vcvt_f32_f16(vget_high_f16(h)), vinv));
            int16x8_t q16 = vcombine_s16(vqmovn_s32(qlo), vqmovn_s32(qhi));
            int8x8_t q8 = vmax_s8(vmin_s8(vqmovn_s16(q16), vdup_n_s8(127)), vdup_n_s8(-127));
            vst1_s8(dp + c, q8);
        }
    }
    if (pad_rows > rows) {
        std::memset(dst + static_cast<size_t>(rows) * cols, 0, static_cast<size_t>(pad_rows - rows) * cols);
    }
}

static inline float32x4_t fast_tanh_neon(float32x4_t z) {
    const float32x4_t vone = vdupq_n_f32(1.0f);
    const uint32x4_t vsign = vdupq_n_u32(0x80000000u);
    float32x4_t az = vabsq_f32(z);
    float32x4_t e2 = fast_exp_neg_neon(vmulq_n_f32(az, -2.0f));
    float32x4_t at = vdivq_f32(vsubq_f32(vone, e2), vaddq_f32(vone, e2));
    return vreinterpretq_f32_u32(vorrq_u32(vreinterpretq_u32_f32(at), vandq_u32(vreinterpretq_u32_f32(z), vsign)));
}

static void moss_situ_neon(__fp16* hp, const __fp16* gp, int n) {
    const float32x4_t vzero = vdupq_n_f32(0.0f);
    const float32x4_t vone = vdupq_n_f32(1.0f);
    const float32x4_t vc4 = vdupq_n_f32(4.0f);
    const float32x4_t vc25 = vdupq_n_f32(25.0f);
    const float32x4_t vq = vdupq_n_f32(0.25f);
    const float32x4_t vh = vdupq_n_f32(0.04f);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        float16x8_t h16 = vld1q_f16(hp + i);
        float16x8_t g16 = vld1q_f16(gp + i);
        float32x4_t h0 = vcvt_f32_f16(vget_low_f16(h16));
        float32x4_t h1 = vcvt_f32_f16(vget_high_f16(h16));
        float32x4_t g0 = vcvt_f32_f16(vget_low_f16(g16));
        float32x4_t g1 = vcvt_f32_f16(vget_high_f16(g16));

        float32x4_t e0 = fast_exp_neg_neon(vnegq_f32(vabsq_f32(g0)));
        float32x4_t sig0 = vdivq_f32(vbslq_f32(vcgeq_f32(g0, vzero), vone, e0), vaddq_f32(vone, e0));
        float32x4_t out0 = vmulq_f32(vmulq_f32(vmulq_f32(vc4, fast_tanh_neon(vmulq_f32(g0, vq))), sig0), vmulq_f32(vc25, fast_tanh_neon(vmulq_f32(h0, vh))));

        float32x4_t e1 = fast_exp_neg_neon(vnegq_f32(vabsq_f32(g1)));
        float32x4_t sig1 = vdivq_f32(vbslq_f32(vcgeq_f32(g1, vzero), vone, e1), vaddq_f32(vone, e1));
        float32x4_t out1 = vmulq_f32(vmulq_f32(vmulq_f32(vc4, fast_tanh_neon(vmulq_f32(g1, vq))), sig1), vmulq_f32(vc25, fast_tanh_neon(vmulq_f32(h1, vh))));

        vst1q_f16(hp + i, vcombine_f16(vcvt_f16_f32(out0), vcvt_f16_f32(out1)));
    }
    for (; i < n; ++i) {
        float h = static_cast<float>(hp[i]);
        float g = static_cast<float>(gp[i]);
        float sig = 1.0f / (1.0f + std::exp(-g));
        hp[i] = static_cast<__fp16>((4.0f * std::tanh(g * 0.25f) * sig) * (25.0f * std::tanh(h * 0.04f)));
    }
}

static void dequant_i8_to_fp16_neon(
    const int8_t* src, const float* w_sc, const float* row_sx, __fp16* dst,
    int rows, int cols, int dst_stride, int dst_col_off,
    float out_mul, int64_t* clip_cnt, int64_t* tot_cnt) {
    int64_t clips = 0;
    for (int m = 0; m < rows; ++m) {
        const int8_t* sp = src + static_cast<size_t>(m) * cols;
        __fp16* dp = dst + static_cast<size_t>(m) * dst_stride + dst_col_off;
        float ms = out_mul * row_sx[m];
        for (int n = 0; n + 8 <= cols; n += 8) {
            int8x8_t q8 = vld1_s8(sp + n);
            if (clip_cnt) {
                uint8x8_t hi = vcge_u8(vreinterpret_u8_s8(vabs_s8(q8)), vdup_n_u8(126));
                if (vget_lane_u64(vreinterpret_u64_u8(hi), 0) != 0) {
                    for (int b = 0; b < 8; ++b) {
                        if (std::abs(static_cast<int>(sp[n + b])) >= 126) ++clips;
                    }
                }
            }
            int16x8_t q16 = vmovl_s8(q8);
            float32x4_t flo = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16)));
            float32x4_t fhi = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16)));
            float32x4_t slo = vmulq_n_f32(vld1q_f32(w_sc + n), ms);
            float32x4_t shi = vmulq_n_f32(vld1q_f32(w_sc + n + 4), ms);
            vst1q_f16(dp + n, vcombine_f16(vcvt_f16_f32(vmulq_f32(flo, slo)), vcvt_f16_f32(vmulq_f32(fhi, shi))));
        }
    }
    if (clip_cnt) *clip_cnt += clips;
    if (tot_cnt) *tot_cnt += static_cast<int64_t>(rows) * cols;
}

static void dequant_i8_add_gated_f32_neon(
    const int8_t* src, const float* w_sc, const float* row_sx, const float* gate, float* dst,
    int rows, int cols, float out_mul) {
    for (int m = 0; m < rows; ++m) {
        const int8_t* sp = src + static_cast<size_t>(m) * cols;
        float* dp = dst + static_cast<size_t>(m) * cols;
        float ms = out_mul * row_sx[m];
        for (int n = 0; n + 8 <= cols; n += 8) {
            int16x8_t q16 = vmovl_s8(vld1_s8(sp + n));
            float32x4_t flo = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16)));
            float32x4_t fhi = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16)));
            float32x4_t slo = vmulq_f32(vmulq_n_f32(vld1q_f32(w_sc + n), ms), vld1q_f32(gate + n));
            float32x4_t shi = vmulq_f32(vmulq_n_f32(vld1q_f32(w_sc + n + 4), ms), vld1q_f32(gate + n + 4));
            vst1q_f32(dp + n, vmlaq_f32(vld1q_f32(dp + n), flo, slo));
            vst1q_f32(dp + n + 4, vmlaq_f32(vld1q_f32(dp + n + 4), fhi, shi));
        }
    }
}

static void rmsnorm_mod_f32_to_fp16(
    const float* x, const float* nw, const float* shift, const float* scale,
    __fp16* y, int s0, int s1, int dim) {
    const float inv_d = 1.0f / static_cast<float>(dim);
    for (int s = s0; s < s1; ++s) {
        const float* xp = x + static_cast<size_t>(s) * dim;
        __fp16* yp = y + static_cast<size_t>(s) * dim;
        float32x4_t acc = vdupq_n_f32(0.0f);
        for (int i = 0; i < dim; i += 4) {
            float32x4_t v = vld1q_f32(xp + i);
            acc = vmlaq_f32(acc, v, v);
        }
        float rinv = 1.0f / std::sqrt(vaddvq_f32(acc) * inv_d + 1e-6f);
        float32x4_t vrinv = vdupq_n_f32(rinv);
        float32x4_t vone = vdupq_n_f32(1.0f);
        for (int i = 0; i < dim; i += 8) {
            float32x4_t x0 = vmulq_f32(vmulq_f32(vld1q_f32(xp + i), vrinv), vld1q_f32(nw + i));
            float32x4_t x1 = vmulq_f32(vmulq_f32(vld1q_f32(xp + i + 4), vrinv), vld1q_f32(nw + i + 4));
            x0 = vaddq_f32(vmulq_f32(x0, vaddq_f32(vone, vld1q_f32(scale + i))), vld1q_f32(shift + i));
            x1 = vaddq_f32(vmulq_f32(x1, vaddq_f32(vone, vld1q_f32(scale + i + 4))), vld1q_f32(shift + i + 4));
            vst1q_f16(yp + i, vcombine_f16(vcvt_f16_f32(x0), vcvt_f16_f32(x1)));
        }
    }
}

static void prepare_qk_head_i8(
    const __fp16* src, const float* norm_w, const float* rope,
    int8_t* dst_hsd, float* sc_hs, int S, int H, int D, int s0, int s1) {
    const float inv_d = 1.0f / static_cast<float>(D);
    const int half = D / 2;
    float tmp[128];
    for (int s = s0; s < s1; ++s) {
        const float* sinp = rope + static_cast<size_t>(s) * D;
        const float* cosp = sinp + half;
        for (int h = 0; h < H; ++h) {
            const __fp16* sp = src + (static_cast<size_t>(s) * H + h) * D;
            float sum2 = 0.0f;
            for (int d = 0; d < D; d += 8) {
                float16x8_t v = vld1q_f16(sp + d);
                float32x4_t f0 = vcvt_f32_f16(vget_low_f16(v));
                float32x4_t f1 = vcvt_f32_f16(vget_high_f16(v));
                vst1q_f32(tmp + d, f0);
                vst1q_f32(tmp + d + 4, f1);
                sum2 += vaddvq_f32(vmulq_f32(f0, f0)) + vaddvq_f32(vmulq_f32(f1, f1));
            }
            float rinv = 1.0f / std::sqrt(sum2 * inv_d + 1e-6f);
            float mx = 1e-8f;
            for (int d = 0; d < half; ++d) {
                float a = tmp[d] * rinv * norm_w[d];
                float b = tmp[d + half] * rinv * norm_w[d + half];
                float c = cosp[d];
                float sn = sinp[d];
                float r0 = a * c - b * sn;
                float r1 = b * c + a * sn;
                tmp[d] = r0;
                tmp[d + half] = r1;
                float a0 = std::fabs(r0);
                float a1 = std::fabs(r1);
                if (a0 > mx) mx = a0;
                if (a1 > mx) mx = a1;
            }
            sc_hs[static_cast<size_t>(h) * S + s] = mx / 127.0f;
            float inv = 127.0f / mx;
            int8_t* dp = dst_hsd + (static_cast<size_t>(h) * S + s) * D;
            float32x4_t vinv = vdupq_n_f32(inv);
            for (int d = 0; d < D; d += 8) {
                int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(tmp + d), vinv));
                int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(tmp + d + 4), vinv));
                int8x8_t q8 = vmax_s8(vmin_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1))), vdup_n_s8(127)), vdup_n_s8(-127));
                vst1_s8(dp + d, q8);
            }
        }
    }
}

static void prepare_v_tiled_u8(
    const __fp16* src, uint8_t* dst_htdk, float* v_sc_hd,
    int S, int H, int D, int KT, int n_tiles, int h0, int h1) {
    const int HD = 128;
    const size_t row_stride = static_cast<size_t>(H) * D;
    for (int h = h0; h < h1; ++h) {
        float32x4_t vmax[32];
        for (int i = 0; i < 32; ++i) vmax[i] = vdupq_n_f32(1e-8f);
        for (int s = 0; s < S; ++s) {
            const __fp16* sp = src + static_cast<size_t>(s) * row_stride + static_cast<size_t>(h) * HD;
            for (int d = 0; d < HD; d += 8) {
                float16x8_t v = vld1q_f16(sp + d);
                vmax[d >> 2] = vmaxq_f32(vmax[d >> 2], vabsq_f32(vcvt_f32_f16(vget_low_f16(v))));
                vmax[(d >> 2) + 1] = vmaxq_f32(vmax[(d >> 2) + 1], vabsq_f32(vcvt_f32_f16(vget_high_f16(v))));
            }
        }
        float inv_arr[128];
        for (int i = 0; i < 32; ++i) {
            float tmp[4];
            vst1q_f32(tmp, vmax[i]);
            for (int j = 0; j < 4; ++j) {
                int d = i * 4 + j;
                v_sc_hd[h * HD + d] = tmp[j] / 127.0f;
                inv_arr[d] = 127.0f / tmp[j];
            }
        }
        uint8_t blk[8][128];
        const int16x8_t v128 = vdupq_n_s16(128);
        const int16x8_t v127 = vdupq_n_s16(127);
        const int16x8_t vm127 = vdupq_n_s16(-127);
        for (int t = 0; t < n_tiles; ++t) {
            int k0 = t * KT;
            int len = std::min(KT, S - k0);
            uint8_t* tbase = dst_htdk + (static_cast<size_t>(h) * n_tiles + t) * HD * KT;
            for (int kb = 0; kb < len; kb += 8) {
                int blen = std::min(8, len - kb);
                for (int r = 0; r < blen; ++r) {
                    const __fp16* sp = src + static_cast<size_t>(k0 + kb + r) * row_stride + static_cast<size_t>(h) * HD;
                    uint8_t* bp = blk[r];
                    for (int d = 0; d < HD; d += 8) {
                        float16x8_t v = vld1q_f16(sp + d);
                        int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(vcvt_f32_f16(vget_low_f16(v)), vld1q_f32(inv_arr + d)));
                        int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(vcvt_f32_f16(vget_high_f16(v)), vld1q_f32(inv_arr + d + 4)));
                        int16x8_t q16 = vmaxq_s16(vminq_s16(vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1)), v127), vm127);
                        vst1_u8(bp + d, vqmovun_s16(vaddq_s16(q16, v128)));
                    }
                }
                for (int d = 0; d < HD; ++d) {
                    uint8_t* dp = tbase + static_cast<size_t>(d) * KT + kb;
                    for (int r = 0; r < blen; ++r) {
                        dp[r] = blk[r][d];
                    }
                }
            }
            if (len < KT) {
                for (int d = 0; d < HD; ++d) {
                    std::memset(tbase + static_cast<size_t>(d) * KT + len, 128, static_cast<size_t>(KT - len));
                }
            }
        }
    }
}

static void softmax_tile_to_u8(
    const int8_t* sp, const float* kp, float qs,
    float* tmp, uint8_t* pp, int len, int kt,
    float& lm, float& lt, float& rsc) {
    float32x4_t vmx = vdupq_n_f32(-1e30f);
    int k = 0;
    for (; k + 8 <= len; k += 8) {
        int16x8_t q16 = vmovl_s8(vld1_s8(sp + k));
        float32x4_t f0 = vmulq_f32(vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16))), qs), vld1q_f32(kp + k));
        float32x4_t f1 = vmulq_f32(vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16))), qs), vld1q_f32(kp + k + 4));
        vst1q_f32(tmp + k, f0);
        vst1q_f32(tmp + k + 4, f1);
        vmx = vmaxq_f32(vmx, vmaxq_f32(f0, f1));
    }
    float mx = vmaxvq_f32(vmx);
    for (; k < len; ++k) {
        float v = static_cast<float>(sp[k]) * qs * kp[k];
        tmp[k] = v;
        if (v > mx) mx = v;
    }
    lm = mx;
    float32x4_t vmxv = vdupq_n_f32(mx);
    float32x4_t vsum = vdupq_n_f32(0.0f);
    k = 0;
    for (; k + 8 <= len; k += 8) {
        float32x4_t e0 = fast_exp_neg_neon(vsubq_f32(vld1q_f32(tmp + k), vmxv));
        float32x4_t e1 = fast_exp_neg_neon(vsubq_f32(vld1q_f32(tmp + k + 4), vmxv));
        vst1q_f32(tmp + k, e0);
        vst1q_f32(tmp + k + 4, e1);
        vsum = vaddq_f32(vsum, vaddq_f32(e0, e1));
    }
    float s = vaddvq_f32(vsum);
    for (; k < len; ++k) {
        float e = std::exp(std::max(-16.0f, tmp[k] - mx));
        tmp[k] = e;
        s += e;
    }
    lt = s;
    rsc = std::max(1.0f, s * 0.25f);
    float qf = 255.0f / rsc;
    float32x4_t vqf = vdupq_n_f32(qf);
    float32x4_t vzero = vdupq_n_f32(0.0f);
    k = 0;
    for (; k + 8 <= len; k += 8) {
        uint32x4_t q0 = vcvtnq_u32_f32(vmaxq_f32(vmulq_f32(vld1q_f32(tmp + k), vqf), vzero));
        uint32x4_t q1 = vcvtnq_u32_f32(vmaxq_f32(vmulq_f32(vld1q_f32(tmp + k + 4), vqf), vzero));
        vst1_u8(pp + k, vqmovn_u16(vcombine_u16(vqmovn_u32(q0), vqmovn_u32(q1))));
    }
    for (; k < len; ++k) {
        int v = static_cast<int>(std::lrintf(tmp[k] * qf));
        if (v > 255) v = 255;
        if (v < 0) v = 0;
        pp[k] = static_cast<uint8_t>(v);
    }
    if (len < kt) {
        std::memset(pp + len, 0, static_cast<size_t>(kt - len));
    }
}

struct AttnSlotState {
    int h = 0;
    int q0 = 0;
    int q_valid = 0;
    int kti = 0;
    std::vector<float> rmax;
    std::vector<float> rsum;
    std::vector<float> alpha;
    std::vector<float> beta;
    std::vector<float> tile_tmp;
    std::vector<float> o_acc;
};

struct PassWorkspace {
    std::vector<__fp16> y_buf;
    std::vector<int8_t> y_q_img;
    std::vector<int8_t> y_q_txt;
    std::vector<float> y_sx_img;
    std::vector<float> y_sx_txt;
    std::vector<__fp16> q_fp16;
    std::vector<__fp16> k_fp16;
    std::vector<__fp16> v_fp16;
    std::vector<__fp16> attn_fp16;
    std::vector<__fp16> up_hidden;
    std::vector<__fp16> up_gate;
    std::vector<int8_t> q_i8;
    std::vector<int8_t> k_i8;
    std::vector<float> q_sc;
    std::vector<float> k_sc;
    std::vector<uint8_t> v_u8;
    std::vector<float> v_sc;
    AttnSlotState attn_slots[10];
};

struct FastDitCtx {
    int fd = -1;
    void* map_ptr = nullptr;
    size_t map_size = 0;
    uint32_t num_layers = 42;
    uint32_t dim = 3072;
    uint32_t ffn_dim = 8192;
    uint32_t heads = 24;
    uint32_t head_dim = 128;
    uint64_t layer_stride = 0;
    ANeuralNetworksDevice* dev = nullptr;

    static constexpr int kThreads = 10;
    static constexpr int kNpuAttnThreads = 4;
    static constexpr int kCpuAttnThreads = 6;
    static constexpr int kLinThreads = 4;
    uint32_t cur_m_img = 0;
    uint32_t cur_mq = 0;
    uint32_t cur_kt = 0;
    int cur_tiles = 0;
    bool evict_layers = false;
    ThreadPool pool;
    PassWorkspace ws;

    FcDynOp fc_3k[kLinThreads];
    FcDynOp fc_up4k[kLinThreads];
    FcDynOp fc_dn4k[kLinThreads];
    FcDynOp fc_txt_3k;
    FcDynOp fc_txt_up4k;
    FcDynOp fc_txt_dn4k;
    AttnWorker attn_w[kThreads];

    LayerView layer(uint32_t li) const {
        const uint8_t* base = static_cast<const uint8_t*>(map_ptr) + 4096ULL + static_cast<uint64_t>(li) * layer_stride;
        size_t pos = 0;
        LayerView v{};
        v.norm1 = reinterpret_cast<const float*>(base + pos); pos += sizeof(float) * dim;
        v.norm2 = reinterpret_cast<const float*>(base + pos); pos += sizeof(float) * dim;
        v.q_norm = reinterpret_cast<const float*>(base + pos); pos += sizeof(float) * head_dim;
        v.k_norm = reinterpret_cast<const float*>(base + pos); pos += sizeof(float) * head_dim;
        v.q_sc = reinterpret_cast<const float*>(base + pos); pos += sizeof(float) * dim;
        v.q_w = reinterpret_cast<const int8_t*>(base + pos); pos += static_cast<size_t>(dim) * dim;
        v.k_sc = reinterpret_cast<const float*>(base + pos); pos += sizeof(float) * dim;
        v.k_w = reinterpret_cast<const int8_t*>(base + pos); pos += static_cast<size_t>(dim) * dim;
        v.v_sc = reinterpret_cast<const float*>(base + pos); pos += sizeof(float) * dim;
        v.v_w = reinterpret_cast<const int8_t*>(base + pos); pos += static_cast<size_t>(dim) * dim;
        v.o_sc = reinterpret_cast<const float*>(base + pos); pos += sizeof(float) * dim;
        v.o_w = reinterpret_cast<const int8_t*>(base + pos); pos += static_cast<size_t>(dim) * dim;
        v.up_sc = reinterpret_cast<const float*>(base + pos); pos += sizeof(float) * (2 * ffn_dim);
        v.up_w = reinterpret_cast<const int8_t*>(base + pos); pos += static_cast<size_t>(2 * ffn_dim) * dim;
        v.dn_sc = reinterpret_cast<const float*>(base + pos); pos += sizeof(float) * dim;
        v.dn_w0 = reinterpret_cast<const int8_t*>(base + pos); pos += static_cast<size_t>(dim) * (ffn_dim / 2);
        v.dn_w1 = reinterpret_cast<const int8_t*>(base + pos);
        return v;
    }

    bool ensure_pools(uint32_t m_img, uint32_t mq, uint32_t kt, int n_tiles, std::string& err) {
        if (cur_m_img == m_img && cur_mq == mq && cur_kt == kt && cur_tiles == n_tiles) return true;
        const float s127 = 1.0f / 127.0f;
        if (cur_m_img == 0) {
            if (!fc_txt_3k.init(dev, 384, 3072, 3072, kNnTensorQuant8AsymmSigned, s127, 0, s127, 0, 32.0f / 127.0f, 0)
                || !fc_txt_up4k.init(dev, 384, 4096, 3072, kNnTensorQuant8AsymmSigned, s127, 0, s127, 0, 20.0f / 127.0f, 0)
                || !fc_txt_dn4k.init(dev, 384, 3072, 4096, kNnTensorQuant8AsymmSigned, s127, 0, s127, 0, 12.0f / 127.0f, 0)) {
                err = "NNAPI text linear pool init failed";
                return false;
            }
        }
        if (cur_m_img != m_img) {
            for (int t = 0; t < kLinThreads; ++t) {
                if (!fc_3k[t].init(dev, m_img, 3072, 3072, kNnTensorQuant8AsymmSigned, s127, 0, s127, 0, 32.0f / 127.0f, 0)
                    || !fc_up4k[t].init(dev, m_img, 4096, 3072, kNnTensorQuant8AsymmSigned, s127, 0, s127, 0, 20.0f / 127.0f, 0)
                    || !fc_dn4k[t].init(dev, m_img, 3072, 4096, kNnTensorQuant8AsymmSigned, s127, 0, s127, 0, 12.0f / 127.0f, 0)) {
                    err = "NNAPI linear pool init failed";
                    return false;
                }
            }
            cur_m_img = m_img;
        }
        if (cur_mq != mq || cur_kt != kt || cur_tiles != n_tiles) {
            for (int t = 0; t < kThreads; ++t) {
                if (!attn_w[t].init(dev, mq, kt)) {
                    err = "NNAPI attention pool init failed";
                    return false;
                }
            }
            cur_mq = mq;
            cur_kt = kt;
            cur_tiles = n_tiles;
        }
        return true;
    }

    ~FastDitCtx() {
        if (map_ptr && map_ptr != MAP_FAILED) ::munmap(map_ptr, map_size);
        if (fd >= 0) ::close(fd);
    }
};

std::mutex g_handle_mu;
std::vector<std::unique_ptr<FastDitCtx>> g_handles;

}

bool fast_dit_is_available() {
    ANeuralNetworksDevice* dev = find_mtk_npu();
    if (!dev) {
        __android_log_print(ANDROID_LOG_INFO, "at2i_fast_dit", "probe no mtk npu");
        return false;
    }
    FcDynOp p_s8, p_u8;
    bool ok1 = p_s8.init(dev, 64, 64, 64, kNnTensorQuant8AsymmSigned, 1.0f / 127.0f, 0, 1.0f / 127.0f, 0, 4.0f / 127.0f, 0);
    bool ok2 = p_u8.init(dev, 64, 64, 64, kNnTensorQuant8Asymm, 1.0f / 255.0f, 0, 1.0f / 127.0f, 128, 4.0f / 127.0f, 128);
    __android_log_print(ANDROID_LOG_INFO, "at2i_fast_dit", "probe ok1=%d ok2=%d", ok1 ? 1 : 0, ok2 ? 1 : 0);
    return ok1 && ok2;
}

int64_t fast_dit_open(const std::string& w8_path, std::string& err) {
    ANeuralNetworksDevice* dev = find_mtk_npu();
    if (!dev) {
        err = "MediaTek NNAPI NPU unavailable";
        return 0;
    }
    int fd = ::open(w8_path.c_str(), O_RDONLY);
    if (fd < 0) {
        err = "cannot open dit_w8.bin: " + w8_path;
        return 0;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < 4096) {
        ::close(fd);
        err = "invalid dit_w8.bin size";
        return 0;
    }
    void* ptr = ::mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
    if (ptr == MAP_FAILED) {
        ::close(fd);
        err = "mmap dit_w8.bin failed";
        return 0;
    }
    if (std::memcmp(ptr, "AT2W8V01", 8) != 0) {
        ::munmap(ptr, static_cast<size_t>(st.st_size));
        ::close(fd);
        err = "bad dit_w8.bin magic";
        return 0;
    }
    auto ctx = std::make_unique<FastDitCtx>();
    ctx->fd = fd;
    ctx->map_ptr = ptr;
    ctx->map_size = static_cast<size_t>(st.st_size);
    ctx->dev = dev;
    uint32_t meta[6];
    std::memcpy(meta, static_cast<const uint8_t*>(ptr) + 8, sizeof(meta));
    ctx->num_layers = meta[0];
    ctx->dim = meta[1];
    ctx->ffn_dim = meta[2];
    ctx->heads = meta[3];
    ctx->head_dim = meta[4];
    std::memcpy(&ctx->layer_stride, static_cast<const uint8_t*>(ptr) + 32, sizeof(ctx->layer_stride));
    long pages = ::sysconf(_SC_PHYS_PAGES);
    long psize = ::sysconf(_SC_PAGE_SIZE);
    uint64_t phys_bytes = (pages > 0 && psize > 0) ? (static_cast<uint64_t>(pages) * static_cast<uint64_t>(psize)) : 0ULL;
    ctx->evict_layers = (phys_bytes > 0 && phys_bytes < (10ULL << 30));

    std::lock_guard<std::mutex> lk(g_handle_mu);
    g_handles.push_back(std::move(ctx));
    return static_cast<int64_t>(g_handles.size());
}

void fast_dit_close(int64_t handle) {
    std::lock_guard<std::mutex> lk(g_handle_mu);
    if (handle >= 1 && static_cast<size_t>(handle) <= g_handles.size()) {
        g_handles[static_cast<size_t>(handle - 1)].reset();
    }
}

bool fast_dit_run_pass(
    int64_t handle,
    float* x_inout,
    const float* rope,
    const float* mod,
    int hw,
    int valid_text,
    std::atomic<bool>* cancel,
    FastDitProgressFn cb,
    std::string& summary_json,
    std::string& err) {
    FastDitCtx* ctx = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_handle_mu);
        if (handle >= 1 && static_cast<size_t>(handle) <= g_handles.size()) {
            ctx = g_handles[static_cast<size_t>(handle - 1)].get();
        }
    }
    if (!ctx) {
        err = "invalid FastDit handle";
        return false;
    }

    const int S = hw + valid_text;
    const int D = static_cast<int>(ctx->dim);
    const int H = static_cast<int>(ctx->heads);
    const int HD = static_cast<int>(ctx->head_dim);
    const int FFN = static_cast<int>(ctx->ffn_dim);
    const uint32_t m_img = (hw >= 4096) ? 1024u : 512u;
    const int n_tiles = (S + 2879) / 2880;
    if (n_tiles > 3) {
        err = "sequence length exceeds 3 NPU attention tiles";
        return false;
    }
    const uint32_t kt = std::min<uint32_t>(2880u, static_cast<uint32_t>(((S + n_tiles - 1) / n_tiles + 63) & ~63));
    uint32_t mq = 0;
    if (S <= 2048) {
        mq = static_cast<uint32_t>((S + 63) & ~63);
    } else {
        int n_q = (S + 2303) / 2304;
        mq = static_cast<uint32_t>(((S + n_q - 1) / n_q + 63) & ~63);
    }
    if (!ctx->ensure_pools(m_img, mq, kt, n_tiles, err)) {
        return false;
    }
    ctx->pool.init(FastDitCtx::kNpuAttnThreads + FastDitCtx::kCpuAttnThreads);
    __android_log_print(
        ANDROID_LOG_INFO, "at2i_fast_dit",
        "pass start hw=%d txt=%d m_img=%u mq=%u kt=%u tiles=%d",
        hw, valid_text, m_img, mq, kt, n_tiles);

    const float* shift_a = mod + 0 * D;
    const float* scale_a = mod + 1 * D;
    const float* gate_a  = mod + 2 * D;
    const float* shift_f = mod + 3 * D;
    const float* scale_f = mod + 4 * D;
    const float* gate_f  = mod + 5 * D;

    const int n_img_chunks = (hw + static_cast<int>(m_img) - 1) / static_cast<int>(m_img);
    const int n_qchunks = (S + static_cast<int>(mq) - 1) / static_cast<int>(mq);

    // Reuse the large pass buffers across denoise passes. Sizes are fixed for a
    // generation, so resize() becomes a no-op after the first pass instead of
    // faulting and zeroing ~600 MB on every cached step.
    auto& ws = ctx->ws;
    auto& y_buf = ws.y_buf;
    auto& y_q_img = ws.y_q_img;
    auto& y_q_txt = ws.y_q_txt;
    auto& y_sx_img = ws.y_sx_img;
    auto& y_sx_txt = ws.y_sx_txt;
    auto& q_fp16 = ws.q_fp16;
    auto& k_fp16 = ws.k_fp16;
    auto& v_fp16 = ws.v_fp16;
    auto& attn_fp16 = ws.attn_fp16;
    auto& up_hidden = ws.up_hidden;
    auto& up_gate = ws.up_gate;
    auto& q_i8 = ws.q_i8;
    auto& k_i8 = ws.k_i8;
    auto& q_sc = ws.q_sc;
    auto& k_sc = ws.k_sc;
    auto& v_u8 = ws.v_u8;
    auto& v_sc = ws.v_sc;
    y_buf.resize(static_cast<size_t>(S) * D);
    y_q_img.resize(static_cast<size_t>(n_img_chunks) * m_img * D);
    y_q_txt.resize(static_cast<size_t>(384) * D);
    y_sx_img.resize(static_cast<size_t>(hw));
    y_sx_txt.resize(static_cast<size_t>(std::max(1, valid_text)));
    q_fp16.resize(static_cast<size_t>(S) * D);
    k_fp16.resize(static_cast<size_t>(S) * D);
    v_fp16.resize(static_cast<size_t>(S) * D);
    attn_fp16.resize(static_cast<size_t>(S) * D);
    up_hidden.resize(static_cast<size_t>(S) * FFN);
    up_gate.resize(static_cast<size_t>(S) * FFN);
    q_i8.resize(static_cast<size_t>(H) * S * HD);
    k_i8.resize(static_cast<size_t>(H) * S * HD);
    q_sc.resize(static_cast<size_t>(H) * S);
    k_sc.resize(static_cast<size_t>(H) * S);
    v_u8.resize(static_cast<size_t>(H) * n_tiles * HD * kt);
    v_sc.resize(static_cast<size_t>(H) * HD);

    double t_pass0 = now_ms();
    double lin_ms = 0.0;
    double attn_ms = 0.0;
    double elem_ms = 0.0;
    double lin_qkv_ms = 0.0;
    double lin_o_ms = 0.0;
    double lin_up_ms = 0.0;
    double lin_down_ms = 0.0;
    double attn_prep_qk_ms = 0.0;
    double attn_prep_v_ms = 0.0;
    double attn_core_ms = 0.0;
    double attn_qkt_ms = 0.0;
    double attn_copy_ms = 0.0;
    double attn_softmax_ms = 0.0;
    double attn_pv_ms = 0.0;
    double attn_acc_ms = 0.0;
    int64_t clip_cnt = 0;
    int64_t tot_cnt = 0;

    auto& attn_slots = ws.attn_slots;
    for (int s = 0; s < FastDitCtx::kThreads; ++s) {
        attn_slots[s].rmax.resize(mq);
        attn_slots[s].rsum.resize(mq);
        attn_slots[s].alpha.resize(mq);
        attn_slots[s].beta.resize(mq);
        attn_slots[s].tile_tmp.resize(static_cast<size_t>(kt));
        attn_slots[s].o_acc.resize(static_cast<size_t>(mq) * HD);
    }

    const int n_lin_workers = FastDitCtx::kLinThreads + (valid_text > 0 ? 1 : 0);

    auto prequant_y_buf = [&]() {
        const int total_c = n_img_chunks + (valid_text > 0 ? 1 : 0);
        ctx->pool.parallel_for(total_c, 6, [&](int c0, int c1) {
            for (int c = c0; c < c1; ++c) {
                if (c < n_img_chunks) {
                    int r0 = c * static_cast<int>(m_img);
                    int rows = std::min(static_cast<int>(m_img), hw - r0);
                    quant_fp16_rows_to_i8_neon(
                        y_buf.data() + static_cast<size_t>(r0) * D,
                        y_q_img.data() + static_cast<size_t>(c) * m_img * D,
                        y_sx_img.data() + r0,
                        rows, static_cast<int>(m_img), D);
                } else {
                    quant_fp16_rows_to_i8_neon(
                        y_buf.data() + static_cast<size_t>(hw) * D,
                        y_q_txt.data(),
                        y_sx_txt.data(),
                        valid_text, 384, D);
                }
            }
        });
    };

    auto run_linear_3k_preq_to_fp16 = [&](const int8_t* w, const float* wsc, __fp16* dst, bool track_clip) {
        const size_t w_bytes = static_cast<size_t>(3072) * 3072;
        std::atomic<int> job{0};
        std::atomic<int64_t> c_sum{0}, t_sum{0};
        const float out_mul = 32.0f * 127.0f;
        const size_t img_in_bytes = static_cast<size_t>(m_img) * D;
        const size_t txt_in_bytes = static_cast<size_t>(384) * D;
        ctx->pool.run_n(n_lin_workers, [&](int t) {
            int64_t lc = 0, lt = 0;
            if (t == FastDitCtx::kLinThreads) {
                std::memcpy(ctx->fc_txt_3k.sw.ptr, w, w_bytes);
                std::memcpy(ctx->fc_txt_3k.si.ptr, y_q_txt.data(), txt_in_bytes);
                ctx->fc_txt_3k.run();
                dequant_i8_to_fp16_neon(static_cast<const int8_t*>(ctx->fc_txt_3k.so.ptr), wsc, y_sx_txt.data(), dst + static_cast<size_t>(hw) * D, valid_text, D, D, 0, out_mul, track_clip ? &lc : nullptr, track_clip ? &lt : nullptr);
            } else {
                bool copied_w = false;
                while (true) {
                    int j = job.fetch_add(1);
                    if (j >= n_img_chunks) break;
                    if (!copied_w) {
                        std::memcpy(ctx->fc_3k[t].sw.ptr, w, w_bytes);
                        copied_w = true;
                    }
                    int r0 = j * static_cast<int>(m_img);
                    int rows = std::min(static_cast<int>(m_img), hw - r0);
                    std::memcpy(ctx->fc_3k[t].si.ptr, y_q_img.data() + static_cast<size_t>(j) * img_in_bytes, img_in_bytes);
                    ctx->fc_3k[t].run();
                    dequant_i8_to_fp16_neon(static_cast<const int8_t*>(ctx->fc_3k[t].so.ptr), wsc, y_sx_img.data() + r0, dst + static_cast<size_t>(r0) * D, rows, D, D, 0, out_mul, track_clip ? &lc : nullptr, track_clip ? &lt : nullptr);
                }
            }
            c_sum.fetch_add(lc);
            t_sum.fetch_add(lt);
        });
        clip_cnt += c_sum.load();
        tot_cnt += t_sum.load();
    };

    auto run_linear_3k_add_gated = [&](const __fp16* src, const int8_t* w, const float* wsc, const float* gate, float* dst) {
        const size_t w_bytes = static_cast<size_t>(3072) * 3072;
        std::atomic<int> job{0};
        const float out_mul = 32.0f * 127.0f;
        ctx->pool.run_n(n_lin_workers, [&](int t) {
            std::vector<float> sx_buf(static_cast<size_t>(std::max<uint32_t>(m_img, 384u)));
            if (t == FastDitCtx::kLinThreads) {
                std::memcpy(ctx->fc_txt_3k.sw.ptr, w, w_bytes);
                quant_fp16_rows_to_i8_neon(src + static_cast<size_t>(hw) * D, static_cast<int8_t*>(ctx->fc_txt_3k.si.ptr), sx_buf.data(), valid_text, 384, D);
                ctx->fc_txt_3k.run();
                dequant_i8_add_gated_f32_neon(static_cast<const int8_t*>(ctx->fc_txt_3k.so.ptr), wsc, sx_buf.data(), gate, dst + static_cast<size_t>(hw) * D, valid_text, D, out_mul);
            } else {
                bool copied_w = false;
                while (true) {
                    int j = job.fetch_add(1);
                    if (j >= n_img_chunks) break;
                    if (!copied_w) {
                        std::memcpy(ctx->fc_3k[t].sw.ptr, w, w_bytes);
                        copied_w = true;
                    }
                    int r0 = j * static_cast<int>(m_img);
                    int rows = std::min(static_cast<int>(m_img), hw - r0);
                    quant_fp16_rows_to_i8_neon(src + static_cast<size_t>(r0) * D, static_cast<int8_t*>(ctx->fc_3k[t].si.ptr), sx_buf.data(), rows, static_cast<int>(m_img), D);
                    ctx->fc_3k[t].run();
                    dequant_i8_add_gated_f32_neon(static_cast<const int8_t*>(ctx->fc_3k[t].so.ptr), wsc, sx_buf.data(), gate, dst + static_cast<size_t>(r0) * D, rows, D, out_mul);
                }
            }
        });
    };

    auto run_ffn_up_gate_preq = [&](const int8_t* up_w, const float* up_sc) {
        const size_t slice_w_bytes = static_cast<size_t>(4096) * 3072;
        const float out_mul = 20.0f * 127.0f;
        const size_t img_in_bytes = static_cast<size_t>(m_img) * D;
        const size_t txt_in_bytes = static_cast<size_t>(384) * D;
        // Pin one 4096-column slice to each image worker instead of running four
        // separate slice barriers. Every worker now copies its 12.6 MB weight
        // slice once per layer (instead of once per slice) and streams all chunks
        // through the same NPU model. The text worker still walks all four slices.
        ctx->pool.run_n(n_lin_workers, [&](int t) {
            if (t == FastDitCtx::kLinThreads) {
                for (int sl = 0; sl < 4; ++sl) {
                    const int8_t* wp = up_w + static_cast<size_t>(sl) * slice_w_bytes;
                    const float* wsp = up_sc + sl * 4096;
                    __fp16* dst_base = (sl < 2) ? up_hidden.data() : up_gate.data();
                    int col_off = (sl % 2) * 4096;
                    std::memcpy(ctx->fc_txt_up4k.sw.ptr, wp, slice_w_bytes);
                    std::memcpy(ctx->fc_txt_up4k.si.ptr, y_q_txt.data(), txt_in_bytes);
                    ctx->fc_txt_up4k.run();
                    dequant_i8_to_fp16_neon(static_cast<const int8_t*>(ctx->fc_txt_up4k.so.ptr), wsp, y_sx_txt.data(), dst_base + static_cast<size_t>(hw) * FFN, valid_text, 4096, FFN, col_off, out_mul, nullptr, nullptr);
                }
            } else {
                const int sl = t;
                const int8_t* wp = up_w + static_cast<size_t>(sl) * slice_w_bytes;
                const float* wsp = up_sc + sl * 4096;
                __fp16* dst_base = (sl < 2) ? up_hidden.data() : up_gate.data();
                const int col_off = (sl % 2) * 4096;
                std::memcpy(ctx->fc_up4k[t].sw.ptr, wp, slice_w_bytes);
                for (int j = 0; j < n_img_chunks; ++j) {
                    int r0 = j * static_cast<int>(m_img);
                    int rows = std::min(static_cast<int>(m_img), hw - r0);
                    std::memcpy(ctx->fc_up4k[t].si.ptr, y_q_img.data() + static_cast<size_t>(j) * img_in_bytes, img_in_bytes);
                    ctx->fc_up4k[t].run();
                    dequant_i8_to_fp16_neon(static_cast<const int8_t*>(ctx->fc_up4k[t].so.ptr), wsp, y_sx_img.data() + r0, dst_base + static_cast<size_t>(r0) * FFN, rows, 4096, FFN, col_off, out_mul, nullptr, nullptr);
                }
            }
        });
    };

    auto run_ffn_down_add = [&](const __fp16* situ_in, const int8_t* dn_w0, const int8_t* dn_w1, const float* dn_sc, const float* gate, float* dst) {
        const size_t half_w_bytes = static_cast<size_t>(3072) * 4096;
        const float out_mul = 12.0f * 127.0f;
        const int8_t* w_halves[2] = {dn_w0, dn_w1};
        for (int hk = 0; hk < 2; ++hk) {
            std::atomic<int> job{0};
            ctx->pool.run_n(n_lin_workers, [&](int t) {
                std::vector<float> sx_buf(static_cast<size_t>(std::max<uint32_t>(m_img, 384u)));
                if (t == FastDitCtx::kLinThreads) {
                    std::memcpy(ctx->fc_txt_dn4k.sw.ptr, w_halves[hk], half_w_bytes);
                    quant_fp16_strided_to_i8_neon(situ_in + static_cast<size_t>(hw) * FFN, FFN, hk * 4096, static_cast<int8_t*>(ctx->fc_txt_dn4k.si.ptr), sx_buf.data(), valid_text, 384, 4096);
                    ctx->fc_txt_dn4k.run();
                    dequant_i8_add_gated_f32_neon(static_cast<const int8_t*>(ctx->fc_txt_dn4k.so.ptr), dn_sc, sx_buf.data(), gate, dst + static_cast<size_t>(hw) * D, valid_text, D, out_mul);
                } else {
                    bool copied_w = false;
                    while (true) {
                        int j = job.fetch_add(1);
                        if (j >= n_img_chunks) break;
                        if (!copied_w) {
                            std::memcpy(ctx->fc_dn4k[t].sw.ptr, w_halves[hk], half_w_bytes);
                            copied_w = true;
                        }
                        int r0 = j * static_cast<int>(m_img);
                        int rows = std::min(static_cast<int>(m_img), hw - r0);
                        quant_fp16_strided_to_i8_neon(situ_in + static_cast<size_t>(r0) * FFN, FFN, hk * 4096, static_cast<int8_t*>(ctx->fc_dn4k[t].si.ptr), sx_buf.data(), rows, static_cast<int>(m_img), 4096);
                        ctx->fc_dn4k[t].run();
                        dequant_i8_add_gated_f32_neon(static_cast<const int8_t*>(ctx->fc_dn4k[t].so.ptr), dn_sc, sx_buf.data(), gate, dst + static_cast<size_t>(r0) * D, rows, D, out_mul);
                    }
                }
            });
        }
    };

    for (uint32_t li = 0; li < ctx->num_layers; ++li) {
        if (cancel && cancel->load()) {
            err = "cancelled";
            return false;
        }
        if (li + 1 < ctx->num_layers) {
            void* next_p = static_cast<uint8_t*>(ctx->map_ptr) + 4096ULL + static_cast<uint64_t>(li + 1) * ctx->layer_stride;
            ::madvise(next_p, static_cast<size_t>(ctx->layer_stride), MADV_WILLNEED);
        }
        LayerView lv = ctx->layer(li);
        bool track = (li == 0 || li + 1 == ctx->num_layers);

        double te0 = now_ms();
        ctx->pool.parallel_for(S, 8, [&](int s0, int s1) {
            rmsnorm_mod_f32_to_fp16(x_inout, lv.norm1, shift_a, scale_a, y_buf.data(), s0, s1, D);
        });
        elem_ms += now_ms() - te0;

        double tl0 = now_ms();
        prequant_y_buf();
        run_linear_3k_preq_to_fp16(lv.q_w, lv.q_sc, q_fp16.data(), track);
        run_linear_3k_preq_to_fp16(lv.k_w, lv.k_sc, k_fp16.data(), false);
        run_linear_3k_preq_to_fp16(lv.v_w, lv.v_sc, v_fp16.data(), false);
        lin_qkv_ms += now_ms() - tl0;
        lin_ms += now_ms() - tl0;

        double ta0 = now_ms();
        double tpq0 = now_ms();
        ctx->pool.parallel_for(S, 8, [&](int s0, int s1) {
            prepare_qk_head_i8(q_fp16.data(), lv.q_norm, rope, q_i8.data(), q_sc.data(), S, H, HD, s0, s1);
            prepare_qk_head_i8(k_fp16.data(), lv.k_norm, rope, k_i8.data(), k_sc.data(), S, H, HD, s0, s1);
        });
        attn_prep_qk_ms += now_ms() - tpq0;
        double tpv0 = now_ms();
        ctx->pool.parallel_for(H, 8, [&](int h0, int h1) {
            prepare_v_tiled_u8(v_fp16.data(), v_u8.data(), v_sc.data(), S, H, HD, static_cast<int>(kt), n_tiles, h0, h1);
        });
        attn_prep_v_ms += now_ms() - tpv0;

        {
            double tcore0 = now_ms();
            double a_qkt[FastDitCtx::kNpuAttnThreads] = {};
            double a_pv[FastDitCtx::kNpuAttnThreads] = {};
            double a_copy[FastDitCtx::kCpuAttnThreads] = {};
            double a_sm[FastDitCtx::kCpuAttnThreads] = {};
            double a_acc[FastDitCtx::kCpuAttnThreads] = {};
            const float score_mul = (16.0f * 127.0f) * (1.0f / std::sqrt(static_cast<float>(HD)));
            const float pv_out_mul = 3.0f;
            const int total_jobs = H * n_qchunks;

            struct NpuTask { int slot; bool is_pv; };
            struct CpuTask { int slot; int kind; };
            std::mutex npu_mu, cpu_mu;
            std::condition_variable npu_cv, cpu_cv;
            std::deque<NpuTask> npu_q;
            std::deque<CpuTask> cpu_q;
            bool npu_done = false;
            bool cpu_done = false;
            std::atomic<int> next_job{0};
            std::atomic<int> jobs_done{0};
            AttentionAffinityMasks affinity = detect_attention_affinity_masks();

            const int init_slots = std::min(FastDitCtx::kThreads, total_jobs);
            for (int s = 0; s < init_slots; ++s) {
                cpu_q.push_back(CpuTask{s, 0});
            }

            auto push_npu = [&](int slot, bool is_pv) {
                {
                    std::lock_guard<std::mutex> lk(npu_mu);
                    npu_q.push_back(NpuTask{slot, is_pv});
                }
                npu_cv.notify_one();
            };

            auto push_cpu = [&](int slot, int kind) {
                {
                    std::lock_guard<std::mutex> lk(cpu_mu);
                    cpu_q.push_back(CpuTask{slot, kind});
                }
                cpu_cv.notify_one();
            };

            auto finish_all = [&]() {
                {
                    std::lock_guard<std::mutex> lk(npu_mu);
                    npu_done = true;
                }
                npu_cv.notify_all();
                {
                    std::lock_guard<std::mutex> lk(cpu_mu);
                    cpu_done = true;
                }
                cpu_cv.notify_all();
            };

            ctx->pool.run_n(FastDitCtx::kNpuAttnThreads + FastDitCtx::kCpuAttnThreads, [&](int tid) {
                cpu_set_t saved_affinity{};
                bool affinity_saved = false;
                if (affinity.valid && sched_getaffinity(0, sizeof(saved_affinity), &saved_affinity) == 0) {
                    bool little = tid >= FastDitCtx::kNpuAttnThreads
                            && tid < FastDitCtx::kNpuAttnThreads + 4;
                    cpu_set_t target = little ? affinity.little : affinity.big;
                    affinity_saved = sched_setaffinity(0, sizeof(target), &target) == 0;
                }
                if (tid < FastDitCtx::kNpuAttnThreads) {
                    double l_qkt = 0.0;
                    double l_pv = 0.0;
                    while (true) {
                        NpuTask task{};
                        {
                            std::unique_lock<std::mutex> lk(npu_mu);
                            npu_cv.wait(lk, [&]() { return !npu_q.empty() || npu_done; });
                            if (npu_q.empty()) break;
                            task = npu_q.front();
                            npu_q.pop_front();
                        }
                        AttnWorker& w = ctx->attn_w[task.slot];
                        if (!task.is_pv) {
                            double tq0 = now_ms();
                            int rc = g_nn.execCompute(w.qkt_exec);
                            l_qkt += now_ms() - tq0;
                            if (rc != kNnNoError) {
                                __android_log_print(ANDROID_LOG_ERROR, "at2i_fast_dit", "qkt exec rc=%d mq=%u kt=%u", rc, mq, kt);
                            }
                            push_cpu(task.slot, 1);
                        } else {
                            double tp0 = now_ms();
                            int rc = g_nn.execCompute(w.pv_exec);
                            l_pv += now_ms() - tp0;
                            if (rc != kNnNoError) {
                                __android_log_print(ANDROID_LOG_ERROR, "at2i_fast_dit", "pv exec rc=%d mq=%u kt=%u", rc, mq, kt);
                            }
                            push_cpu(task.slot, 2);
                        }
                    }
                    a_qkt[tid] = l_qkt;
                    a_pv[tid] = l_pv;
                } else {
                    const int cid = tid - FastDitCtx::kNpuAttnThreads;
                    const int16x8_t v128 = vdupq_n_s16(128);
                    double l_copy = 0.0;
                    double l_sm = 0.0;
                    double l_acc = 0.0;
                    auto start_new_job = [&](int slot) {
                        int j = next_job.fetch_add(1);
                        if (j >= total_jobs) return;
                        AttnSlotState& st = attn_slots[slot];
                        AttnWorker& w = ctx->attn_w[slot];
                        st.h = j / n_qchunks;
                        st.q0 = (j % n_qchunks) * static_cast<int>(mq);
                        st.q_valid = std::min(static_cast<int>(mq), S - st.q0);
                        st.kti = 0;

                        double tc0 = now_ms();
                        std::memcpy(w.q_shm.ptr, q_i8.data() + (static_cast<size_t>(st.h) * S + st.q0) * HD, static_cast<size_t>(st.q_valid) * HD);
                        if (st.q_valid < static_cast<int>(mq)) {
                            std::memset(static_cast<uint8_t*>(w.q_shm.ptr) + static_cast<size_t>(st.q_valid) * HD, 0, static_cast<size_t>(mq - st.q_valid) * HD);
                        }
                        int k_valid = std::min(static_cast<int>(kt), S);
                        std::memcpy(w.k_shm.ptr, k_i8.data() + static_cast<size_t>(st.h) * S * HD, static_cast<size_t>(k_valid) * HD);
                        if (k_valid < static_cast<int>(kt)) {
                            std::memset(static_cast<uint8_t*>(w.k_shm.ptr) + static_cast<size_t>(k_valid) * HD, 0, static_cast<size_t>(kt - k_valid) * HD);
                        }
                        l_copy += now_ms() - tc0;

                        double ta1 = now_ms();
                        for (int m = 0; m < st.q_valid; ++m) {
                            st.rmax[m] = -1e30f;
                            st.rsum[m] = 0.0f;
                        }
                        std::memset(st.o_acc.data(), 0, static_cast<size_t>(st.q_valid) * HD * sizeof(float));
                        l_acc += now_ms() - ta1;

                        push_npu(slot, false);
                    };

                    while (true) {
                        CpuTask task{};
                        {
                            std::unique_lock<std::mutex> lk(cpu_mu);
                            cpu_cv.wait(lk, [&]() { return !cpu_q.empty() || cpu_done; });
                            if (cpu_q.empty()) break;
                            task = cpu_q.front();
                            cpu_q.pop_front();
                        }
                        if (task.kind == 0) {
                            start_new_job(task.slot);
                        } else if (task.kind == 1) {
                            AttnSlotState& st = attn_slots[task.slot];
                            AttnWorker& w = ctx->attn_w[task.slot];
                            int k0 = st.kti * static_cast<int>(kt);
                            int k_valid = std::min(static_cast<int>(kt), S - k0);
                            const float* qsc_row = q_sc.data() + static_cast<size_t>(st.h) * S + st.q0;
                            const float* kp = k_sc.data() + static_cast<size_t>(st.h) * S + k0;
                            const int8_t* s_base = static_cast<const int8_t*>(w.s_shm.ptr);
                            uint8_t* p_base = static_cast<uint8_t*>(w.p_shm.ptr);

                            double tsm0 = now_ms();
                            for (int m = 0; m < st.q_valid; ++m) {
                                float lm = 0.0f;
                                float lt = 0.0f;
                                float rsc = 1.0f;
                                softmax_tile_to_u8(
                                    s_base + static_cast<size_t>(m) * kt,
                                    kp, qsc_row[m] * score_mul,
                                    st.tile_tmp.data(),
                                    p_base + static_cast<size_t>(m) * kt,
                                    k_valid, static_cast<int>(kt), lm, lt, rsc);
                                float old = st.rmax[m];
                                float nm = old > lm ? old : lm;
                                float a = old <= -1e29f ? 0.0f : std::exp(old - nm);
                                float b = std::exp(lm - nm);
                                st.alpha[m] = a;
                                st.beta[m] = b * rsc;
                                st.rsum[m] = st.rsum[m] * a + lt * b;
                                st.rmax[m] = nm;
                            }
                            l_sm += now_ms() - tsm0;

                            double tvc0 = now_ms();
                            const uint8_t* vsrc = v_u8.data() + (static_cast<size_t>(st.h) * n_tiles + st.kti) * HD * kt;
                            std::memcpy(w.v_shm.ptr, vsrc, static_cast<size_t>(HD) * kt);
                            l_copy += now_ms() - tvc0;

                            push_npu(task.slot, true);
                        } else {
                            AttnSlotState& st = attn_slots[task.slot];
                            AttnWorker& w = ctx->attn_w[task.slot];
                            const float* vsh = v_sc.data() + st.h * HD;
                            const uint8_t* op = static_cast<const uint8_t*>(w.o_shm.ptr);

                            double tac0 = now_ms();
                            for (int m = 0; m < st.q_valid; ++m) {
                                float a = st.alpha[m];
                                float b = st.beta[m] * pv_out_mul;
                                const uint8_t* orow = op + static_cast<size_t>(m) * HD;
                                float* arow = st.o_acc.data() + static_cast<size_t>(m) * HD;
                                for (int d = 0; d < HD; d += 8) {
                                    int16x8_t o16 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vld1_u8(orow + d))), v128);
                                    float32x4_t f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(o16)));
                                    float32x4_t f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(o16)));
                                    float32x4_t sc0 = vmulq_n_f32(vld1q_f32(vsh + d), b);
                                    float32x4_t sc1 = vmulq_n_f32(vld1q_f32(vsh + d + 4), b);
                                    vst1q_f32(arow + d, vmlaq_f32(vmulq_n_f32(vld1q_f32(arow + d), a), f0, sc0));
                                    vst1q_f32(arow + d + 4, vmlaq_f32(vmulq_n_f32(vld1q_f32(arow + d + 4), a), f1, sc1));
                                }
                            }
                            l_acc += now_ms() - tac0;

                            ++st.kti;
                            if (st.kti < n_tiles) {
                                int k0 = st.kti * static_cast<int>(kt);
                                int k_valid = std::min(static_cast<int>(kt), S - k0);
                                double tkc0 = now_ms();
                                std::memcpy(w.k_shm.ptr, k_i8.data() + (static_cast<size_t>(st.h) * S + k0) * HD, static_cast<size_t>(k_valid) * HD);
                                if (k_valid < static_cast<int>(kt)) {
                                    std::memset(static_cast<uint8_t*>(w.k_shm.ptr) + static_cast<size_t>(k_valid) * HD, 0, static_cast<size_t>(kt - k_valid) * HD);
                                }
                                l_copy += now_ms() - tkc0;
                                push_npu(task.slot, false);
                            } else {
                                double tst0 = now_ms();
                                for (int m = 0; m < st.q_valid; ++m) {
                                    float inv = 1.0f / std::max(st.rsum[m], 1e-12f);
                                    const float* arow = st.o_acc.data() + static_cast<size_t>(m) * HD;
                                    __fp16* dst_p = attn_fp16.data() + static_cast<size_t>(st.q0 + m) * D + st.h * HD;
                                    for (int d = 0; d < HD; d += 8) {
                                        float32x4_t r0 = vmulq_n_f32(vld1q_f32(arow + d), inv);
                                        float32x4_t r1 = vmulq_n_f32(vld1q_f32(arow + d + 4), inv);
                                        float16x8_t fv = vcombine_f16(vcvt_f16_f32(r0), vcvt_f16_f32(r1));
                                        vst1q_f16(dst_p + d, fv);
                                    }
                                }
                                l_acc += now_ms() - tst0;

                                int done_now = jobs_done.fetch_add(1) + 1;
                                if (done_now == total_jobs) {
                                    finish_all();
                                } else {
                                    start_new_job(task.slot);
                                }
                            }
                        }
                    }
                    a_copy[cid] = l_copy;
                    a_sm[cid] = l_sm;
                    a_acc[cid] = l_acc;
                }
                if (affinity_saved) {
                    sched_setaffinity(0, sizeof(saved_affinity), &saved_affinity);
                }
            });
            attn_core_ms += now_ms() - tcore0;
            for (int t = 0; t < FastDitCtx::kNpuAttnThreads; ++t) {
                attn_qkt_ms += a_qkt[t];
                attn_pv_ms += a_pv[t];
            }
            for (int t = 0; t < FastDitCtx::kCpuAttnThreads; ++t) {
                attn_copy_ms += a_copy[t];
                attn_softmax_ms += a_sm[t];
                attn_acc_ms += a_acc[t];
            }
        }
        attn_ms += now_ms() - ta0;

        double tl1 = now_ms();
        run_linear_3k_add_gated(attn_fp16.data(), lv.o_w, lv.o_sc, gate_a, x_inout);
        lin_o_ms += now_ms() - tl1;
        lin_ms += now_ms() - tl1;

        double te1 = now_ms();
        ctx->pool.parallel_for(S, 8, [&](int s0, int s1) {
            rmsnorm_mod_f32_to_fp16(x_inout, lv.norm2, shift_f, scale_f, y_buf.data(), s0, s1, D);
        });
        elem_ms += now_ms() - te1;

        double tl2 = now_ms();
        prequant_y_buf();
        run_ffn_up_gate_preq(lv.up_w, lv.up_sc);
        lin_up_ms += now_ms() - tl2;
        lin_ms += now_ms() - tl2;

        double te2 = now_ms();
        ctx->pool.parallel_for(S, 8, [&](int s0, int s1) {
            for (int s = s0; s < s1; ++s) {
                moss_situ_neon(
                    up_hidden.data() + static_cast<size_t>(s) * FFN,
                    up_gate.data() + static_cast<size_t>(s) * FFN,
                    FFN);
            }
        });
        elem_ms += now_ms() - te2;

        double tl3 = now_ms();
        run_ffn_down_add(up_hidden.data(), lv.dn_w0, lv.dn_w1, lv.dn_sc, gate_f, x_inout);
        lin_down_ms += now_ms() - tl3;
        lin_ms += now_ms() - tl3;

        if (ctx->evict_layers && li > 0) {
            void* prev_p = static_cast<uint8_t*>(ctx->map_ptr) + 4096ULL + static_cast<uint64_t>(li - 1) * ctx->layer_stride;
            ::madvise(prev_p, static_cast<size_t>(ctx->layer_stride), MADV_DONTNEED);
        }
        if (cb) {
            cb(static_cast<int>(li + 1), static_cast<int>(ctx->num_layers), "NPU 层 " + std::to_string(li + 1) + "/42");
        }
    }

    int64_t nan_cnt = 0;
    const size_t check_n = static_cast<size_t>(hw) * D;
    for (size_t i = 0; i < check_n; ++i) {
        if (!std::isfinite(x_inout[i])) ++nan_cnt;
    }
    double total_ms = now_ms() - t_pass0;
    double clip_pct = tot_cnt > 0 ? (100.0 * static_cast<double>(clip_cnt) / static_cast<double>(tot_cnt)) : 0.0;
    char jbuf[1024];
    std::snprintf(
        jbuf, sizeof(jbuf),
        "{\"pass_ms\":%.1f,\"linear_ms\":%.1f,\"attn_ms\":%.1f,\"elem_ms\":%.1f,"
        "\"lin_qkv_ms\":%.1f,\"lin_o_ms\":%.1f,\"lin_up_ms\":%.1f,\"lin_down_ms\":%.1f,"
        "\"attn_prep_qk_ms\":%.1f,\"attn_prep_v_ms\":%.1f,\"attn_core_ms\":%.1f,"
        "\"attn_qkt_ms\":%.1f,\"attn_copy_ms\":%.1f,\"attn_softmax_ms\":%.1f,"
        "\"attn_pv_ms\":%.1f,\"attn_acc_ms\":%.1f,"
        "\"clip_pct\":%.3f,\"nan\":%lld,\"seq\":%d}",
        total_ms, lin_ms, attn_ms, elem_ms,
        lin_qkv_ms, lin_o_ms, lin_up_ms, lin_down_ms,
        attn_prep_qk_ms, attn_prep_v_ms, attn_core_ms,
        attn_qkt_ms, attn_copy_ms, attn_softmax_ms,
        attn_pv_ms, attn_acc_ms,
        clip_pct, static_cast<long long>(nan_cnt), S);
    summary_json = jbuf;
    __android_log_print(ANDROID_LOG_INFO, "at2i_fast_dit", "pass done %s", jbuf);
    return true;
}

}
