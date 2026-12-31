#include "at2i_fast_dit.hpp"

#include <android/log.h>
#include <arm_neon.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <time.h>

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

constexpr float kQktOutRange = 16.0f;
constexpr float kPvOutRange = 3.0f;
constexpr int kAttnLanes = 12;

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

struct FcSpec {
    uint32_t M = 0;
    uint32_t N = 0;
    uint32_t K = 0;
    int32_t ttype = 0;
    float in_sc = 0.0f;
    int32_t in_zp = 0;
    float w_sc = 0.0f;
    int32_t w_zp = 0;
    float out_sc = 0.0f;
    int32_t out_zp = 0;
};

static FcSpec linear_spec(uint32_t m, uint32_t n, uint32_t k, float out_range) {
    const float s127 = 1.0f / 127.0f;
    FcSpec s;
    s.M = m;
    s.N = n;
    s.K = k;
    s.ttype = kNnTensorQuant8AsymmSigned;
    s.in_sc = s127;
    s.in_zp = 0;
    s.w_sc = s127;
    s.w_zp = 0;
    s.out_sc = out_range / 127.0f;
    s.out_zp = 0;
    return s;
}

static FcSpec qkt_spec(uint32_t m, uint32_t n, uint32_t k) {
    const float s127 = 1.0f / 127.0f;
    FcSpec s;
    s.M = m;
    s.N = n;
    s.K = k;
    s.ttype = kNnTensorQuant8AsymmSigned;
    s.in_sc = s127;
    s.in_zp = 0;
    s.w_sc = s127;
    s.w_zp = 0;
    s.out_sc = kQktOutRange / 127.0f;
    s.out_zp = 0;
    return s;
}

static FcSpec pv_spec(uint32_t m, uint32_t n, uint32_t k) {
    FcSpec s;
    s.M = m;
    s.N = n;
    s.K = k;
    s.ttype = kNnTensorQuant8Asymm;
    s.in_sc = 1.0f / 255.0f;
    s.in_zp = 0;
    s.w_sc = 1.0f / 127.0f;
    s.w_zp = 128;
    s.out_sc = kPvOutRange / 127.0f;
    s.out_zp = 128;
    return s;
}

struct FcComp {
    ANeuralNetworksModel* model = nullptr;
    ANeuralNetworksCompilation* comp = nullptr;
    uint32_t M = 0;
    uint32_t N = 0;
    uint32_t K = 0;

    bool init(ANeuralNetworksDevice* dev, const FcSpec& s) {
        release();
        M = s.M; N = s.N; K = s.K;
        if (g_nn.modelCreate(&model) != kNnNoError) return false;
        uint32_t di[2] = {M, K};
        uint32_t dw[2] = {N, K};
        uint32_t db[1] = {N};
        uint32_t do_[2] = {M, N};
        ANeuralNetworksOperandType ti{s.ttype, 2, di, s.in_sc, s.in_zp};
        ANeuralNetworksOperandType tw{s.ttype, 2, dw, s.w_sc, s.w_zp};
        ANeuralNetworksOperandType tb{kNnTensorInt32, 1, db, s.in_sc * s.w_sc, 0};
        ANeuralNetworksOperandType tf{kNnInt32, 0, nullptr, 0.0f, 0};
        ANeuralNetworksOperandType to{s.ttype, 2, do_, s.out_sc, s.out_zp};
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
        return true;
    }

    void release() {
        if (comp) { g_nn.compFree(comp); comp = nullptr; }
        if (model) { g_nn.modelFree(model); model = nullptr; }
        M = N = K = 0;
    }

    ~FcComp() { release(); }
};

struct FcDoubleSlot {
    struct WExecEntry {
        const ANeuralNetworksMemory* mem = nullptr;
        size_t off = ~size_t(0);
        ANeuralNetworksExecution* ex[2] = {nullptr, nullptr};
    };
    FcComp own;
    FcComp* comp = nullptr;
    ShmBuf si[2];
    ShmBuf so[2];
    WExecEntry cache[16];
    int cache_n = 0;
    ANeuralNetworksExecution* exec[2] = {nullptr, nullptr};

    bool init(ANeuralNetworksDevice* dev, const FcSpec& s) {
        release();
        if (!own.init(dev, s)) {
            release();
            return false;
        }
        comp = &own;
        size_t ib = static_cast<size_t>(comp->M) * comp->K;
        size_t ob = static_cast<size_t>(comp->M) * comp->N;
        if (!si[0].init("fi0", ib) || !si[1].init("fi1", ib)
            || !so[0].init("fo0", ob) || !so[1].init("fo1", ob)) {
            release();
            return false;
        }
        return true;
    }

    bool bind_weight(const ANeuralNetworksMemory* w_mem, size_t w_off) {
        for (int i = 0; i < cache_n; ++i) {
            if (cache[i].mem == w_mem && cache[i].off == w_off) {
                exec[0] = cache[i].ex[0];
                exec[1] = cache[i].ex[1];
                return true;
            }
        }
        if (cache_n >= 16) return false;
        WExecEntry& e = cache[cache_n];
        size_t ib = static_cast<size_t>(comp->M) * comp->K;
        size_t wb = static_cast<size_t>(comp->N) * comp->K;
        size_t ob = static_cast<size_t>(comp->M) * comp->N;
        for (int b = 0; b < 2; ++b) {
            if (g_nn.execCreate(comp->comp, &e.ex[b]) != kNnNoError) {
                if (e.ex[0]) { g_nn.execFree(e.ex[0]); e.ex[0] = nullptr; }
                return false;
            }
            if (g_nn.execSetReusable) g_nn.execSetReusable(e.ex[b], true);
            if (g_nn.execSetInputFromMemory(e.ex[b], 0, nullptr, si[b].mem, 0, ib) != kNnNoError
                || g_nn.execSetInputFromMemory(e.ex[b], 1, nullptr, w_mem, w_off, wb) != kNnNoError
                || g_nn.execSetOutputFromMemory(e.ex[b], 0, nullptr, so[b].mem, 0, ob) != kNnNoError) {
                if (e.ex[0]) { g_nn.execFree(e.ex[0]); e.ex[0] = nullptr; }
                if (e.ex[1]) { g_nn.execFree(e.ex[1]); e.ex[1] = nullptr; }
                return false;
            }
        }
        e.mem = w_mem;
        e.off = w_off;
        exec[0] = e.ex[0];
        exec[1] = e.ex[1];
        ++cache_n;
        return true;
    }

    int run(int b) {
        int rc = g_nn.execCompute(exec[b]);
        if (rc != kNnNoError) {
            __android_log_print(ANDROID_LOG_ERROR, "at2i_fast_dit", "fc exec rc=%d", rc);
        }
        return rc;
    }

    void free_execs() {
        for (int i = 0; i < cache_n; ++i) {
            for (int b = 0; b < 2; ++b) {
                if (cache[i].ex[b]) { g_nn.execFree(cache[i].ex[b]); cache[i].ex[b] = nullptr; }
            }
            cache[i].mem = nullptr;
            cache[i].off = ~size_t(0);
        }
        cache_n = 0;
        exec[0] = nullptr;
        exec[1] = nullptr;
    }

    void release() {
        free_execs();
        for (int b = 0; b < 2; ++b) {
            si[b].release();
            so[b].release();
        }
        comp = nullptr;
        own.release();
    }

    ~FcDoubleSlot() { release(); }
};

struct FcSingleSlot {
    FcComp own;
    FcComp* comp = nullptr;
    ShmBuf si;
    ShmBuf so;
    ANeuralNetworksExecution* exec = nullptr;
    const ANeuralNetworksMemory* bound_w_mem = nullptr;
    size_t bound_w_off = ~size_t(0);

    bool init(ANeuralNetworksDevice* dev, const FcSpec& s) {
        release();
        if (!own.init(dev, s)) {
            release();
            return false;
        }
        comp = &own;
        size_t ib = static_cast<size_t>(comp->M) * comp->K;
        size_t ob = static_cast<size_t>(comp->M) * comp->N;
        if (!si.init("fti", ib) || !so.init("fto", ob)) {
            release();
            return false;
        }
        return true;
    }

    bool bind_weight(const ANeuralNetworksMemory* w_mem, size_t w_off) {
        if (exec && bound_w_mem == w_mem && bound_w_off == w_off) {
            return true;
        }
        free_execs();
        size_t ib = static_cast<size_t>(comp->M) * comp->K;
        size_t wb = static_cast<size_t>(comp->N) * comp->K;
        size_t ob = static_cast<size_t>(comp->M) * comp->N;
        if (g_nn.execCreate(comp->comp, &exec) != kNnNoError) return false;
        if (g_nn.execSetReusable) g_nn.execSetReusable(exec, true);
        if (g_nn.execSetInputFromMemory(exec, 0, nullptr, si.mem, 0, ib) != kNnNoError
            || g_nn.execSetInputFromMemory(exec, 1, nullptr, w_mem, w_off, wb) != kNnNoError
            || g_nn.execSetOutputFromMemory(exec, 0, nullptr, so.mem, 0, ob) != kNnNoError) {
            free_execs();
            return false;
        }
        bound_w_mem = w_mem;
        bound_w_off = w_off;
        return true;
    }

    int run() {
        int rc = g_nn.execCompute(exec);
        if (rc != kNnNoError) {
            __android_log_print(ANDROID_LOG_ERROR, "at2i_fast_dit", "fc txt exec rc=%d", rc);
        }
        return rc;
    }

    void free_execs() {
        if (exec) { g_nn.execFree(exec); exec = nullptr; }
        bound_w_mem = nullptr;
        bound_w_off = ~size_t(0);
    }

    void release() {
        free_execs();
        si.release();
        so.release();
        comp = nullptr;
        own.release();
    }

    ~FcSingleSlot() { release(); }
};

struct AttnWorker {
    FcComp qkt_own;
    FcComp pv_own;
    FcComp qkt_txt_own;
    FcComp pv_txt_own;
    ShmBuf q_shm;
    ShmBuf k_shm;
    ShmBuf v_shm;
    ShmBuf o_shm;
    ShmBuf s_shm;
    ShmBuf p_shm;
    ANeuralNetworksExecution* qkt_exec = nullptr;
    ANeuralNetworksExecution* pv_exec = nullptr;
    ANeuralNetworksExecution* qkt_txt_exec = nullptr;
    ANeuralNetworksExecution* pv_txt_exec = nullptr;

    bool init(
        ANeuralNetworksDevice* dev,
        const FcSpec& qkt_s,
        const FcSpec& pv_s,
        const FcSpec& qkt_txt_s,
        const FcSpec& pv_txt_s,
        uint32_t mq,
        uint32_t kt_img,
        uint32_t kt_txt) {
        release();
        const uint32_t kt_max = std::max(kt_img, kt_txt);
        if (!q_shm.init("aq", static_cast<size_t>(mq) * 128)
            || !k_shm.init("ak", static_cast<size_t>(kt_max) * 128)
            || !v_shm.init("av", static_cast<size_t>(128) * kt_max)
            || !o_shm.init("ao", static_cast<size_t>(mq) * 128)
            || !s_shm.init("as", static_cast<size_t>(mq) * kt_max)
            || !p_shm.init("ap", static_cast<size_t>(mq) * kt_max)) {
            release();
            return false;
        }
        if (!qkt_own.init(dev, qkt_s) || !pv_own.init(dev, pv_s)) { release(); return false; }
        if (g_nn.execCreate(qkt_own.comp, &qkt_exec) != kNnNoError) { release(); return false; }
        if (g_nn.execSetReusable) g_nn.execSetReusable(qkt_exec, true);
        if (g_nn.execSetInputFromMemory(qkt_exec, 0, nullptr, q_shm.mem, 0, static_cast<size_t>(mq) * 128) != kNnNoError
            || g_nn.execSetInputFromMemory(qkt_exec, 1, nullptr, k_shm.mem, 0, static_cast<size_t>(kt_img) * 128) != kNnNoError
            || g_nn.execSetOutputFromMemory(qkt_exec, 0, nullptr, s_shm.mem, 0, static_cast<size_t>(mq) * kt_img) != kNnNoError) {
            release();
            return false;
        }

        if (g_nn.execCreate(pv_own.comp, &pv_exec) != kNnNoError) { release(); return false; }
        if (g_nn.execSetReusable) g_nn.execSetReusable(pv_exec, true);
        if (g_nn.execSetInputFromMemory(pv_exec, 0, nullptr, p_shm.mem, 0, static_cast<size_t>(mq) * kt_img) != kNnNoError
            || g_nn.execSetInputFromMemory(pv_exec, 1, nullptr, v_shm.mem, 0, static_cast<size_t>(128) * kt_img) != kNnNoError
            || g_nn.execSetOutputFromMemory(pv_exec, 0, nullptr, o_shm.mem, 0, static_cast<size_t>(mq) * 128) != kNnNoError) {
            release();
            return false;
        }

        if (kt_txt > 0) {
            if (!qkt_txt_own.init(dev, qkt_txt_s) || !pv_txt_own.init(dev, pv_txt_s)) { release(); return false; }
            if (g_nn.execCreate(qkt_txt_own.comp, &qkt_txt_exec) != kNnNoError) { release(); return false; }
            if (g_nn.execSetReusable) g_nn.execSetReusable(qkt_txt_exec, true);
            if (g_nn.execSetInputFromMemory(qkt_txt_exec, 0, nullptr, q_shm.mem, 0, static_cast<size_t>(mq) * 128) != kNnNoError
                || g_nn.execSetInputFromMemory(qkt_txt_exec, 1, nullptr, k_shm.mem, 0, static_cast<size_t>(kt_txt) * 128) != kNnNoError
                || g_nn.execSetOutputFromMemory(qkt_txt_exec, 0, nullptr, s_shm.mem, 0, static_cast<size_t>(mq) * kt_txt) != kNnNoError) {
                release();
                return false;
            }

            if (g_nn.execCreate(pv_txt_own.comp, &pv_txt_exec) != kNnNoError) { release(); return false; }
            if (g_nn.execSetReusable) g_nn.execSetReusable(pv_txt_exec, true);
            if (g_nn.execSetInputFromMemory(pv_txt_exec, 0, nullptr, p_shm.mem, 0, static_cast<size_t>(mq) * kt_txt) != kNnNoError
                || g_nn.execSetInputFromMemory(pv_txt_exec, 1, nullptr, v_shm.mem, 0, static_cast<size_t>(128) * kt_txt) != kNnNoError
                || g_nn.execSetOutputFromMemory(pv_txt_exec, 0, nullptr, o_shm.mem, 0, static_cast<size_t>(mq) * 128) != kNnNoError) {
                release();
                return false;
            }
        }
        return true;
    }

    void release() {
        if (qkt_exec) { g_nn.execFree(qkt_exec); qkt_exec = nullptr; }
        if (pv_exec) { g_nn.execFree(pv_exec); pv_exec = nullptr; }
        if (qkt_txt_exec) { g_nn.execFree(qkt_txt_exec); qkt_txt_exec = nullptr; }
        if (pv_txt_exec) { g_nn.execFree(pv_txt_exec); pv_txt_exec = nullptr; }
        q_shm.release(); k_shm.release(); v_shm.release(); o_shm.release();
        s_shm.release();
        p_shm.release();
        qkt_own.release();
        pv_own.release();
        qkt_txt_own.release();
        pv_txt_own.release();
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
    uint64_t layer_file_off;
    uint64_t rel_q_w;
    uint64_t rel_k_w;
    uint64_t rel_v_w;
    uint64_t rel_o_w;
    uint64_t rel_up_w;
    uint64_t rel_dn_w0;
    uint64_t rel_dn_w1;
};

static double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

struct AttentionAffinityMasks {
    cpu_set_t little{};
    cpu_set_t big{};
    int little_count = 0;
    int big_count = 0;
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
        std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", c);
        FILE* file = std::fopen(path, "r");
        if (!file) return masks;
        long long value = 0;
        int scanned = std::fscanf(file, "%lld", &value);
        std::fclose(file);
        if (scanned != 1 || value <= 0) return masks;
        freq[c] = value;
        if (min_freq < 0 || value < min_freq) min_freq = value;
        if (value > max_freq) max_freq = value;
    }
    if (min_freq <= 0 || max_freq * 10 <= min_freq * 12) return masks;
    for (int c = 0; c < CPU_SETSIZE; ++c) {
        if (!CPU_ISSET(c, &allowed) || freq[c] <= 0) continue;
        if (freq[c] * 10 <= min_freq * 12) {
            CPU_SET(c, &masks.little);
            ++masks.little_count;
        } else {
            CPU_SET(c, &masks.big);
            ++masks.big_count;
        }
    }
    masks.valid = masks.little_count > 0 && masks.big_count > 0;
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

static inline float16x8_t fast_exp_neg_f16_neon(float16x8_t x) {
    x = vmaxq_f16(x, vdupq_n_f16(static_cast<__fp16>(-9.7f)));
    float16x8_t z = vmulq_n_f16(x, static_cast<__fp16>(1.44269504f));
    float16x8_t fl = vrndmq_f16(z);
    float16x8_t f = vsubq_f16(z, fl);
    float16x8_t p = vfmaq_f16(vdupq_n_f16(static_cast<__fp16>(0.2402265f)), f, vdupq_n_f16(static_cast<__fp16>(0.0555041f)));
    p = vfmaq_f16(vdupq_n_f16(static_cast<__fp16>(0.6931472f)), f, p);
    p = vfmaq_f16(vdupq_n_f16(static_cast<__fp16>(1.0f)), f, p);
    int16x8_t e = vshlq_n_s16(vaddq_s16(vcvtq_s16_f16(fl), vdupq_n_s16(15)), 10);
    return vmulq_f16(p, vreinterpretq_f16_s16(e));
}

struct ThreadPool {
    std::vector<std::thread> workers;
    std::mutex mu;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::function<void(int)> cur_fn;
    int cur_n = 0;
    int active_rem = 0;
    uint64_t gen = 0;
    bool stop = false;

    void init(int num_threads) {
        if (!workers.empty()) return;
        workers.reserve(static_cast<size_t>(num_threads));
        for (int i = 0; i < num_threads; ++i) {
            workers.emplace_back([this, i]() {
                uint64_t my_gen = 0;
                while (true) {
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv_work.wait(lk, [&]() { return stop || gen != my_gen; });
                        if (stop) return;
                        my_gen = gen;
                        if (i >= cur_n) continue;
                    }
                    cur_fn(i);
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        if (--active_rem == 0) cv_done.notify_one();
                    }
                }
            });
        }
    }

    template <typename Fn>
    void run_n(int n, Fn&& fn) {
        if (n <= 0) return;
        if (workers.empty()) init(12);
        if (n == 1 || workers.empty()) {
            fn(0);
            return;
        }
        const int run_cnt = std::min(n, static_cast<int>(workers.size()));
        {
            std::lock_guard<std::mutex> lk(mu);
            cur_fn = std::function<void(int)>(std::forward<Fn>(fn));
            cur_n = run_cnt;
            active_rem = run_cnt;
            ++gen;
        }
        cv_work.notify_all();
        {
            std::unique_lock<std::mutex> lk(mu);
            cv_done.wait(lk, [&]() { return active_rem == 0; });
            cur_fn = std::function<void(int)>();
        }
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

struct PipeSync {
    std::mutex mu;
    std::condition_variable cv;
    int phase = 0;
    int post_idx = -1;
    int prep_idx = -1;
    int buf_idx = 0;
};

static void quant_fp16_rows_to_i8_neon(const __fp16* src, int8_t* dst, float* row_sx, int rows, int pad_rows, int cols) {
    const int8x8_t v127 = vdup_n_s8(127);
    const int8x8_t vm127 = vdup_n_s8(-127);
    for (int r = 0; r < rows; ++r) {
        const __fp16* rp = src + static_cast<size_t>(r) * cols;
        int8_t* dp = dst + static_cast<size_t>(r) * cols;
        float32x4_t vmax0 = vdupq_n_f32(1e-8f);
        float32x4_t vmax1 = vdupq_n_f32(1e-8f);
        for (int c = 0; c + 8 <= cols; c += 8) {
            float16x8_t h = vld1q_f16(rp + c);
            vmax0 = vmaxq_f32(vmax0, vabsq_f32(vcvt_f32_f16(vget_low_f16(h))));
            vmax1 = vmaxq_f32(vmax1, vabsq_f32(vcvt_f32_f16(vget_high_f16(h))));
        }
        float mx = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
        row_sx[r] = mx / 127.0f;
        float32x4_t vinv = vdupq_n_f32(127.0f / mx);
        for (int c = 0; c + 8 <= cols; c += 8) {
            float16x8_t h = vld1q_f16(rp + c);
            int32x4_t qlo = vcvtnq_s32_f32(vmulq_f32(vcvt_f32_f16(vget_low_f16(h)), vinv));
            int32x4_t qhi = vcvtnq_s32_f32(vmulq_f32(vcvt_f32_f16(vget_high_f16(h)), vinv));
            int16x8_t q16 = vcombine_s16(vqmovn_s32(qlo), vqmovn_s32(qhi));
            int8x8_t q8 = vmax_s8(vmin_s8(vqmovn_s16(q16), v127), vm127);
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

static void rmsnorm_mod_f32_to_i8_chunk(
    const float* x, const float* nw, const float* shift, const float* scale,
    int8_t* dst, float* row_sx, float* tmp,
    int r0, int rows, int pad_rows, int dim) {
    const float inv_d = 1.0f / static_cast<float>(dim);
    const float32x4_t vone = vdupq_n_f32(1.0f);
    const int8x8_t v127 = vdup_n_s8(127);
    const int8x8_t vm127 = vdup_n_s8(-127);
    for (int r = 0; r < rows; ++r) {
        const float* xp = x + static_cast<size_t>(r0 + r) * dim;
        int8_t* dp = dst + static_cast<size_t>(r) * dim;
        float32x4_t acc0 = vdupq_n_f32(0.0f);
        float32x4_t acc1 = vdupq_n_f32(0.0f);
        for (int i = 0; i < dim; i += 8) {
            float32x4_t v0 = vld1q_f32(xp + i);
            float32x4_t v1 = vld1q_f32(xp + i + 4);
            acc0 = vmlaq_f32(acc0, v0, v0);
            acc1 = vmlaq_f32(acc1, v1, v1);
        }
        float rinv = 1.0f / std::sqrt(vaddvq_f32(vaddq_f32(acc0, acc1)) * inv_d + 1e-6f);
        float32x4_t vrinv = vdupq_n_f32(rinv);
        float32x4_t vmax0 = vdupq_n_f32(1e-8f);
        float32x4_t vmax1 = vdupq_n_f32(1e-8f);
        for (int i = 0; i < dim; i += 8) {
            float32x4_t x0 = vmulq_f32(vmulq_f32(vld1q_f32(xp + i), vrinv), vld1q_f32(nw + i));
            float32x4_t x1 = vmulq_f32(vmulq_f32(vld1q_f32(xp + i + 4), vrinv), vld1q_f32(nw + i + 4));
            x0 = vaddq_f32(vmulq_f32(x0, vaddq_f32(vone, vld1q_f32(scale + i))), vld1q_f32(shift + i));
            x1 = vaddq_f32(vmulq_f32(x1, vaddq_f32(vone, vld1q_f32(scale + i + 4))), vld1q_f32(shift + i + 4));
            vst1q_f32(tmp + i, x0);
            vst1q_f32(tmp + i + 4, x1);
            vmax0 = vmaxq_f32(vmax0, vabsq_f32(x0));
            vmax1 = vmaxq_f32(vmax1, vabsq_f32(x1));
        }
        float mx = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
        row_sx[r] = mx / 127.0f;
        float32x4_t vinv = vdupq_n_f32(127.0f / mx);
        for (int i = 0; i < dim; i += 8) {
            int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(tmp + i), vinv));
            int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(tmp + i + 4), vinv));
            int8x8_t q8 = vmax_s8(vmin_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1))), v127), vm127);
            vst1_s8(dp + i, q8);
        }
    }
    if (pad_rows > rows) {
        std::memset(dst + static_cast<size_t>(rows) * dim, 0, static_cast<size_t>(pad_rows - rows) * dim);
    }
}

static void moss_situ_quant_half_chunk_i8_row(
    const int8_t* hid, const int8_t* gate,
    const float* hid_wsc, const float* gate_wsc,
    float ms, int8_t* dst, float* sx_out, float* tmp, int cols) {
    const float32x4_t vzero = vdupq_n_f32(0.0f);
    const float32x4_t vone = vdupq_n_f32(1.0f);
    const float32x4_t vc4 = vdupq_n_f32(4.0f);
    const float32x4_t vc25 = vdupq_n_f32(25.0f);
    const float32x4_t vq = vdupq_n_f32(0.25f);
    const float32x4_t vh = vdupq_n_f32(0.04f);
    const int8x8_t v127 = vdup_n_s8(127);
    const int8x8_t vm127 = vdup_n_s8(-127);
    float32x4_t vmax0 = vdupq_n_f32(1e-8f);
    float32x4_t vmax1 = vdupq_n_f32(1e-8f);
    for (int i = 0; i < cols; i += 8) {
        int16x8_t h16 = vmovl_s8(vld1_s8(hid + i));
        int16x8_t g16 = vmovl_s8(vld1_s8(gate + i));
        float32x4_t h0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(h16)));
        float32x4_t h1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(h16)));
        float32x4_t g0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(g16)));
        float32x4_t g1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(g16)));
        h0 = vmulq_f32(h0, vmulq_n_f32(vld1q_f32(hid_wsc + i), ms));
        h1 = vmulq_f32(h1, vmulq_n_f32(vld1q_f32(hid_wsc + i + 4), ms));
        g0 = vmulq_f32(g0, vmulq_n_f32(vld1q_f32(gate_wsc + i), ms));
        g1 = vmulq_f32(g1, vmulq_n_f32(vld1q_f32(gate_wsc + i + 4), ms));
        h0 = vcvt_f32_f16(vcvt_f16_f32(h0));
        h1 = vcvt_f32_f16(vcvt_f16_f32(h1));
        g0 = vcvt_f32_f16(vcvt_f16_f32(g0));
        g1 = vcvt_f32_f16(vcvt_f16_f32(g1));
        float32x4_t e0 = fast_exp_neg_neon(vnegq_f32(vabsq_f32(g0)));
        float32x4_t sig0 = vdivq_f32(vbslq_f32(vcgeq_f32(g0, vzero), vone, e0), vaddq_f32(vone, e0));
        float32x4_t out0 = vmulq_f32(vmulq_f32(vmulq_f32(vc4, fast_tanh_neon(vmulq_f32(g0, vq))), sig0), vmulq_f32(vc25, fast_tanh_neon(vmulq_f32(h0, vh))));
        float32x4_t e1 = fast_exp_neg_neon(vnegq_f32(vabsq_f32(g1)));
        float32x4_t sig1 = vdivq_f32(vbslq_f32(vcgeq_f32(g1, vzero), vone, e1), vaddq_f32(vone, e1));
        float32x4_t out1 = vmulq_f32(vmulq_f32(vmulq_f32(vc4, fast_tanh_neon(vmulq_f32(g1, vq))), sig1), vmulq_f32(vc25, fast_tanh_neon(vmulq_f32(h1, vh))));
        vst1q_f32(tmp + i, out0);
        vst1q_f32(tmp + i + 4, out1);
        vmax0 = vmaxq_f32(vmax0, vabsq_f32(out0));
        vmax1 = vmaxq_f32(vmax1, vabsq_f32(out1));
    }
    float mx = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
    sx_out[0] = mx / 127.0f;
    float32x4_t vinv = vdupq_n_f32(127.0f / mx);
    for (int i = 0; i < cols; i += 8) {
        int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(tmp + i), vinv));
        int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(tmp + i + 4), vinv));
        int8x8_t q8 = vmax_s8(vmin_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1))), v127), vm127);
        vst1_s8(dst + i, q8);
    }
}

static void dequant_i8_to_fp16_neon(
    const int8_t* src, const float* w_sc, const float* row_sx, __fp16* dst,
    int rows, int cols, int dst_stride, int dst_col_off,
    float out_mul, int64_t* clip_cnt, int64_t* tot_cnt) {
    int64_t clips = 0;
    const uint8x8_t v126 = vdup_n_u8(126);
    for (int m = 0; m < rows; ++m) {
        const int8_t* sp = src + static_cast<size_t>(m) * cols;
        __fp16* dp = dst + static_cast<size_t>(m) * dst_stride + dst_col_off;
        float ms = out_mul * row_sx[m];
        for (int n = 0; n + 8 <= cols; n += 8) {
            int8x8_t q8 = vld1_s8(sp + n);
            if (clip_cnt) {
                uint8x8_t hi = vcge_u8(vreinterpret_u8_s8(vqabs_s8(q8)), v126);
                if (vget_lane_u64(vreinterpret_u64_u8(hi), 0) != 0) {
                    clips += vaddlv_u8(vshr_n_u8(hi, 7));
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

static void prepare_qk_head_i8(
    const __fp16* src, const float* norm_w, const float* rope,
    int8_t* dst_hsd, float* sc_hs, int S, int H, int D, int s0, int s1) {
    const float inv_d = 1.0f / static_cast<float>(D);
    const int half = D / 2;
    const int8x8_t v127 = vdup_n_s8(127);
    const int8x8_t vm127 = vdup_n_s8(-127);
    alignas(16) float tmp[128];
    for (int s = s0; s < s1; ++s) {
        const float* sinp = rope + static_cast<size_t>(s) * D;
        const float* cosp = sinp + half;
        for (int h = 0; h < H; ++h) {
            const __fp16* sp = src + (static_cast<size_t>(s) * H + h) * D;
            float32x4_t vsum0 = vdupq_n_f32(0.0f);
            float32x4_t vsum1 = vdupq_n_f32(0.0f);
            for (int d = 0; d < D; d += 8) {
                float16x8_t v = vld1q_f16(sp + d);
                float32x4_t f0 = vcvt_f32_f16(vget_low_f16(v));
                float32x4_t f1 = vcvt_f32_f16(vget_high_f16(v));
                vst1q_f32(tmp + d, f0);
                vst1q_f32(tmp + d + 4, f1);
                vsum0 = vmlaq_f32(vsum0, f0, f0);
                vsum1 = vmlaq_f32(vsum1, f1, f1);
            }
            float rinv = 1.0f / std::sqrt(vaddvq_f32(vaddq_f32(vsum0, vsum1)) * inv_d + 1e-6f);
            float32x4_t vrinv = vdupq_n_f32(rinv);
            float32x4_t vmax0 = vdupq_n_f32(1e-8f);
            float32x4_t vmax1 = vdupq_n_f32(1e-8f);
            for (int d = 0; d < half; d += 4) {
                float32x4_t a = vmulq_f32(vmulq_f32(vld1q_f32(tmp + d), vrinv), vld1q_f32(norm_w + d));
                float32x4_t b = vmulq_f32(vmulq_f32(vld1q_f32(tmp + d + half), vrinv), vld1q_f32(norm_w + d + half));
                float32x4_t c = vld1q_f32(cosp + d);
                float32x4_t sn = vld1q_f32(sinp + d);
                float32x4_t r0 = vmlsq_f32(vmulq_f32(a, c), b, sn);
                float32x4_t r1 = vmlaq_f32(vmulq_f32(b, c), a, sn);
                vst1q_f32(tmp + d, r0);
                vst1q_f32(tmp + d + half, r1);
                vmax0 = vmaxq_f32(vmax0, vabsq_f32(r0));
                vmax1 = vmaxq_f32(vmax1, vabsq_f32(r1));
            }
            float mx = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
            sc_hs[static_cast<size_t>(h) * S + s] = mx / 127.0f;
            float32x4_t vinv = vdupq_n_f32(127.0f / mx);
            int8_t* dp = dst_hsd + (static_cast<size_t>(h) * S + s) * D;
            for (int d = 0; d < D; d += 8) {
                int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(tmp + d), vinv));
                int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(tmp + d + 4), vinv));
                int8x8_t q8 = vmax_s8(vmin_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1))), v127), vm127);
                vst1_s8(dp + d, q8);
            }
        }
    }
}

static inline void transpose_8x8_u8_neon(const uint8_t blk[8][128], int d_off, uint8_t* tbase, int kt, int kb) {
    uint8x8_t r0 = vld1_u8(blk[0] + d_off);
    uint8x8_t r1 = vld1_u8(blk[1] + d_off);
    uint8x8_t r2 = vld1_u8(blk[2] + d_off);
    uint8x8_t r3 = vld1_u8(blk[3] + d_off);
    uint8x8_t r4 = vld1_u8(blk[4] + d_off);
    uint8x8_t r5 = vld1_u8(blk[5] + d_off);
    uint8x8_t r6 = vld1_u8(blk[6] + d_off);
    uint8x8_t r7 = vld1_u8(blk[7] + d_off);

    uint8x8_t a0 = vtrn1_u8(r0, r1);
    uint8x8_t a1 = vtrn2_u8(r0, r1);
    uint8x8_t a2 = vtrn1_u8(r2, r3);
    uint8x8_t a3 = vtrn2_u8(r2, r3);
    uint8x8_t a4 = vtrn1_u8(r4, r5);
    uint8x8_t a5 = vtrn2_u8(r4, r5);
    uint8x8_t a6 = vtrn1_u8(r6, r7);
    uint8x8_t a7 = vtrn2_u8(r6, r7);

    uint16x4_t b0 = vtrn1_u16(vreinterpret_u16_u8(a0), vreinterpret_u16_u8(a2));
    uint16x4_t b1 = vtrn1_u16(vreinterpret_u16_u8(a1), vreinterpret_u16_u8(a3));
    uint16x4_t b2 = vtrn2_u16(vreinterpret_u16_u8(a0), vreinterpret_u16_u8(a2));
    uint16x4_t b3 = vtrn2_u16(vreinterpret_u16_u8(a1), vreinterpret_u16_u8(a3));
    uint16x4_t b4 = vtrn1_u16(vreinterpret_u16_u8(a4), vreinterpret_u16_u8(a6));
    uint16x4_t b5 = vtrn1_u16(vreinterpret_u16_u8(a5), vreinterpret_u16_u8(a7));
    uint16x4_t b6 = vtrn2_u16(vreinterpret_u16_u8(a4), vreinterpret_u16_u8(a6));
    uint16x4_t b7 = vtrn2_u16(vreinterpret_u16_u8(a5), vreinterpret_u16_u8(a7));

    uint32x2_t c0 = vtrn1_u32(vreinterpret_u32_u16(b0), vreinterpret_u32_u16(b4));
    uint32x2_t c1 = vtrn1_u32(vreinterpret_u32_u16(b1), vreinterpret_u32_u16(b5));
    uint32x2_t c2 = vtrn1_u32(vreinterpret_u32_u16(b2), vreinterpret_u32_u16(b6));
    uint32x2_t c3 = vtrn1_u32(vreinterpret_u32_u16(b3), vreinterpret_u32_u16(b7));
    uint32x2_t c4 = vtrn2_u32(vreinterpret_u32_u16(b0), vreinterpret_u32_u16(b4));
    uint32x2_t c5 = vtrn2_u32(vreinterpret_u32_u16(b1), vreinterpret_u32_u16(b5));
    uint32x2_t c6 = vtrn2_u32(vreinterpret_u32_u16(b2), vreinterpret_u32_u16(b6));
    uint32x2_t c7 = vtrn2_u32(vreinterpret_u32_u16(b3), vreinterpret_u32_u16(b7));

    vst1_u8(tbase + static_cast<size_t>(d_off + 0) * kt + kb, vreinterpret_u8_u32(c0));
    vst1_u8(tbase + static_cast<size_t>(d_off + 1) * kt + kb, vreinterpret_u8_u32(c1));
    vst1_u8(tbase + static_cast<size_t>(d_off + 2) * kt + kb, vreinterpret_u8_u32(c2));
    vst1_u8(tbase + static_cast<size_t>(d_off + 3) * kt + kb, vreinterpret_u8_u32(c3));
    vst1_u8(tbase + static_cast<size_t>(d_off + 4) * kt + kb, vreinterpret_u8_u32(c4));
    vst1_u8(tbase + static_cast<size_t>(d_off + 5) * kt + kb, vreinterpret_u8_u32(c5));
    vst1_u8(tbase + static_cast<size_t>(d_off + 6) * kt + kb, vreinterpret_u8_u32(c6));
    vst1_u8(tbase + static_cast<size_t>(d_off + 7) * kt + kb, vreinterpret_u8_u32(c7));
}

static void prepare_v_single_tile_u8(
    const __fp16* src, size_t row_stride, int h,
    int k0, int len, int kt,
    uint8_t* tbase, float* v_sc_out) {
    const int HD = 128;
    float32x4_t vmax[32];
    for (int i = 0; i < 32; ++i) vmax[i] = vdupq_n_f32(1e-8f);
    for (int s = 0; s < len; ++s) {
        const __fp16* sp = src + static_cast<size_t>(k0 + s) * row_stride + static_cast<size_t>(h) * HD;
        for (int d = 0; d < HD; d += 8) {
            float16x8_t v = vld1q_f16(sp + d);
            vmax[d >> 2] = vmaxq_f32(vmax[d >> 2], vabsq_f32(vcvt_f32_f16(vget_low_f16(v))));
            vmax[(d >> 2) + 1] = vmaxq_f32(vmax[(d >> 2) + 1], vabsq_f32(vcvt_f32_f16(vget_high_f16(v))));
        }
    }
    alignas(16) float inv_arr[128];
    for (int i = 0; i < 32; ++i) {
        float tmp[4];
        vst1q_f32(tmp, vmax[i]);
        for (int j = 0; j < 4; ++j) {
            int d = i * 4 + j;
            v_sc_out[d] = tmp[j] / 127.0f;
            inv_arr[d] = 127.0f / tmp[j];
        }
    }
    alignas(16) uint8_t blk[8][128];
    const int16x8_t v128 = vdupq_n_s16(128);
    const int16x8_t v127 = vdupq_n_s16(127);
    const int16x8_t vm127 = vdupq_n_s16(-127);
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
        if (blen == 8) {
            for (int d = 0; d < HD; d += 8) {
                transpose_8x8_u8_neon(blk, d, tbase, kt, kb);
            }
        } else {
            for (int d = 0; d < HD; ++d) {
                uint8_t* dp = tbase + static_cast<size_t>(d) * kt + kb;
                for (int r = 0; r < blen; ++r) {
                    dp[r] = blk[r][d];
                }
            }
        }
    }
    if (len < kt) {
        for (int d = 0; d < HD; ++d) {
            std::memset(tbase + static_cast<size_t>(d) * kt + len, 128, static_cast<size_t>(kt - len));
        }
    }
}

static void prepare_v_tiled_u8(
    const __fp16* src,
    uint8_t* dst_img, float* v_sc_img,
    uint8_t* dst_txt, float* v_sc_txt,
    int hw, int valid_text, int H, int D,
    int kt_img, int n_img_tiles, int kt_txt,
    int h0, int h1) {
    const int HD = 128;
    const size_t row_stride = static_cast<size_t>(H) * D;
    for (int h = h0; h < h1; ++h) {
        for (int t = 0; t < n_img_tiles; ++t) {
            int k0 = t * kt_img;
            int len = std::min(kt_img, hw - k0);
            uint8_t* tbase = dst_img + (static_cast<size_t>(h) * n_img_tiles + t) * HD * kt_img;
            float* vsc = v_sc_img + (static_cast<size_t>(h) * n_img_tiles + t) * HD;
            prepare_v_single_tile_u8(src, row_stride, h, k0, len, kt_img, tbase, vsc);
        }
        if (valid_text > 0 && kt_txt > 0) {
            uint8_t* tbase = dst_txt + static_cast<size_t>(h) * HD * kt_txt;
            float* vsc = v_sc_txt + static_cast<size_t>(h) * HD;
            prepare_v_single_tile_u8(src, row_stride, h, hw, valid_text, kt_txt, tbase, vsc);
        }
    }
}

static void softmax_tile_to_u8(
    const int8_t* sp, const float* kp, float qs,
    __fp16* tmp_f16, uint8_t* pp, int len, int kt,
    float& lm, float& lt_q, float& rsc,
    int64_t* qkt_clip_cnt) {
    float32x4_t vmx0 = vdupq_n_f32(-1e30f);
    float32x4_t vmx1 = vdupq_n_f32(-1e30f);
    int k = 0;
    if (qkt_clip_cnt) {
        const uint8x16_t v126 = vdupq_n_u8(126);
        int64_t local_clips = 0;
        for (; k + 16 <= len; k += 16) {
            int8x16_t s16 = vld1q_s8(sp + k);
            uint8x16_t hi = vcgeq_u8(vreinterpretq_u8_s8(vqabsq_s8(s16)), v126);
            if (vmaxvq_u8(hi) != 0) {
                local_clips += vaddlvq_u8(vshrq_n_u8(hi, 7));
            }
            int16x8_t lo16 = vmovl_s8(vget_low_s8(s16));
            int16x8_t hi16 = vmovl_s8(vget_high_s8(s16));
            float32x4_t f0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))), vld1q_f32(kp + k));
            float32x4_t f1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))), vld1q_f32(kp + k + 4));
            float32x4_t f2 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))), vld1q_f32(kp + k + 8));
            float32x4_t f3 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))), vld1q_f32(kp + k + 12));
            vmx0 = vmaxq_f32(vmx0, vmaxq_f32(f0, f1));
            vmx1 = vmaxq_f32(vmx1, vmaxq_f32(f2, f3));
        }
        *qkt_clip_cnt += local_clips;
    } else {
        for (; k + 16 <= len; k += 16) {
            int8x16_t s16 = vld1q_s8(sp + k);
            int16x8_t lo16 = vmovl_s8(vget_low_s8(s16));
            int16x8_t hi16 = vmovl_s8(vget_high_s8(s16));
            float32x4_t f0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))), vld1q_f32(kp + k));
            float32x4_t f1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))), vld1q_f32(kp + k + 4));
            float32x4_t f2 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))), vld1q_f32(kp + k + 8));
            float32x4_t f3 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))), vld1q_f32(kp + k + 12));
            vmx0 = vmaxq_f32(vmx0, vmaxq_f32(f0, f1));
            vmx1 = vmaxq_f32(vmx1, vmaxq_f32(f2, f3));
        }
    }
    float mx_raw = vmaxvq_f32(vmaxq_f32(vmx0, vmx1));
    int64_t tail_clips = 0;
    for (; k < len; ++k) {
        if (qkt_clip_cnt && std::abs(static_cast<int>(sp[k])) >= 126) ++tail_clips;
        float v = static_cast<float>(sp[k]) * kp[k];
        if (v > mx_raw) mx_raw = v;
    }
    if (qkt_clip_cnt) *qkt_clip_cnt += tail_clips;
    lm = mx_raw * qs;

    const float32x4_t vmxr = vdupq_n_f32(mx_raw);
    const float32x4_t vqs = vdupq_n_f32(qs);
    const float32x4_t vzero_f = vdupq_n_f32(0.0f);
    const float32x4_t vmin16 = vdupq_n_f32(-16.0f);
    float32x4_t vsum0 = vdupq_n_f32(0.0f);
    float32x4_t vsum1 = vdupq_n_f32(0.0f);
    k = 0;
    for (; k + 16 <= len; k += 16) {
        int8x16_t s16 = vld1q_s8(sp + k);
        int16x8_t lo16 = vmovl_s8(vget_low_s8(s16));
        int16x8_t hi16 = vmovl_s8(vget_high_s8(s16));
        float32x4_t r0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))), vld1q_f32(kp + k));
        float32x4_t r1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))), vld1q_f32(kp + k + 4));
        float32x4_t r2 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))), vld1q_f32(kp + k + 8));
        float32x4_t r3 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))), vld1q_f32(kp + k + 12));
        float32x4_t d0 = vmulq_f32(vsubq_f32(r0, vmxr), vqs);
        float32x4_t d1 = vmulq_f32(vsubq_f32(r1, vmxr), vqs);
        float32x4_t d2 = vmulq_f32(vsubq_f32(r2, vmxr), vqs);
        float32x4_t d3 = vmulq_f32(vsubq_f32(r3, vmxr), vqs);
        float32x4_t e0 = vbslq_f32(vcgeq_f32(d0, vmin16), fast_exp_neg_neon(d0), vzero_f);
        float32x4_t e1 = vbslq_f32(vcgeq_f32(d1, vmin16), fast_exp_neg_neon(d1), vzero_f);
        float32x4_t e2 = vbslq_f32(vcgeq_f32(d2, vmin16), fast_exp_neg_neon(d2), vzero_f);
        float32x4_t e3 = vbslq_f32(vcgeq_f32(d3, vmin16), fast_exp_neg_neon(d3), vzero_f);
        vsum0 = vaddq_f32(vsum0, e0);
        vsum1 = vaddq_f32(vsum1, e1);
        vsum0 = vaddq_f32(vsum0, e2);
        vsum1 = vaddq_f32(vsum1, e3);
        vst1q_f16(tmp_f16 + k, vcombine_f16(vcvt_f16_f32(e0), vcvt_f16_f32(e1)));
        vst1q_f16(tmp_f16 + k + 8, vcombine_f16(vcvt_f16_f32(e2), vcvt_f16_f32(e3)));
    }
    for (; k + 8 <= len; k += 8) {
        int16x8_t q16 = vmovl_s8(vld1_s8(sp + k));
        float32x4_t r0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16))), vld1q_f32(kp + k));
        float32x4_t r1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16))), vld1q_f32(kp + k + 4));
        float32x4_t d0 = vmulq_f32(vsubq_f32(r0, vmxr), vqs);
        float32x4_t d1 = vmulq_f32(vsubq_f32(r1, vmxr), vqs);
        float32x4_t e0 = vbslq_f32(vcgeq_f32(d0, vmin16), fast_exp_neg_neon(d0), vzero_f);
        float32x4_t e1 = vbslq_f32(vcgeq_f32(d1, vmin16), fast_exp_neg_neon(d1), vzero_f);
        vsum0 = vaddq_f32(vsum0, e0);
        vsum1 = vaddq_f32(vsum1, e1);
        vst1q_f16(tmp_f16 + k, vcombine_f16(vcvt_f16_f32(e0), vcvt_f16_f32(e1)));
    }
    float s = vaddvq_f32(vaddq_f32(vsum0, vsum1));
    for (; k < len; ++k) {
        float d = (static_cast<float>(sp[k]) * kp[k] - mx_raw) * qs;
        float e = (d < -16.0f) ? 0.0f : std::exp(d);
        tmp_f16[k] = static_cast<__fp16>(e);
        s += e;
    }

    rsc = std::max(1.0f, s * 0.25f);
    const float qf = 255.0f / rsc;
    const float32x4_t vqf = vdupq_n_f32(qf);
    k = 0;
    for (; k + 16 <= len; k += 16) {
        float16x8_t h0 = vld1q_f16(tmp_f16 + k);
        float16x8_t h1 = vld1q_f16(tmp_f16 + k + 8);
        uint32x4_t q0 = vcvtnq_u32_f32(vmulq_f32(vcvt_f32_f16(vget_low_f16(h0)), vqf));
        uint32x4_t q1 = vcvtnq_u32_f32(vmulq_f32(vcvt_f32_f16(vget_high_f16(h0)), vqf));
        uint32x4_t q2 = vcvtnq_u32_f32(vmulq_f32(vcvt_f32_f16(vget_low_f16(h1)), vqf));
        uint32x4_t q3 = vcvtnq_u32_f32(vmulq_f32(vcvt_f32_f16(vget_high_f16(h1)), vqf));
        uint8x8_t p0 = vqmovn_u16(vcombine_u16(vqmovn_u32(q0), vqmovn_u32(q1)));
        uint8x8_t p1 = vqmovn_u16(vcombine_u16(vqmovn_u32(q2), vqmovn_u32(q3)));
        vst1q_u8(pp + k, vcombine_u8(p0, p1));
    }
    for (; k + 8 <= len; k += 8) {
        float16x8_t h = vld1q_f16(tmp_f16 + k);
        uint32x4_t q0 = vcvtnq_u32_f32(vmaxq_f32(vmulq_f32(vcvt_f32_f16(vget_low_f16(h)), vqf), vzero_f));
        uint32x4_t q1 = vcvtnq_u32_f32(vmaxq_f32(vmulq_f32(vcvt_f32_f16(vget_high_f16(h)), vqf), vzero_f));
        vst1_u8(pp + k, vqmovn_u16(vcombine_u16(vqmovn_u32(q0), vqmovn_u32(q1))));
    }
    for (; k < len; ++k) {
        float v = static_cast<float>(tmp_f16[k]) * qf;
        int q = static_cast<int>(std::lrintf(v));
        if (q > 255) q = 255;
        if (q < 0) q = 0;
        pp[k] = static_cast<uint8_t>(q);
    }
    if (len < kt) {
        std::memset(pp + len, 0, static_cast<size_t>(kt - len));
    }
    lt_q = s;
}

static void softmax_tile_to_u8_f16(
    const int8_t* sp, const __fp16* kph, float qs,
    __fp16* tmp_f16, uint8_t* pp, int len, int kt,
    float& lm, float& lt_q, float& rsc,
    int64_t* qkt_clip_cnt) {
    float16x8_t vmx0 = vdupq_n_f16(static_cast<__fp16>(-65000.0f));
    float16x8_t vmx1 = vdupq_n_f16(static_cast<__fp16>(-65000.0f));
    int k = 0;
    if (qkt_clip_cnt) {
        const uint8x16_t v126 = vdupq_n_u8(126);
        int64_t local_clips = 0;
        for (; k + 16 <= len; k += 16) {
            int8x16_t s16 = vld1q_s8(sp + k);
            uint8x16_t hi = vcgeq_u8(vreinterpretq_u8_s8(vqabsq_s8(s16)), v126);
            if (vmaxvq_u8(hi) != 0) {
                local_clips += vaddlvq_u8(vshrq_n_u8(hi, 7));
            }
            float16x8_t f0 = vmulq_f16(vcvtq_f16_s16(vmovl_s8(vget_low_s8(s16))), vld1q_f16(kph + k));
            float16x8_t f1 = vmulq_f16(vcvtq_f16_s16(vmovl_s8(vget_high_s8(s16))), vld1q_f16(kph + k + 8));
            vst1q_f16(tmp_f16 + k, f0);
            vst1q_f16(tmp_f16 + k + 8, f1);
            vmx0 = vmaxq_f16(vmx0, f0);
            vmx1 = vmaxq_f16(vmx1, f1);
        }
        *qkt_clip_cnt += local_clips;
    } else {
        for (; k + 16 <= len; k += 16) {
            int8x16_t s16 = vld1q_s8(sp + k);
            float16x8_t f0 = vmulq_f16(vcvtq_f16_s16(vmovl_s8(vget_low_s8(s16))), vld1q_f16(kph + k));
            float16x8_t f1 = vmulq_f16(vcvtq_f16_s16(vmovl_s8(vget_high_s8(s16))), vld1q_f16(kph + k + 8));
            vst1q_f16(tmp_f16 + k, f0);
            vst1q_f16(tmp_f16 + k + 8, f1);
            vmx0 = vmaxq_f16(vmx0, f0);
            vmx1 = vmaxq_f16(vmx1, f1);
        }
    }
    float mx_raw = static_cast<float>(vmaxvq_f16(vmaxq_f16(vmx0, vmx1)));
    int64_t tail_clips = 0;
    for (; k < len; ++k) {
        if (qkt_clip_cnt && std::abs(static_cast<int>(sp[k])) >= 126) ++tail_clips;
        __fp16 v = static_cast<__fp16>(static_cast<float>(sp[k]) * static_cast<float>(kph[k]));
        tmp_f16[k] = v;
        if (static_cast<float>(v) > mx_raw) mx_raw = static_cast<float>(v);
    }
    if (qkt_clip_cnt) *qkt_clip_cnt += tail_clips;
    lm = mx_raw * qs;

    const float16x8_t vmxr = vdupq_n_f16(static_cast<__fp16>(mx_raw));
    const float16x8_t vqs = vdupq_n_f16(static_cast<__fp16>(qs));
    const float16x8_t vzero_h = vdupq_n_f16(static_cast<__fp16>(0.0f));
    const float16x8_t vmin_exp = vdupq_n_f16(static_cast<__fp16>(-9.7f));
    float32x4_t vsum0 = vdupq_n_f32(0.0f);
    float32x4_t vsum1 = vdupq_n_f32(0.0f);
    k = 0;
    for (; k + 16 <= len; k += 16) {
        float16x8_t d0 = vmulq_f16(vsubq_f16(vld1q_f16(tmp_f16 + k), vmxr), vqs);
        float16x8_t d1 = vmulq_f16(vsubq_f16(vld1q_f16(tmp_f16 + k + 8), vmxr), vqs);
        float16x8_t e0 = vbslq_f16(vcgeq_f16(d0, vmin_exp), fast_exp_neg_f16_neon(d0), vzero_h);
        float16x8_t e1 = vbslq_f16(vcgeq_f16(d1, vmin_exp), fast_exp_neg_f16_neon(d1), vzero_h);
        vst1q_f16(tmp_f16 + k, e0);
        vst1q_f16(tmp_f16 + k + 8, e1);
        float16x8_t es = vaddq_f16(e0, e1);
        vsum0 = vaddq_f32(vsum0, vcvt_f32_f16(vget_low_f16(es)));
        vsum1 = vaddq_f32(vsum1, vcvt_f32_f16(vget_high_f16(es)));
    }
    float s = vaddvq_f32(vaddq_f32(vsum0, vsum1));
    for (; k < len; ++k) {
        float d = (static_cast<float>(tmp_f16[k]) - mx_raw) * qs;
        float e = (d < -9.7f) ? 0.0f : std::exp(d);
        tmp_f16[k] = static_cast<__fp16>(e);
        s += e;
    }

    rsc = std::max(1.0f, s * 0.25f);
    const float qf = 255.0f / rsc;
    const float16x8_t vqf = vdupq_n_f16(static_cast<__fp16>(qf));
    k = 0;
    for (; k + 16 <= len; k += 16) {
        float16x8_t h0 = vld1q_f16(tmp_f16 + k);
        float16x8_t h1 = vld1q_f16(tmp_f16 + k + 8);
        uint16x8_t q0 = vcvtnq_u16_f16(vmulq_f16(h0, vqf));
        uint16x8_t q1 = vcvtnq_u16_f16(vmulq_f16(h1, vqf));
        vst1q_u8(pp + k, vcombine_u8(vqmovn_u16(q0), vqmovn_u16(q1)));
    }
    for (; k < len; ++k) {
        float v = static_cast<float>(tmp_f16[k]) * qf;
        int q = static_cast<int>(std::lrintf(v));
        if (q > 255) q = 255;
        if (q < 0) q = 0;
        pp[k] = static_cast<uint8_t>(q);
    }
    if (len < kt) {
        std::memset(pp + len, 0, static_cast<size_t>(kt - len));
    }
    lt_q = s;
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
    std::vector<__fp16> tile_tmp;
    std::vector<float> o_acc;
};

struct PassWorkspace {
    std::vector<int8_t> y_q_img;
    std::vector<float> y_sx_img;
    std::vector<int8_t> dn_q_img[2];
    std::vector<float> dn_sx_img[2];
    std::vector<__fp16> q_fp16;
    std::vector<__fp16> k_fp16;
    std::vector<__fp16> v_fp16;
    std::vector<__fp16> attn_fp16;
    std::vector<int8_t> q_i8;
    std::vector<int8_t> k_i8;
    std::vector<float> q_sc;
    std::vector<float> k_sc;
    std::vector<uint8_t> v_u8_img;
    std::vector<float> v_sc_img;
    std::vector<uint8_t> v_u8_txt;
    std::vector<float> v_sc_txt;
    AttnSlotState attn_slots[kAttnLanes];
};

struct W8Mapping {
    int fd = -1;
    void* ptr = nullptr;
    size_t size = 0;
    bool is_v2 = false;
    uint32_t num_layers = 0;
    uint32_t dim = 0;
    uint32_t ffn_dim = 0;
    uint32_t heads = 0;
    uint32_t head_dim = 0;
    uint64_t header_bytes = 0;
    uint64_t layer_stride = 0;
    uint64_t rel_offsets[10] = {};
    unsigned long long file_ino = 0;
    long long file_size = 0;
    long long mt_sec = 0;
    long mt_nsec = 0;

    W8Mapping() = default;
    W8Mapping(const W8Mapping&) = delete;
    W8Mapping& operator=(const W8Mapping&) = delete;
    ~W8Mapping() { reset(); }

    void reset() {
        if (ptr && ptr != MAP_FAILED) ::munmap(ptr, size);
        ptr = nullptr;
        size = 0;
        if (fd >= 0) ::close(fd);
        fd = -1;
    }
};

struct FastDitCtx {
    std::mutex run_mu;
    int fd = -1;
    void* map_ptr = nullptr;
    size_t map_size = 0;
    uint32_t num_layers = 42;
    uint32_t dim = 3072;
    uint32_t ffn_dim = 8192;
    uint32_t heads = 24;
    uint32_t head_dim = 128;
    uint64_t header_bytes = 4096;
    uint64_t layer_stride = 0;
    uint64_t rel_offsets[10] = {};
    bool is_v2 = false;
    ANeuralNetworksDevice* dev = nullptr;

    unsigned long long file_ino = 0;
    long long file_size = 0;
    long long mt_sec = 0;
    long mt_nsec = 0;

    static constexpr int kThreads = 12;
    static constexpr int kNpuAttnThreads = 4;
    static constexpr int kCpuAttnThreads = 4;
    static constexpr int kLinThreads = 4;
    uint32_t cur_m_img = 0;
    uint32_t cur_mq = 0;
    uint32_t cur_kt_img = 0;
    uint32_t cur_kt_txt = 0;
    bool evict_layers = false;
    ThreadPool pool;
    PassWorkspace ws;

    FcDoubleSlot fc_3k[kLinThreads];
    FcDoubleSlot fc_up4k[kLinThreads];
    FcDoubleSlot fc_dn4k[kLinThreads];
    ShmBuf w_qkv[2][3];
    ShmBuf w_o[2];
    ShmBuf w_up[2][4];
    ShmBuf w_dn[2][2];
    AttnWorker attn_w[kAttnLanes];

    LayerView layer(uint32_t li) const {
        const uint64_t l_off = header_bytes + static_cast<uint64_t>(li) * layer_stride;
        const uint8_t* base = static_cast<const uint8_t*>(map_ptr) + l_off;
        LayerView v{};
        v.layer_file_off = l_off;
        if (is_v2) {
            size_t pos = 0;
            v.norm1 = reinterpret_cast<const float*>(base + pos); pos += sizeof(float) * dim;
            v.norm2 = reinterpret_cast<const float*>(base + pos); pos += sizeof(float) * dim;
            v.q_norm = reinterpret_cast<const float*>(base + pos); pos += sizeof(float) * head_dim;
            v.k_norm = reinterpret_cast<const float*>(base + pos); pos += sizeof(float) * head_dim;
            v.q_sc = reinterpret_cast<const float*>(base + pos); pos += sizeof(float) * dim;
            v.k_sc = reinterpret_cast<const float*>(base + pos); pos += sizeof(float) * dim;
            v.v_sc = reinterpret_cast<const float*>(base + pos); pos += sizeof(float) * dim;
            v.o_sc = reinterpret_cast<const float*>(base + pos); pos += sizeof(float) * dim;
            v.up_sc = reinterpret_cast<const float*>(base + pos); pos += sizeof(float) * (2 * ffn_dim);
            v.dn_sc = reinterpret_cast<const float*>(base + pos);
            v.rel_q_w = rel_offsets[0];
            v.rel_k_w = rel_offsets[1];
            v.rel_v_w = rel_offsets[2];
            v.rel_o_w = rel_offsets[3];
            v.rel_up_w = rel_offsets[4];
            v.rel_dn_w0 = rel_offsets[5];
            v.rel_dn_w1 = rel_offsets[6];
            v.q_w = reinterpret_cast<const int8_t*>(base + v.rel_q_w);
            v.k_w = reinterpret_cast<const int8_t*>(base + v.rel_k_w);
            v.v_w = reinterpret_cast<const int8_t*>(base + v.rel_v_w);
            v.o_w = reinterpret_cast<const int8_t*>(base + v.rel_o_w);
            v.up_w = reinterpret_cast<const int8_t*>(base + v.rel_up_w);
            v.dn_w0 = reinterpret_cast<const int8_t*>(base + v.rel_dn_w0);
            v.dn_w1 = reinterpret_cast<const int8_t*>(base + v.rel_dn_w1);
        } else {
            size_t pos = 0;
            v.norm1 = reinterpret_cast<const float*>(base + pos); pos += sizeof(float) * dim;
            v.norm2 = reinterpret_cast<const float*>(base + pos); pos += sizeof(float) * dim;
            v.q_norm = reinterpret_cast<const float*>(base + pos); pos += sizeof(float) * head_dim;
            v.k_norm = reinterpret_cast<const float*>(base + pos); pos += sizeof(float) * head_dim;
            v.q_sc = reinterpret_cast<const float*>(base + pos); pos += sizeof(float) * dim;
            v.rel_q_w = pos;
            v.q_w = reinterpret_cast<const int8_t*>(base + pos); pos += static_cast<size_t>(dim) * dim;
            v.k_sc = reinterpret_cast<const float*>(base + pos); pos += sizeof(float) * dim;
            v.rel_k_w = pos;
            v.k_w = reinterpret_cast<const int8_t*>(base + pos); pos += static_cast<size_t>(dim) * dim;
            v.v_sc = reinterpret_cast<const float*>(base + pos); pos += sizeof(float) * dim;
            v.rel_v_w = pos;
            v.v_w = reinterpret_cast<const int8_t*>(base + pos); pos += static_cast<size_t>(dim) * dim;
            v.o_sc = reinterpret_cast<const float*>(base + pos); pos += sizeof(float) * dim;
            v.rel_o_w = pos;
            v.o_w = reinterpret_cast<const int8_t*>(base + pos); pos += static_cast<size_t>(dim) * dim;
            v.up_sc = reinterpret_cast<const float*>(base + pos); pos += sizeof(float) * (2 * ffn_dim);
            v.rel_up_w = pos;
            v.up_w = reinterpret_cast<const int8_t*>(base + pos); pos += static_cast<size_t>(2 * ffn_dim) * dim;
            v.dn_sc = reinterpret_cast<const float*>(base + pos); pos += sizeof(float) * dim;
            v.rel_dn_w0 = pos;
            v.dn_w0 = reinterpret_cast<const int8_t*>(base + pos); pos += static_cast<size_t>(dim) * (ffn_dim / 2);
            v.rel_dn_w1 = pos;
            v.dn_w1 = reinterpret_cast<const int8_t*>(base + pos);
        }
        return v;
    }

    bool ensure_shared_w_bufs() {
        for (int b = 0; b < 2; ++b) {
            for (int i = 0; i < 3; ++i) {
                if (!w_qkv[b][i].ptr && !w_qkv[b][i].init("swq", static_cast<size_t>(3072) * 3072)) return false;
            }
            if (!w_o[b].ptr && !w_o[b].init("swo", static_cast<size_t>(3072) * 3072)) return false;
            for (int i = 0; i < 4; ++i) {
                if (!w_up[b][i].ptr && !w_up[b][i].init("swu", static_cast<size_t>(4096) * 3072)) return false;
            }
            for (int i = 0; i < 2; ++i) {
                if (!w_dn[b][i].ptr && !w_dn[b][i].init("swd", static_cast<size_t>(3072) * 4096)) return false;
            }
        }
        return true;
    }

    bool ensure_pools(uint32_t m_img, uint32_t mq, uint32_t kt_img, uint32_t kt_txt, std::string& err) {
        if (!ensure_shared_w_bufs()) {
            err = "NNAPI shared weight shm init failed";
            return false;
        }
        if (cur_m_img != m_img) {
            for (int t = 0; t < kLinThreads; ++t) {
                fc_3k[t].release();
                fc_up4k[t].release();
                fc_dn4k[t].release();
            }
            const FcSpec sp3k = linear_spec(m_img, 3072, 3072, 32.0f);
            const FcSpec spup = linear_spec(m_img, 4096, 3072, 20.0f);
            const FcSpec spdn = linear_spec(m_img, 3072, 4096, 12.0f);
            for (int t = 0; t < kLinThreads; ++t) {
                if (!fc_3k[t].init(dev, sp3k)
                    || !fc_up4k[t].init(dev, spup)
                    || !fc_dn4k[t].init(dev, spdn)) {
                    err = "NNAPI linear pool init failed";
                    return false;
                }
            }
            cur_m_img = m_img;
        }
        if (cur_mq != mq || cur_kt_img != kt_img || cur_kt_txt != kt_txt || attn_w[0].qkt_exec == nullptr) {
            for (int t = 0; t < kAttnLanes; ++t) {
                attn_w[t].release();
            }
            const FcSpec qkt_s = qkt_spec(mq, kt_img, 128);
            const FcSpec pv_s = pv_spec(mq, 128, kt_img);
            FcSpec qkt_txt_s = qkt_s;
            FcSpec pv_txt_s = pv_s;
            if (kt_txt > 0) {
                qkt_txt_s = qkt_spec(mq, kt_txt, 128);
                pv_txt_s = pv_spec(mq, 128, kt_txt);
            }
            for (int t = 0; t < kAttnLanes; ++t) {
                if (!attn_w[t].init(dev, qkt_s, pv_s, qkt_txt_s, pv_txt_s, mq, kt_img, kt_txt)) {
                    err = "NNAPI attention pool init failed";
                    return false;
                }
            }
            cur_mq = mq;
            cur_kt_img = kt_img;
            cur_kt_txt = kt_txt;
        }
        return true;
    }

    void release_w8() {
        if (map_ptr && map_ptr != MAP_FAILED) ::munmap(map_ptr, map_size);
        map_ptr = nullptr;
        map_size = 0;
        if (fd >= 0) ::close(fd);
        fd = -1;
        file_ino = 0;
        file_size = 0;
        mt_sec = 0;
        mt_nsec = 0;
    }

    void adopt_w8(W8Mapping& m) {
        release_w8();
        fd = m.fd;
        m.fd = -1;
        map_ptr = m.ptr;
        m.ptr = nullptr;
        map_size = m.size;
        m.size = 0;
        is_v2 = m.is_v2;
        num_layers = m.num_layers;
        dim = m.dim;
        ffn_dim = m.ffn_dim;
        heads = m.heads;
        head_dim = m.head_dim;
        header_bytes = m.header_bytes;
        layer_stride = m.layer_stride;
        std::memcpy(rel_offsets, m.rel_offsets, sizeof(rel_offsets));
        file_ino = m.file_ino;
        file_size = m.file_size;
        mt_sec = m.mt_sec;
        mt_nsec = m.mt_nsec;
    }

    ~FastDitCtx() {
        for (int t = 0; t < kLinThreads; ++t) {
            fc_3k[t].release();
            fc_up4k[t].release();
            fc_dn4k[t].release();
        }
        for (int t = 0; t < kAttnLanes; ++t) attn_w[t].release();
        for (int b = 0; b < 2; ++b) {
            for (int i = 0; i < 3; ++i) w_qkv[b][i].release();
            w_o[b].release();
            for (int i = 0; i < 4; ++i) w_up[b][i].release();
            for (int i = 0; i < 2; ++i) w_dn[b][i].release();
        }
        release_w8();
    }
};

struct WeightBinding {
    const ANeuralNetworksMemory* mem = nullptr;
    size_t off = 0;
};

static bool load_w8_mapping(const std::string& path, W8Mapping& m, std::string& err) {
    m.reset();
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        err = "cannot open dit_w8.bin: " + path;
        return false;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < 4096) {
        ::close(fd);
        err = "invalid dit_w8.bin size";
        return false;
    }
    const size_t map_size = static_cast<size_t>(st.st_size);
    void* ptr = ::mmap(nullptr, map_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (ptr == MAP_FAILED) {
        ::close(fd);
        err = "mmap dit_w8.bin failed";
        return false;
    }
    const bool is_v2 = (std::memcmp(ptr, "AT2W8V02", 8) == 0);
    const bool is_v1 = (std::memcmp(ptr, "AT2W8V01", 8) == 0);
    if (!is_v1 && !is_v2) {
        ::munmap(ptr, map_size);
        ::close(fd);
        err = "bad dit_w8.bin magic";
        return false;
    }
    const uint8_t* base = static_cast<const uint8_t*>(ptr);
    uint32_t meta[6] = {};
    std::memcpy(meta, base + 8, sizeof(meta));
    uint64_t layer_stride = 0;
    std::memcpy(&layer_stride, base + 32, sizeof(layer_stride));
    uint64_t header_bytes = 4096ULL;
    uint64_t rel_offsets[10] = {};
    if (is_v2) {
        std::memcpy(&header_bytes, base + 40, sizeof(header_bytes));
        std::memcpy(rel_offsets, base + 48, sizeof(rel_offsets));
    }
    bool ok = header_bytes >= 128ULL && layer_stride > 0 && meta[0] > 0 && meta[0] <= 1024
        && meta[1] > 0 && meta[2] > 0 && meta[3] > 0 && meta[4] > 0;
    if (ok) {
        if (header_bytes > static_cast<uint64_t>(st.st_size)) {
            ok = false;
        } else {
            uint64_t avail = static_cast<uint64_t>(st.st_size) - header_bytes;
            if (layer_stride > avail / static_cast<uint64_t>(meta[0])) ok = false;
        }
    }
    if (ok && is_v2) {
        for (int i = 0; i < 7; ++i) {
            if (rel_offsets[i] == 0 || rel_offsets[i] >= layer_stride) {
                ok = false;
                break;
            }
        }
    }
    if (!ok) {
        ::munmap(ptr, map_size);
        ::close(fd);
        err = "invalid dit_w8.bin layout";
        return false;
    }
    m.fd = fd;
    m.ptr = ptr;
    m.size = map_size;
    m.is_v2 = is_v2;
    m.num_layers = meta[0];
    m.dim = meta[1];
    m.ffn_dim = meta[2];
    m.heads = meta[3];
    m.head_dim = meta[4];
    m.header_bytes = header_bytes;
    m.layer_stride = layer_stride;
    std::memcpy(m.rel_offsets, rel_offsets, sizeof(rel_offsets));
    m.file_ino = static_cast<unsigned long long>(st.st_ino);
    m.file_size = static_cast<long long>(st.st_size);
    m.mt_sec = static_cast<long long>(st.st_mtim.tv_sec);
    m.mt_nsec = static_cast<long>(st.st_mtim.tv_nsec);
    return true;
}

static bool w8_layout_compatible(const FastDitCtx& ctx, const W8Mapping& m) {
    if (ctx.is_v2 != m.is_v2) return false;
    if (ctx.num_layers != m.num_layers || ctx.dim != m.dim || ctx.ffn_dim != m.ffn_dim
        || ctx.heads != m.heads || ctx.head_dim != m.head_dim) return false;
    if (ctx.header_bytes != m.header_bytes || ctx.layer_stride != m.layer_stride) return false;
    for (int i = 0; i < 10; ++i) {
        if (ctx.rel_offsets[i] != m.rel_offsets[i]) return false;
    }
    return true;
}

std::mutex g_handle_mu;
std::vector<std::unique_ptr<FastDitCtx>> g_handles;
std::unique_ptr<FastDitCtx> g_spare_ctx;

}

bool fast_dit_is_available() {
    ANeuralNetworksDevice* dev = find_mtk_npu();
    if (!dev) {
        __android_log_print(ANDROID_LOG_INFO, "at2i_fast_dit", "probe no mtk npu");
        return false;
    }
    FcComp p_s8, p_u8;
    FcSpec u8s;
    u8s.M = 64; u8s.N = 64; u8s.K = 64;
    u8s.ttype = kNnTensorQuant8Asymm;
    u8s.in_sc = 1.0f / 255.0f; u8s.in_zp = 0;
    u8s.w_sc = 1.0f / 127.0f; u8s.w_zp = 128;
    u8s.out_sc = 4.0f / 127.0f; u8s.out_zp = 128;
    bool ok1 = p_s8.init(dev, linear_spec(64, 64, 64, 4.0f));
    bool ok2 = p_u8.init(dev, u8s);
    __android_log_print(ANDROID_LOG_INFO, "at2i_fast_dit", "probe ok1=%d ok2=%d", ok1 ? 1 : 0, ok2 ? 1 : 0);
    return ok1 && ok2;
}

int64_t fast_dit_open(const std::string& w8_path, std::string& err) {
    ANeuralNetworksDevice* dev = find_mtk_npu();
    if (!dev) {
        err = "MediaTek NNAPI NPU unavailable";
        return 0;
    }
    W8Mapping mapping;
    if (!load_w8_mapping(w8_path, mapping, err)) {
        return 0;
    }
    std::lock_guard<std::mutex> lk(g_handle_mu);
    std::unique_ptr<FastDitCtx> ctx;
    if (g_spare_ctx) {
        std::unique_lock<std::mutex> run_lk(g_spare_ctx->run_mu, std::try_to_lock);
        if (!run_lk.owns_lock()) {
            err = "FastDiT spare busy";
            return 0;
        }
        if (w8_layout_compatible(*g_spare_ctx, mapping)) {
            ctx = std::move(g_spare_ctx);
            ctx->adopt_w8(mapping);
        } else {
            run_lk.unlock();
            g_spare_ctx.reset();
        }
    }
    if (!ctx) {
        ctx = std::make_unique<FastDitCtx>();
        ctx->dev = dev;
        ctx->adopt_w8(mapping);
        long pages = ::sysconf(_SC_PHYS_PAGES);
        long psize = ::sysconf(_SC_PAGE_SIZE);
        uint64_t phys_bytes = (pages > 0 && psize > 0) ? (static_cast<uint64_t>(pages) * static_cast<uint64_t>(psize)) : 0ULL;
        ctx->evict_layers = (phys_bytes > 0 && phys_bytes < (10ULL << 30));
        ctx->pool.init(FastDitCtx::kThreads);
    }
    for (size_t i = 0; i < g_handles.size(); ++i) {
        if (!g_handles[i]) {
            g_handles[i] = std::move(ctx);
            return static_cast<int64_t>(i + 1);
        }
    }
    g_handles.push_back(std::move(ctx));
    return static_cast<int64_t>(g_handles.size());
}

void fast_dit_close(int64_t handle) {
    std::lock_guard<std::mutex> lk(g_handle_mu);
    if (handle >= 1 && static_cast<size_t>(handle) <= g_handles.size()) {
        size_t idx = static_cast<size_t>(handle - 1);
        if (g_handles[idx]) {
            g_spare_ctx = std::move(g_handles[idx]);
        }
    }
}

bool fast_dit_switch_weights(int64_t handle, const std::string& w8_path, std::string& err) {
    std::lock_guard<std::mutex> lk(g_handle_mu);
    FastDitCtx* ctx = nullptr;
    if (handle >= 1 && static_cast<size_t>(handle) <= g_handles.size()) {
        ctx = g_handles[static_cast<size_t>(handle - 1)].get();
    }
    if (!ctx) {
        err = "invalid FastDit handle";
        return false;
    }
    std::unique_lock<std::mutex> run_lk(ctx->run_mu, std::try_to_lock);
    if (!run_lk.owns_lock()) {
        err = "FastDiT busy: pass in progress";
        return false;
    }
    W8Mapping mapping;
    if (!load_w8_mapping(w8_path, mapping, err)) {
        return false;
    }
    if (!w8_layout_compatible(*ctx, mapping)) {
        err = "incompatible dit_w8.bin layout";
        return false;
    }
    ctx->adopt_w8(mapping);
    return true;
}

struct PassShapes {
    int S = 0;
    uint32_t m_img = 0;
    int n_lin_chunks = 0;
    size_t s_pad_lin = 0;
    int n_img_tiles = 0;
    uint32_t kt_img = 0;
    bool has_txt_tile = false;
    uint32_t kt_txt = 0;
    int n_total_tiles = 0;
    int s_pad = 0;
    uint32_t mq = 0;
    int n_qchunks = 0;
    uint32_t kt_max = 0;
};

static bool compute_pass_shapes(int hw, int valid_text, PassShapes& sh, std::string& err) {
    if (hw <= 0 || valid_text < 0) {
        err = "invalid sequence length";
        return false;
    }
    sh.S = hw + valid_text;
    const int S = sh.S;
    const int n_lin_target = std::max(1, (S + 2175) / 2176);
    sh.m_img = static_cast<uint32_t>(((S + n_lin_target - 1) / n_lin_target + 127) & ~127);
    sh.n_lin_chunks = (S + static_cast<int>(sh.m_img) - 1) / static_cast<int>(sh.m_img);
    sh.s_pad_lin = static_cast<size_t>(sh.n_lin_chunks) * sh.m_img;
    sh.n_img_tiles = (hw + 2879) / 2880;
    if (sh.n_img_tiles > 8) {
        err = "image sequence length exceeds 8 NPU attention tiles";
        return false;
    }
    sh.kt_img = std::min<uint32_t>(2880u, static_cast<uint32_t>(((hw + sh.n_img_tiles - 1) / sh.n_img_tiles + 63) & ~63));
    sh.has_txt_tile = (valid_text > 0);
    sh.kt_txt = sh.has_txt_tile ? static_cast<uint32_t>((valid_text + 63) & ~63) : 0u;
    if (sh.kt_txt > 2880u) {
        err = "text sequence length exceeds 2880";
        return false;
    }
    sh.n_total_tiles = sh.n_img_tiles + (sh.has_txt_tile ? 1 : 0);
    sh.s_pad = hw + static_cast<int>(sh.kt_txt);
    sh.mq = 0;
    if (sh.s_pad <= 2048) {
        sh.mq = static_cast<uint32_t>((sh.s_pad + 63) & ~63);
    } else {
        int n_q = (sh.s_pad + 2879) / 2880;
        sh.mq = static_cast<uint32_t>(((sh.s_pad + n_q - 1) / n_q + 63) & ~63);
        const int64_t cap = static_cast<int64_t>((S + 2879) / 2880) * 2880;
        if (sh.mq < 2880u && static_cast<int64_t>(S) * 10 >= cap * 9) {
            sh.mq = 2880u;
        }
    }
    sh.n_qchunks = (S + static_cast<int>(sh.mq) - 1) / static_cast<int>(sh.mq);
    sh.kt_max = std::max(sh.kt_img, sh.kt_txt);
    return true;
}

bool fast_dit_prepare(
    int64_t handle,
    int hw,
    int valid_text,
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
    std::lock_guard<std::mutex> run_lk(ctx->run_mu);
    PassShapes sh{};
    if (!compute_pass_shapes(hw, valid_text, sh, err)) {
        return false;
    }
    return ctx->ensure_pools(sh.m_img, sh.mq, sh.kt_img, sh.kt_txt, err);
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
    std::lock_guard<std::mutex> run_lk(ctx->run_mu);
    if (hw <= 0 || valid_text < 0) {
        err = "invalid sequence length";
        return false;
    }
    const int S = hw + valid_text;
    const int D = static_cast<int>(ctx->dim);
    const int H = static_cast<int>(ctx->heads);
    const int HD = static_cast<int>(ctx->head_dim);
    const int FFN = static_cast<int>(ctx->ffn_dim);
    const int n_lin_target = std::max(1, (S + 2175) / 2176);
    uint32_t m_img = static_cast<uint32_t>(((S + n_lin_target - 1) / n_lin_target + 127) & ~127);
    int n_lin_chunks = (S + static_cast<int>(m_img) - 1) / static_cast<int>(m_img);
    if (ctx->cur_m_img >= m_img && ctx->cur_m_img <= m_img + 256u) {
        const int cur_chunks = (S + static_cast<int>(ctx->cur_m_img) - 1) / static_cast<int>(ctx->cur_m_img);
        if (cur_chunks == n_lin_chunks) {
            m_img = ctx->cur_m_img;
        }
    } else if (ctx->cur_m_img > 0u && ctx->cur_m_img < m_img) {
        const int cur_chunks = (S + static_cast<int>(ctx->cur_m_img) - 1) / static_cast<int>(ctx->cur_m_img);
        if (cur_chunks <= n_lin_chunks + 1
            && static_cast<size_t>(cur_chunks) * ctx->cur_m_img <= static_cast<size_t>(n_lin_chunks) * m_img + 640u) {
            m_img = ctx->cur_m_img;
            n_lin_chunks = cur_chunks;
        }
    }
    const size_t s_pad_lin = static_cast<size_t>(n_lin_chunks) * m_img;
    const int n_img_tiles = (hw + 2879) / 2880;
    if (n_img_tiles > 8) {
        err = "image sequence length exceeds 8 NPU attention tiles";
        return false;
    }
    const uint32_t kt_img = std::min<uint32_t>(2880u, static_cast<uint32_t>(((hw + n_img_tiles - 1) / n_img_tiles + 63) & ~63));
    const bool has_txt_tile = (valid_text > 0);
    uint32_t kt_txt = has_txt_tile ? static_cast<uint32_t>((valid_text + 63) & ~63) : 0u;
    if (kt_txt > 2880u) {
        err = "text sequence length exceeds 2880";
        return false;
    }
    if (has_txt_tile && ctx->cur_kt_img == kt_img && ctx->cur_kt_txt >= kt_txt && ctx->cur_kt_txt <= 384u) {
        kt_txt = ctx->cur_kt_txt;
    }
    const int n_total_tiles = n_img_tiles + (has_txt_tile ? 1 : 0);
    const int s_pad = hw + static_cast<int>(kt_txt);
    uint32_t mq = 0;
    if (s_pad <= 2048) {
        mq = static_cast<uint32_t>((s_pad + 63) & ~63);
    } else {
        int n_q = (s_pad + 2879) / 2880;
        mq = static_cast<uint32_t>(((s_pad + n_q - 1) / n_q + 63) & ~63);
        const int64_t cap = static_cast<int64_t>((S + 2879) / 2880) * 2880;
        if (mq < 2880u && static_cast<int64_t>(S) * 10 >= cap * 9) {
            mq = 2880u;
        }
    }
    if (ctx->cur_kt_img == kt_img && ctx->cur_mq >= mq && ctx->cur_mq <= mq + 256u) {
        const int cur_qchunks = (S + static_cast<int>(ctx->cur_mq) - 1) / static_cast<int>(ctx->cur_mq);
        const int want_qchunks = (S + static_cast<int>(mq) - 1) / static_cast<int>(mq);
        if (cur_qchunks == want_qchunks) {
            mq = ctx->cur_mq;
        }
    }
    double pools_ms = 0.0;
    {
        double tp0 = now_ms();
        if (!ctx->ensure_pools(m_img, mq, kt_img, kt_txt, err)) {
            return false;
        }
        pools_ms = now_ms() - tp0;
    }
    ctx->pool.init(FastDitCtx::kThreads);
    __android_log_print(
        ANDROID_LOG_INFO, "at2i_fast_dit",
        "pass start hw=%d txt=%d m_img=%u mq=%u kt_img=%u kt_txt=%u tiles=%d lin_chunks=%d",
        hw, valid_text, m_img, mq, kt_img, kt_txt, n_total_tiles, n_lin_chunks);

    const float* shift_a = mod + 0 * D;
    const float* scale_a = mod + 1 * D;
    const float* gate_a  = mod + 2 * D;
    const float* shift_f = mod + 3 * D;
    const float* scale_f = mod + 4 * D;
    const float* gate_f  = mod + 5 * D;

    const int n_qchunks = (S + static_cast<int>(mq) - 1) / static_cast<int>(mq);

    auto& ws = ctx->ws;
    auto& y_q_img = ws.y_q_img;
    auto& y_sx_img = ws.y_sx_img;
    auto& q_fp16 = ws.q_fp16;
    auto& k_fp16 = ws.k_fp16;
    auto& v_fp16 = ws.v_fp16;
    auto& attn_fp16 = ws.attn_fp16;
    auto& q_i8 = ws.q_i8;
    auto& k_i8 = ws.k_i8;
    auto& q_sc = ws.q_sc;
    auto& k_sc = ws.k_sc;
    auto& v_u8_img = ws.v_u8_img;
    auto& v_sc_img = ws.v_sc_img;
    auto& v_u8_txt = ws.v_u8_txt;
    auto& v_sc_txt = ws.v_sc_txt;

    y_q_img.resize(s_pad_lin * D);
    y_sx_img.resize(s_pad_lin);
    std::vector<float> o_sx(s_pad_lin, 0.0f);
    for (int hk = 0; hk < 2; ++hk) {
        ws.dn_q_img[hk].resize(s_pad_lin * (FFN / 2));
        ws.dn_sx_img[hk].resize(s_pad_lin);
    }
    q_fp16.resize(static_cast<size_t>(S) * D);
    k_fp16.resize(static_cast<size_t>(S) * D);
    v_fp16.resize(static_cast<size_t>(S) * D);
    attn_fp16.resize(static_cast<size_t>(S) * D);
    q_i8.resize(static_cast<size_t>(H) * S * HD);
    k_i8.resize(static_cast<size_t>(H) * S * HD);
    q_sc.resize(static_cast<size_t>(H) * S);
    k_sc.resize(static_cast<size_t>(H) * S);
    v_u8_img.resize(static_cast<size_t>(H) * n_img_tiles * HD * kt_img);
    v_sc_img.resize(static_cast<size_t>(H) * n_img_tiles * HD);
    if (has_txt_tile) {
        v_u8_txt.resize(static_cast<size_t>(H) * HD * kt_txt);
        v_sc_txt.resize(static_cast<size_t>(H) * HD);
    }

    double t_pass0 = now_ms();
    std::atomic<int> exec_fail_rc{0};
    auto note_rc = [&](int rc) {
        if (rc != kNnNoError) {
            int expect = 0;
            exec_fail_rc.compare_exchange_strong(expect, rc);
        }
    };
    auto stage_failed = [&]() -> bool {
        return exec_fail_rc.load() != kNnNoError;
    };
    auto stage_error = [&]() {
        err = "NNAPI execution failed rc=" + std::to_string(exec_fail_rc.load());
    };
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
    double lin_npu_ms = 0.0;
    double lin_cpu_ms = 0.0;
    double lin_wait_ms = 0.0;
    double lin_bind_ms = 0.0;
    double lin_waitw_ms = 0.0;
    int64_t clip_cnt = 0;
    int64_t tot_cnt = 0;
    int64_t qkt_clip_cnt = 0;
    int64_t qkt_tot_cnt = 0;
    int64_t pv_clip_cnt = 0;
    int64_t pv_tot_cnt = 0;

    auto& attn_slots = ws.attn_slots;
    const uint32_t kt_max = std::max(kt_img, kt_txt);
    for (int s = 0; s < kAttnLanes; ++s) {
        attn_slots[s].rmax.resize(mq);
        attn_slots[s].rsum.resize(mq);
        attn_slots[s].alpha.resize(mq);
        attn_slots[s].beta.resize(mq);
        attn_slots[s].tile_tmp.resize(kt_max);
        attn_slots[s].o_acc.resize(static_cast<size_t>(mq) * HD);
    }

    const AttentionAffinityMasks pass_affinity = detect_attention_affinity_masks();
    const int n_pipe_threads = FastDitCtx::kLinThreads * 2;

    auto fused_rmsnorm_prequant = [&](const float* nw, const float* shift, const float* scale) {
        const int blk = 256;
        const int nb = (S + blk - 1) / blk;
        ctx->pool.parallel_for(nb, 8, [&](int b0, int b1) {
            std::vector<float> tmp(static_cast<size_t>(D));
            for (int b = b0; b < b1; ++b) {
                int r0 = b * blk;
                int r1 = std::min(S, r0 + blk);
                int rows = r1 - r0;
                int pad_rows = (r1 == S) ? static_cast<int>(s_pad_lin) - r0 : rows;
                rmsnorm_mod_f32_to_i8_chunk(
                    x_inout, nw, shift, scale,
                    y_q_img.data() + static_cast<size_t>(r0) * D,
                    y_sx_img.data() + r0,
                    tmp.data(),
                    r0, rows, pad_rows, D);
            }
        });
    };

    auto run_pipelined_worker = [&](
        int tid,
        PipeSync& sync,
        FcDoubleSlot& slot,
        int count,
        double* prof,
        auto&& bind_fn,
        auto&& prep_fn,
        auto&& post_fn) {
        if (tid < FastDitCtx::kLinThreads) {
            if (count <= 0) {
                {
                    std::lock_guard<std::mutex> lk(sync.mu);
                    sync.phase = 2;
                }
                sync.cv.notify_one();
                return;
            }
            double tp0 = now_ms();
            prep_fn(0, 0, slot.si[0].ptr);
            prof[0] += now_ms() - tp0;
            for (int i = 0; i < count; ++i) {
                int cur = i & 1;
                int other = 1 - cur;
                double tb0 = now_ms();
                WeightBinding wb = bind_fn(i);
                slot.bind_weight(wb.mem, wb.off);
                prof[3] += now_ms() - tb0;
                int pi = (i > 0) ? (i - 1) : -1;
                int ni = (i + 1 < count) ? (i + 1) : -1;
                bool launch_cpu = (pi >= 0 || ni >= 0);
                if (launch_cpu) {
                    {
                        std::lock_guard<std::mutex> lk(sync.mu);
                        sync.post_idx = pi;
                        sync.prep_idx = ni;
                        sync.buf_idx = other;
                        sync.phase = 1;
                    }
                    sync.cv.notify_one();
                }
                double tr0 = now_ms();
                note_rc(slot.run(cur));
                prof[1] += now_ms() - tr0;
                if (launch_cpu) {
                    double tw0 = now_ms();
                    std::unique_lock<std::mutex> lk(sync.mu);
                    sync.cv.wait(lk, [&]() { return sync.phase == 0; });
                    prof[2] += now_ms() - tw0;
                }
            }
            {
                std::lock_guard<std::mutex> lk(sync.mu);
                sync.phase = 2;
            }
            sync.cv.notify_one();
            int last_b = (count - 1) & 1;
            double tpl = now_ms();
            post_fn(count - 1, last_b, slot.so[last_b].ptr);
            prof[0] += now_ms() - tpl;
        } else {
            while (true) {
                int pi = -1;
                int ni = -1;
                int b = 0;
                {
                    std::unique_lock<std::mutex> lk(sync.mu);
                    sync.cv.wait(lk, [&]() { return sync.phase != 0; });
                    if (sync.phase == 2) return;
                    pi = sync.post_idx;
                    ni = sync.prep_idx;
                    b = sync.buf_idx;
                }
                double th0 = now_ms();
                if (pi >= 0) post_fn(pi, b, slot.so[b].ptr);
                if (ni >= 0) prep_fn(ni, b, slot.si[b].ptr);
                prof[0] += now_ms() - th0;
                {
                    std::lock_guard<std::mutex> lk(sync.mu);
                    sync.phase = 0;
                }
                sync.cv.notify_one();
            }
        }
    };

    const int total_wjobs = static_cast<int>(ctx->num_layers) * 4;
    std::mutex w_mu;
    std::condition_variable w_cv;
    int w_consumed = 0;
    int w_ready = 0;
    bool w_stop = false;

    auto copy_weight_job = [&](int job) {
        const uint32_t li = static_cast<uint32_t>(job >> 2);
        const int st = job & 3;
        LayerView lw = ctx->layer(li);
        const int bank = static_cast<int>(li & 1u);
        if (st == 0) {
            const size_t bytes = static_cast<size_t>(3072) * 3072;
            std::memcpy(ctx->w_qkv[bank][0].ptr, lw.q_w, bytes);
            std::memcpy(ctx->w_qkv[bank][1].ptr, lw.k_w, bytes);
            std::memcpy(ctx->w_qkv[bank][2].ptr, lw.v_w, bytes);
        } else if (st == 1) {
            std::memcpy(ctx->w_o[bank].ptr, lw.o_w, static_cast<size_t>(3072) * 3072);
        } else if (st == 2) {
            const size_t bytes = static_cast<size_t>(4096) * 3072;
            for (int sl = 0; sl < 4; ++sl) {
                std::memcpy(ctx->w_up[bank][sl].ptr, lw.up_w + static_cast<size_t>(sl) * bytes, bytes);
            }
        } else {
            const size_t bytes = static_cast<size_t>(3072) * 4096;
            std::memcpy(ctx->w_dn[bank][0].ptr, lw.dn_w0, bytes);
            std::memcpy(ctx->w_dn[bank][1].ptr, lw.dn_w1, bytes);
        }
    };

    std::thread weight_thread([&]() {
        for (int j = 0; j < total_wjobs; ++j) {
            {
                std::unique_lock<std::mutex> lk(w_mu);
                w_cv.wait(lk, [&]() { return w_stop || j < w_consumed + 8; });
                if (w_stop) return;
            }
            copy_weight_job(j);
            {
                std::lock_guard<std::mutex> lk(w_mu);
                w_ready = j + 1;
            }
            w_cv.notify_all();
        }
    });
    struct WeightThreadGuard {
        std::thread* th;
        std::mutex* mu;
        std::condition_variable* cv;
        bool* stop;
        WeightThreadGuard(std::thread* t, std::mutex* m, std::condition_variable* c, bool* s)
            : th(t), mu(m), cv(c), stop(s) {}
        ~WeightThreadGuard() {
            {
                std::lock_guard<std::mutex> lk(*mu);
                *stop = true;
            }
            cv->notify_all();
            if (th->joinable()) th->join();
        }
    } weight_guard(&weight_thread, &w_mu, &w_cv, &w_stop);

    auto wait_weight_job = [&](int job) {
        double tw0 = now_ms();
        std::unique_lock<std::mutex> lk(w_mu);
        w_cv.wait(lk, [&]() { return w_ready > job; });
        lin_waitw_ms += now_ms() - tw0;
    };
    auto consume_weight_job = [&](int job) {
        {
            std::lock_guard<std::mutex> lk(w_mu);
            w_consumed = job + 1;
        }
        w_cv.notify_all();
    };

    for (uint32_t li = 0; li < ctx->num_layers; ++li) {
        if (cancel && cancel->load()) {
            err = "cancelled";
            return false;
        }
        if (li + 1 < ctx->num_layers) {
            void* next_p = static_cast<uint8_t*>(ctx->map_ptr) + ctx->header_bytes + static_cast<uint64_t>(li + 1) * ctx->layer_stride;
            ::madvise(next_p, static_cast<size_t>(ctx->layer_stride), MADV_WILLNEED);
        }
        LayerView lv = ctx->layer(li);
        bool track = (li == 0 || li == 20 || li == 32 || li + 1 == ctx->num_layers);

        double te0 = now_ms();
        fused_rmsnorm_prequant(lv.norm1, shift_a, scale_a);
        elem_ms += now_ms() - te0;
        if (li == 0) {
        }

        double tl0 = now_ms();
        {
            const float* w_scs[3] = {lv.q_sc, lv.k_sc, lv.v_sc};
            __fp16* dsts[3] = {q_fp16.data(), k_fp16.data(), v_fp16.data()};
            const int wjob = static_cast<int>(li) * 4;
            wait_weight_job(wjob);
            const int wbank = static_cast<int>(li & 1u);
            WeightBinding wb[3];
            for (int wi = 0; wi < 3; ++wi) wb[wi] = WeightBinding{ctx->w_qkv[wbank][wi].mem, 0};
            const float out_mul = 32.0f * 127.0f;
            const int total_qkv = 3 * n_lin_chunks;
            PipeSync syncs[FastDitCtx::kLinThreads];
            std::atomic<int64_t> c_sum{0}, t_sum{0};
            double lprof[FastDitCtx::kThreads][4] = {};
            ctx->pool.run_n(n_pipe_threads, [&](int tid) {
                const int widx = (tid < FastDitCtx::kLinThreads) ? tid : (tid - FastDitCtx::kLinThreads);
                const int j0 = (total_qkv * widx) / FastDitCtx::kLinThreads;
                const int j1 = (total_qkv * (widx + 1)) / FastDitCtx::kLinThreads;
                const int cnt = j1 - j0;
                int64_t lc = 0, lt = 0;
                run_pipelined_worker(
                    tid, syncs[widx], ctx->fc_3k[widx], cnt, lprof[tid],
                    [&](int idx) -> WeightBinding {
                        int mat = (j0 + idx) / n_lin_chunks;
                        return wb[mat];
                    },
                    [&](int idx, int, void* in_ptr) {
                        int j = (j0 + idx) % n_lin_chunks;
                        int r0 = j * static_cast<int>(m_img);
                        std::memcpy(in_ptr, y_q_img.data() + static_cast<size_t>(r0) * D, static_cast<size_t>(m_img) * D);
                    },
                    [&](int idx, int, const void* so_ptr) {
                        int g = j0 + idx;
                        int mat = g / n_lin_chunks;
                        int j = g % n_lin_chunks;
                        int r0 = j * static_cast<int>(m_img);
                        int rows = std::min(static_cast<int>(m_img), S - r0);
                        bool tc = track && (mat == 0);
                        dequant_i8_to_fp16_neon(
                            static_cast<const int8_t*>(so_ptr),
                            w_scs[mat], y_sx_img.data() + r0,
                            dsts[mat] + static_cast<size_t>(r0) * D,
                            rows, D, D, 0, out_mul,
                            tc ? &lc : nullptr, tc ? &lt : nullptr);
                    });
                c_sum.fetch_add(lc);
                t_sum.fetch_add(lt);
            });
            for (int t = 0; t < n_pipe_threads; ++t) {
                lin_cpu_ms += lprof[t][0];
                lin_npu_ms += lprof[t][1];
                lin_wait_ms += lprof[t][2];
                lin_bind_ms += lprof[t][3];
            }
            clip_cnt += c_sum.load();
            tot_cnt += t_sum.load();
            consume_weight_job(wjob);
        }
        if (stage_failed()) { stage_error(); return false; }
        lin_qkv_ms += now_ms() - tl0;
        lin_ms += now_ms() - tl0;
        if (li == 0) {
        }

        double ta0 = now_ms();
        double tpq0 = now_ms();
        ctx->pool.parallel_for(S, 8, [&](int s0, int s1) {
            prepare_qk_head_i8(q_fp16.data(), lv.q_norm, rope, q_i8.data(), q_sc.data(), S, H, HD, s0, s1);
            prepare_qk_head_i8(k_fp16.data(), lv.k_norm, rope, k_i8.data(), k_sc.data(), S, H, HD, s0, s1);
        });
        attn_prep_qk_ms += now_ms() - tpq0;
        double tpv0 = now_ms();
        ctx->pool.parallel_for(H, 8, [&](int h0, int h1) {
            prepare_v_tiled_u8(
                v_fp16.data(),
                v_u8_img.data(), v_sc_img.data(),
                has_txt_tile ? v_u8_txt.data() : nullptr,
                has_txt_tile ? v_sc_txt.data() : nullptr,
                hw, valid_text, H, HD,
                static_cast<int>(kt_img), n_img_tiles, static_cast<int>(kt_txt),
                h0, h1);
        });
        attn_prep_v_ms += now_ms() - tpv0;

        {
            double tcore0 = now_ms();
            double a_qkt[FastDitCtx::kNpuAttnThreads] = {};
            double a_pv[FastDitCtx::kNpuAttnThreads] = {};
            double a_copy[FastDitCtx::kCpuAttnThreads] = {};
            double a_sm[FastDitCtx::kCpuAttnThreads] = {};
            double a_acc[FastDitCtx::kCpuAttnThreads] = {};
            const float score_mul = (kQktOutRange * 127.0f) * (1.0f / std::sqrt(static_cast<float>(HD)));
            const float pv_out_mul = kPvOutRange;
            const int total_jobs = H * n_qchunks;

            struct NpuTask { int slot; bool is_pv; bool is_txt; };
            struct CpuTask { int slot; int kind; };
            std::mutex npu_mu;
            std::condition_variable npu_cv;
            std::deque<NpuTask> npu_q[FastDitCtx::kNpuAttnThreads];
            std::mutex cpu_mu;
            std::condition_variable cpu_cv;
            std::deque<CpuTask> cpu_q;
            bool npu_done = false;
            bool cpu_done = false;
            std::atomic<int> next_job{0};
            std::atomic<int> jobs_done{0};
            std::atomic<int64_t> l_qkt_clip{0}, l_qkt_tot{0}, l_pv_clip{0}, l_pv_tot{0};
            const AttentionAffinityMasks& affinity = pass_affinity;
            const int little_cpu_threads = affinity.valid ? std::min(affinity.little_count, FastDitCtx::kCpuAttnThreads) : 0;

            const int init_lanes = std::min(kAttnLanes, total_jobs);
            for (int s = 0; s < init_lanes; ++s) {
                cpu_q.push_back(CpuTask{s, 0});
            }

            auto push_npu = [&](int slot, bool is_pv, bool is_txt) {
                const int owner = slot % FastDitCtx::kNpuAttnThreads;
                {
                    std::lock_guard<std::mutex> lk(npu_mu);
                    npu_q[owner].push_back(NpuTask{slot, is_pv, is_txt});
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
                    const bool pin_little = tid >= FastDitCtx::kNpuAttnThreads
                        && tid < FastDitCtx::kNpuAttnThreads + little_cpu_threads;
                    const cpu_set_t& target = pin_little ? affinity.little : affinity.big;
                    affinity_saved = sched_setaffinity(0, sizeof(target), &target) == 0;
                }
                if (tid < FastDitCtx::kNpuAttnThreads) {
                    double l_qkt = 0.0;
                    double l_pv = 0.0;
                    while (true) {
                        NpuTask task{};
                        bool got = false;
                        {
                            std::unique_lock<std::mutex> lk(npu_mu);
                            npu_cv.wait(lk, [&]() {
                                if (npu_done) return true;
                                for (int k = 0; k < FastDitCtx::kNpuAttnThreads; ++k) {
                                    if (!npu_q[(tid + k) % FastDitCtx::kNpuAttnThreads].empty()) return true;
                                }
                                return false;
                            });
                            for (int k = 0; k < FastDitCtx::kNpuAttnThreads; ++k) {
                                const int qidx = (tid + k) % FastDitCtx::kNpuAttnThreads;
                                if (!npu_q[qidx].empty()) {
                                    task = npu_q[qidx].front();
                                    npu_q[qidx].pop_front();
                                    got = true;
                                    break;
                                }
                            }
                        }
                        if (!got) break;
                        AttnWorker& w = ctx->attn_w[task.slot];
                        if (!task.is_pv) {
                            double tq0 = now_ms();
                            ANeuralNetworksExecution* ex = task.is_txt ? w.qkt_txt_exec : w.qkt_exec;
                            int rc = g_nn.execCompute(ex);
                            l_qkt += now_ms() - tq0;
                            if (rc != kNnNoError) {
                                __android_log_print(ANDROID_LOG_ERROR, "at2i_fast_dit", "qkt exec rc=%d mq=%u txt=%d", rc, mq, task.is_txt ? 1 : 0);
                                note_rc(rc);
                            }
                            push_cpu(task.slot, 1);
                        } else {
                            double tp0 = now_ms();
                            ANeuralNetworksExecution* ex = task.is_txt ? w.pv_txt_exec : w.pv_exec;
                            int rc = g_nn.execCompute(ex);
                            l_pv += now_ms() - tp0;
                            if (rc != kNnNoError) {
                                __android_log_print(ANDROID_LOG_ERROR, "at2i_fast_dit", "pv exec rc=%d mq=%u txt=%d", rc, mq, task.is_txt ? 1 : 0);
                                note_rc(rc);
                            }
                            push_cpu(task.slot, 2);
                        }
                    }
                    a_qkt[tid] = l_qkt;
                    a_pv[tid] = l_pv;
                } else {
                    const int cid = tid - FastDitCtx::kNpuAttnThreads;
                    const int16x8_t v128 = vdupq_n_s16(128);
                    const int16x8_t v126 = vdupq_n_s16(126);
                    double l_copy = 0.0;
                    double l_sm = 0.0;
                    double l_acc = 0.0;
                    int64_t t_qkt_c = 0, t_qkt_t = 0, t_pv_c = 0, t_pv_t = 0;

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
                        int k_valid = std::min(static_cast<int>(kt_img), hw);
                        std::memcpy(w.k_shm.ptr, k_i8.data() + static_cast<size_t>(st.h) * S * HD, static_cast<size_t>(k_valid) * HD);
                        if (k_valid < static_cast<int>(kt_img)) {
                            std::memset(static_cast<uint8_t*>(w.k_shm.ptr) + static_cast<size_t>(k_valid) * HD, 0, static_cast<size_t>(kt_img - k_valid) * HD);
                        }
                        l_copy += now_ms() - tc0;

                        double ta1 = now_ms();
                        for (int m = 0; m < st.q_valid; ++m) {
                            st.rmax[m] = -1e30f;
                            st.rsum[m] = 0.0f;
                        }
                        std::memset(st.o_acc.data(), 0, static_cast<size_t>(st.q_valid) * HD * sizeof(float));
                        l_acc += now_ms() - ta1;

                        push_npu(slot, false, false);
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
                            const bool is_txt = (st.kti == n_img_tiles);
                            const int cur_kt = is_txt ? static_cast<int>(kt_txt) : static_cast<int>(kt_img);
                            const int k0 = is_txt ? hw : (st.kti * static_cast<int>(kt_img));
                            const int k_valid = is_txt ? valid_text : std::min(static_cast<int>(kt_img), hw - k0);
                            const float* qsc_row = q_sc.data() + static_cast<size_t>(st.h) * S + st.q0;
                            const float* kp = k_sc.data() + static_cast<size_t>(st.h) * S + k0;
                            const int8_t* s_base = static_cast<const int8_t*>(w.s_shm.ptr);
                            uint8_t* p_base = static_cast<uint8_t*>(w.p_shm.ptr);

                            double tsm0 = now_ms();
                            __fp16 kph[3072];
                            bool kp_f16_ok = (k_valid >= 64 && k_valid <= 3072);
                            if (kp_f16_ok) {
                                float kmin = 1e30f;
                                float kmax = 0.0f;
                                for (int i = 0; i < k_valid; ++i) {
                                    float v = kp[i];
                                    if (v < kmin) kmin = v;
                                    if (v > kmax) kmax = v;
                                    kph[i] = static_cast<__fp16>(v);
                                }
                                kp_f16_ok = (kmin >= 2e-4f && kmax <= 400.0f);
                            }
                            for (int m = 0; m < st.q_valid; ++m) {
                                if (m + 1 < st.q_valid) {
                                    __builtin_prefetch(s_base + static_cast<size_t>(m + 1) * cur_kt, 0, 0);
                                }
                                float lm = 0.0f;
                                float lt_q = 0.0f;
                                float rsc = 1.0f;
                                const float row_qs = qsc_row[m] * score_mul;
                                if (kp_f16_ok && row_qs >= 0.05f && row_qs <= 500.0f) {
                                    softmax_tile_to_u8_f16(
                                        s_base + static_cast<size_t>(m) * cur_kt,
                                        kph, row_qs,
                                        st.tile_tmp.data(),
                                        p_base + static_cast<size_t>(m) * cur_kt,
                                        k_valid, cur_kt, lm, lt_q, rsc,
                                        track ? &t_qkt_c : nullptr);
                                } else {
                                    softmax_tile_to_u8(
                                        s_base + static_cast<size_t>(m) * cur_kt,
                                        kp, row_qs,
                                        st.tile_tmp.data(),
                                        p_base + static_cast<size_t>(m) * cur_kt,
                                        k_valid, cur_kt, lm, lt_q, rsc,
                                        track ? &t_qkt_c : nullptr);
                                }
                                float old = st.rmax[m];
                                float nm = old > lm ? old : lm;
                                float a = old <= -1e29f ? 0.0f : std::exp(old - nm);
                                float b = std::exp(lm - nm);
                                st.alpha[m] = a;
                                st.beta[m] = b * rsc;
                                st.rsum[m] = st.rsum[m] * a + lt_q * b;
                                st.rmax[m] = nm;
                            }
                            l_sm += now_ms() - tsm0;

                            double tvc0 = now_ms();
                            const uint8_t* vsrc = is_txt
                                ? (v_u8_txt.data() + static_cast<size_t>(st.h) * HD * kt_txt)
                                : (v_u8_img.data() + (static_cast<size_t>(st.h) * n_img_tiles + st.kti) * HD * kt_img);
                            std::memcpy(w.v_shm.ptr, vsrc, static_cast<size_t>(HD) * cur_kt);
                            l_copy += now_ms() - tvc0;

                            push_npu(task.slot, true, is_txt);
                        } else {
                            AttnSlotState& st = attn_slots[task.slot];
                            AttnWorker& w = ctx->attn_w[task.slot];
                            const bool is_txt = (st.kti == n_img_tiles);
                            const float* vsh = is_txt
                                ? (v_sc_txt.data() + static_cast<size_t>(st.h) * HD)
                                : (v_sc_img.data() + (static_cast<size_t>(st.h) * n_img_tiles + st.kti) * HD);
                            const uint8_t* op = static_cast<const uint8_t*>(w.o_shm.ptr);

                            double tac0 = now_ms();
                            for (int m = 0; m < st.q_valid; ++m) {
                                float a = st.alpha[m];
                                float b = st.beta[m] * pv_out_mul;
                                const uint8_t* orow = op + static_cast<size_t>(m) * HD;
                                float* arow = st.o_acc.data() + static_cast<size_t>(m) * HD;
                                for (int d = 0; d < HD; d += 8) {
                                    int16x8_t o16 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vld1_u8(orow + d))), v128);
                                    if (track) {
                                        uint16x8_t hi = vcgeq_s16(vabsq_s16(o16), v126);
                                        if (vmaxvq_u16(hi) != 0) {
                                            t_pv_c += vaddlvq_u16(vshrq_n_u16(hi, 15));
                                        }
                                    }
                                    float32x4_t f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(o16)));
                                    float32x4_t f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(o16)));
                                    float32x4_t sc0 = vmulq_n_f32(vld1q_f32(vsh + d), b);
                                    float32x4_t sc1 = vmulq_n_f32(vld1q_f32(vsh + d + 4), b);
                                    vst1q_f32(arow + d, vmlaq_f32(vmulq_n_f32(vld1q_f32(arow + d), a), f0, sc0));
                                    vst1q_f32(arow + d + 4, vmlaq_f32(vmulq_n_f32(vld1q_f32(arow + d + 4), a), f1, sc1));
                                }
                            }
                            if (track) t_pv_t += static_cast<int64_t>(st.q_valid) * HD;
                            l_acc += now_ms() - tac0;

                            ++st.kti;
                            if (st.kti < n_total_tiles) {
                                const bool next_txt = (st.kti == n_img_tiles);
                                const int next_kt = next_txt ? static_cast<int>(kt_txt) : static_cast<int>(kt_img);
                                const int k0 = next_txt ? hw : (st.kti * static_cast<int>(kt_img));
                                const int k_valid = next_txt ? valid_text : std::min(static_cast<int>(kt_img), hw - k0);
                                double tkc0 = now_ms();
                                std::memcpy(w.k_shm.ptr, k_i8.data() + (static_cast<size_t>(st.h) * S + k0) * HD, static_cast<size_t>(k_valid) * HD);
                                if (k_valid < next_kt) {
                                    std::memset(static_cast<uint8_t*>(w.k_shm.ptr) + static_cast<size_t>(k_valid) * HD, 0, static_cast<size_t>(next_kt - k_valid) * HD);
                                }
                                l_copy += now_ms() - tkc0;
                                push_npu(task.slot, false, next_txt);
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
                    if (track) {
                        l_qkt_clip.fetch_add(t_qkt_c);
                        l_qkt_tot.fetch_add(t_qkt_t);
                        l_pv_clip.fetch_add(t_pv_c);
                        l_pv_tot.fetch_add(t_pv_t);
                    }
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
            if (track) {
                qkt_clip_cnt += l_qkt_clip.load();
                qkt_tot_cnt += l_qkt_tot.load();
                pv_clip_cnt += l_pv_clip.load();
                pv_tot_cnt += l_pv_tot.load();
            }
        }
        if (stage_failed()) { stage_error(); return false; }
        attn_ms += now_ms() - ta0;
        if (li == 0) {
        }

        double tl1 = now_ms();
        {
            const int wjob = static_cast<int>(li) * 4 + 1;
            wait_weight_job(wjob);
            const int wbank = static_cast<int>(li & 1u);
            WeightBinding wb[1];
            wb[0] = WeightBinding{ctx->w_o[wbank].mem, 0};
            const float out_mul = 32.0f * 127.0f;
            double lbind0 = now_ms();
            bool bind_ok = true;
            for (int sl = 0; sl < FastDitCtx::kLinThreads; ++sl) {
                if (!ctx->fc_3k[sl].bind_weight(wb[0].mem, wb[0].off)) { bind_ok = false; break; }
            }
            lin_bind_ms += now_ms() - lbind0;
            if (!bind_ok) {
                err = "NNAPI linear bind failed";
                return false;
            }
            for (int w = 0; w < n_lin_chunks; w += FastDitCtx::kLinThreads) {
                const int wave = std::min(FastDitCtx::kLinThreads, n_lin_chunks - w);
                ctx->pool.parallel_for(wave * 3, 12, [&](int t0, int t1) {
                    for (int task = t0; task < t1; ++task) {
                        const int j = w + task / 3;
                        const int part = task % 3;
                        const int slot = task / 3;
                        const int r0 = j * static_cast<int>(m_img);
                        const int actual = std::max(0, std::min(static_cast<int>(m_img), S - r0));
                        const int a = (static_cast<int>(m_img) * part) / 3;
                        const int b = (static_cast<int>(m_img) * (part + 1)) / 3;
                        const int cnt = b - a;
                        if (cnt <= 0) continue;
                        int8_t* si = static_cast<int8_t*>(ctx->fc_3k[slot].si[0].ptr);
                        const int real = std::max(0, std::min(cnt, actual - a));
                        if (real > 0) {
                            quant_fp16_rows_to_i8_neon(
                                attn_fp16.data() + static_cast<size_t>(r0 + a) * D,
                                si + static_cast<size_t>(a) * D,
                                o_sx.data() + r0 + a,
                                real, 0, D);
                        }
                        if (real < cnt) {
                            std::memset(si + static_cast<size_t>(a + real) * D, 0, static_cast<size_t>(cnt - real) * D);
                        }
                    }
                });
                double tl_o_npu[FastDitCtx::kLinThreads] = {};
                ctx->pool.run_n(wave, [&](int tid) {
                    if (tid >= wave) return;
                    double tn = now_ms();
                    note_rc(ctx->fc_3k[tid].run(0));
                    tl_o_npu[tid] += now_ms() - tn;
                });
                for (int t = 0; t < FastDitCtx::kLinThreads; ++t) lin_npu_ms += tl_o_npu[t];
                if (stage_failed()) break;
                double tq0 = now_ms();
                ctx->pool.parallel_for(wave * 3, 12, [&](int t0, int t1) {
                    for (int task = t0; task < t1; ++task) {
                        const int j = w + task / 3;
                        const int part = task % 3;
                        const int slot = task / 3;
                        const int r0 = j * static_cast<int>(m_img);
                        const int actual = std::max(0, std::min(static_cast<int>(m_img), S - r0));
                        if (actual <= 0) continue;
                        const int a = (actual * part) / 3;
                        const int b = (actual * (part + 1)) / 3;
                        const int cnt = b - a;
                        if (cnt <= 0) continue;
                        std::vector<float> tmp(static_cast<size_t>(D));
                        const int8_t* so = static_cast<const int8_t*>(ctx->fc_3k[slot].so[0].ptr);
                        dequant_i8_add_gated_f32_neon(
                            so + static_cast<size_t>(a) * D,
                            lv.o_sc, o_sx.data() + r0 + a, gate_a,
                            x_inout + static_cast<size_t>(r0 + a) * D,
                            cnt, D, out_mul);
                        rmsnorm_mod_f32_to_i8_chunk(
                            x_inout, lv.norm2, shift_f, scale_f,
                            y_q_img.data() + static_cast<size_t>(r0 + a) * D,
                            y_sx_img.data() + r0 + a,
                            tmp.data(),
                            r0 + a, cnt, 0, D);
                    }
                });
                lin_cpu_ms += now_ms() - tq0;
            }
            const size_t pad_rows = s_pad_lin - static_cast<size_t>(S);
            if (pad_rows > 0) {
                std::memset(y_q_img.data() + static_cast<size_t>(S) * D, 0, pad_rows * static_cast<size_t>(D));
            }
            consume_weight_job(wjob);
        }
        if (stage_failed()) { stage_error(); return false; }
        lin_o_ms += now_ms() - tl1;
        lin_ms += now_ms() - tl1;
        if (li == 0) {
        }

        double tl2 = now_ms();
        {
            const int wjob = static_cast<int>(li) * 4 + 2;
            wait_weight_job(wjob);
            const int wbank = static_cast<int>(li & 1u);
            WeightBinding wb[4];
            for (int wi = 0; wi < 4; ++wi) wb[wi] = WeightBinding{ctx->w_up[wbank][wi].mem, 0};
            const float out_mul = 20.0f * 127.0f;
            double lbind0 = now_ms();
            bool bind_ok = true;
            for (int sl = 0; sl < 4; ++sl) {
                if (!ctx->fc_up4k[sl].bind_weight(wb[sl].mem, wb[sl].off)) { bind_ok = false; break; }
            }
            lin_bind_ms += now_ms() - lbind0;
            if (!bind_ok) {
                err = "NNAPI up bind failed";
                return false;
            }
            ctx->pool.run_n(4, [&](int tid) {
                if (tid >= 4) return;
                std::memcpy(ctx->fc_up4k[tid].si[0].ptr, y_q_img.data(), static_cast<size_t>(m_img) * D);
            });
            for (int j = 0; j < n_lin_chunks; ++j) {
                double tj0 = now_ms();
                double tnpu[4] = {};
                ctx->pool.run_n(8, [&](int tid) {
                    cpu_set_t saved_aff{};
                    bool aff_saved = false;
                    if (pass_affinity.valid && sched_getaffinity(0, sizeof(saved_aff), &saved_aff) == 0) {
                        const cpu_set_t& target = (tid < 4) ? pass_affinity.big : pass_affinity.little;
                        aff_saved = sched_setaffinity(0, sizeof(target), &target) == 0;
                    }
                    if (tid < 4) {
                        double tn = now_ms();
                        note_rc(ctx->fc_up4k[tid].run(j & 1));
                        tnpu[tid] += now_ms() - tn;
                    } else {
                        const int task = tid - 4;
                        if (j + 1 < n_lin_chunks) {
                            const int r0 = (j + 1) * static_cast<int>(m_img);
                            std::memcpy(ctx->fc_up4k[task].si[(j + 1) & 1].ptr,
                                y_q_img.data() + static_cast<size_t>(r0) * D,
                                static_cast<size_t>(m_img) * D);
                        }
                        const int c = j - 1;
                        if (c >= 0) {
                            const int hk = task & 1;
                            const int part = task >> 1;
                            const int a = (static_cast<int>(m_img) * part) / 2;
                            const int b = (static_cast<int>(m_img) * (part + 1)) / 2;
                            const int cnt = b - a;
                            const int r0 = c * static_cast<int>(m_img);
                            const int real = std::max(0, std::min(cnt, S - (r0 + a)));
                            const int8_t* hid = static_cast<const int8_t*>(ctx->fc_up4k[hk].so[c & 1].ptr);
                            const int8_t* gate = static_cast<const int8_t*>(ctx->fc_up4k[hk + 2].so[c & 1].ptr);
                            const float* hsc = lv.up_sc + hk * 4096;
                            const float* gsc = lv.up_sc + (hk + 2) * 4096;
                            std::vector<float> tmp(4096);
                            int8_t* dst_base = ws.dn_q_img[hk].data() + static_cast<size_t>(r0 + a) * 4096;
                            float* sx_base = ws.dn_sx_img[hk].data() + r0 + a;
                            for (int r = 0; r < cnt; ++r) {
                                if (r < real) {
                                    const int ra = r0 + a + r;
                                    const float ms = out_mul * y_sx_img[ra];
                                    moss_situ_quant_half_chunk_i8_row(
                                        hid + static_cast<size_t>(a + r) * 4096,
                                        gate + static_cast<size_t>(a + r) * 4096,
                                        hsc, gsc, ms,
                                        dst_base + static_cast<size_t>(r) * 4096,
                                        sx_base + r, tmp.data(), 4096);
                                } else {
                                    std::memset(dst_base + static_cast<size_t>(r) * 4096, 0, 4096);
                                }
                            }
                        }
                    }
                    if (aff_saved) {
                        sched_setaffinity(0, sizeof(saved_aff), &saved_aff);
                    }
                });
                for (int t = 0; t < 4; ++t) lin_npu_ms += tnpu[t];
                lin_cpu_ms += now_ms() - tj0;
                if (stage_failed()) break;
            }
            if (!stage_failed() && n_lin_chunks > 0) {
                const int c = n_lin_chunks - 1;
                double ttail0 = now_ms();
                ctx->pool.run_n(8, [&](int tid) {
                    const int hk = tid & 1;
                    const int part = tid >> 1;
                    const int a = (static_cast<int>(m_img) * part) / 4;
                    const int b = (static_cast<int>(m_img) * (part + 1)) / 4;
                    const int cnt = b - a;
                    const int r0 = c * static_cast<int>(m_img);
                    const int real = std::max(0, std::min(cnt, S - (r0 + a)));
                    const int8_t* hid = static_cast<const int8_t*>(ctx->fc_up4k[hk].so[c & 1].ptr);
                    const int8_t* gate = static_cast<const int8_t*>(ctx->fc_up4k[hk + 2].so[c & 1].ptr);
                    const float* hsc = lv.up_sc + hk * 4096;
                    const float* gsc = lv.up_sc + (hk + 2) * 4096;
                    std::vector<float> tmp(4096);
                    int8_t* dst_base = ws.dn_q_img[hk].data() + static_cast<size_t>(r0 + a) * 4096;
                    float* sx_base = ws.dn_sx_img[hk].data() + r0 + a;
                    for (int r = 0; r < cnt; ++r) {
                        if (r < real) {
                            const int ra = r0 + a + r;
                            const float ms = out_mul * y_sx_img[ra];
                            moss_situ_quant_half_chunk_i8_row(
                                hid + static_cast<size_t>(a + r) * 4096,
                                gate + static_cast<size_t>(a + r) * 4096,
                                hsc, gsc, ms,
                                dst_base + static_cast<size_t>(r) * 4096,
                                sx_base + r, tmp.data(), 4096);
                        } else {
                            std::memset(dst_base + static_cast<size_t>(r) * 4096, 0, 4096);
                        }
                    }
                });
                lin_cpu_ms += now_ms() - ttail0;
            }
            consume_weight_job(wjob);
        }
        if (stage_failed()) { stage_error(); return false; }
        lin_up_ms += now_ms() - tl2;
        lin_ms += now_ms() - tl2;
        if (li == 0) {
        }

        double tl3 = now_ms();
        {
            const int wjob = static_cast<int>(li) * 4 + 3;
            wait_weight_job(wjob);
            const int wbank = static_cast<int>(li & 1u);
            WeightBinding wb[2];
            for (int wi = 0; wi < 2; ++wi) wb[wi] = WeightBinding{ctx->w_dn[wbank][wi].mem, 0};
            const float out_mul = 12.0f * 127.0f;
            PipeSync syncs[FastDitCtx::kLinThreads];
            std::vector<std::mutex> chunk_mu(static_cast<size_t>(n_lin_chunks));
            std::vector<std::condition_variable> chunk_cv(static_cast<size_t>(n_lin_chunks));
            std::vector<uint8_t> chunk_h0(static_cast<size_t>(n_lin_chunks), 0);
            const int total_dn = 2 * n_lin_chunks;
            double lprof[FastDitCtx::kThreads][4] = {};
            ctx->pool.run_n(n_pipe_threads, [&](int tid) {
                const int widx = (tid < FastDitCtx::kLinThreads) ? tid : (tid - FastDitCtx::kLinThreads);
                const int j0 = (total_dn * widx) / FastDitCtx::kLinThreads;
                const int j1 = (total_dn * (widx + 1)) / FastDitCtx::kLinThreads;
                const int cnt = j1 - j0;
                const int phase_rot = (widx % 2);
                run_pipelined_worker(
                    tid, syncs[widx], ctx->fc_dn4k[widx], cnt, lprof[tid],
                    [&](int idx) -> WeightBinding {
                        int g = j0 + ((idx + phase_rot) % std::max(1, cnt));
                        int hk = g / n_lin_chunks;
                        return wb[hk];
                    },
                    [&](int idx, int, void* in_ptr) {
                        int g = j0 + ((idx + phase_rot) % std::max(1, cnt));
                        int hk = g / n_lin_chunks;
                        int j = g % n_lin_chunks;
                        int r0 = j * static_cast<int>(m_img);
                        std::memcpy(in_ptr, ws.dn_q_img[hk].data() + static_cast<size_t>(r0) * (FFN / 2), static_cast<size_t>(m_img) * (FFN / 2));
                    },
                    [&](int idx, int, const void* so_ptr) {
                        int g = j0 + ((idx + phase_rot) % std::max(1, cnt));
                        int hk = g / n_lin_chunks;
                        int j = g % n_lin_chunks;
                        int r0 = j * static_cast<int>(m_img);
                        int rows = std::min(static_cast<int>(m_img), S - r0);
                        const size_t cj = static_cast<size_t>(j);
                        if (hk == 0) {
                            {
                                std::lock_guard<std::mutex> lk(chunk_mu[cj]);
                                dequant_i8_add_gated_f32_neon(
                                    static_cast<const int8_t*>(so_ptr),
                                    lv.dn_sc, ws.dn_sx_img[hk].data() + r0, gate_f,
                                    x_inout + static_cast<size_t>(r0) * D,
                                    rows, D, out_mul);
                                chunk_h0[cj] = 1;
                            }
                            chunk_cv[cj].notify_all();
                        } else {
                            std::unique_lock<std::mutex> lk(chunk_mu[cj]);
                            chunk_cv[cj].wait(lk, [&]() { return chunk_h0[cj] != 0; });
                            dequant_i8_add_gated_f32_neon(
                                static_cast<const int8_t*>(so_ptr),
                                lv.dn_sc, ws.dn_sx_img[hk].data() + r0, gate_f,
                                x_inout + static_cast<size_t>(r0) * D,
                                rows, D, out_mul);
                        }
                    });
            });
            for (int t = 0; t < n_pipe_threads; ++t) {
                lin_cpu_ms += lprof[t][0];
                lin_npu_ms += lprof[t][1];
                lin_wait_ms += lprof[t][2];
                lin_bind_ms += lprof[t][3];
            }
            consume_weight_job(wjob);
        }
        if (stage_failed()) { stage_error(); return false; }
        lin_down_ms += now_ms() - tl3;
        lin_ms += now_ms() - tl3;

        if (ctx->evict_layers && li > 0) {
            void* prev_p = static_cast<uint8_t*>(ctx->map_ptr) + ctx->header_bytes + static_cast<uint64_t>(li - 1) * ctx->layer_stride;
            ::madvise(prev_p, static_cast<size_t>(ctx->layer_stride), MADV_DONTNEED);
        }
        if (cb) {
            cb(static_cast<int>(li + 1), static_cast<int>(ctx->num_layers), "NPU 层 " + std::to_string(li + 1) + "/42");
        }
    }

    std::atomic<int64_t> nan_cnt_atomic{0};
    ctx->pool.parallel_for(hw, 8, [&](int r0, int r1) {
        const uint32x4_t vexp = vdupq_n_u32(0x7F800000u);
        int64_t local_nans = 0;
        for (int r = r0; r < r1; ++r) {
            const uint32_t* up = reinterpret_cast<const uint32_t*>(x_inout + static_cast<size_t>(r) * D);
            int i = 0;
            for (; i + 4 <= D; i += 4) {
                uint32x4_t bad = vceqq_u32(vandq_u32(vld1q_u32(up + i), vexp), vexp);
                if (vmaxvq_u32(bad) != 0) {
                    local_nans += vaddvq_u32(vshrq_n_u32(bad, 31));
                }
            }
            for (; i < D; ++i) {
                if ((up[i] & 0x7F800000u) == 0x7F800000u) ++local_nans;
            }
        }
        nan_cnt_atomic.fetch_add(local_nans);
    });
    int64_t nan_cnt = nan_cnt_atomic.load();
    double total_ms = now_ms() - t_pass0;
    double clip_pct = tot_cnt > 0 ? (100.0 * static_cast<double>(clip_cnt) / static_cast<double>(tot_cnt)) : 0.0;
    double qkt_clip_pct = qkt_tot_cnt > 0 ? (100.0 * static_cast<double>(qkt_clip_cnt) / static_cast<double>(qkt_tot_cnt)) : 0.0;
    double pv_clip_pct = pv_tot_cnt > 0 ? (100.0 * static_cast<double>(pv_clip_cnt) / static_cast<double>(pv_tot_cnt)) : 0.0;
    char jbuf[1024];
    std::snprintf(
        jbuf, sizeof(jbuf),
        "{\"pass_ms\":%.1f,\"linear_ms\":%.1f,\"attn_ms\":%.1f,\"elem_ms\":%.1f,"
        "\"lin_qkv_ms\":%.1f,\"lin_o_ms\":%.1f,\"lin_up_ms\":%.1f,\"lin_down_ms\":%.1f,"
        "\"attn_prep_qk_ms\":%.1f,\"attn_prep_v_ms\":%.1f,\"attn_core_ms\":%.1f,"
        "\"attn_qkt_ms\":%.1f,\"attn_copy_ms\":%.1f,\"attn_softmax_ms\":%.1f,"
        "\"attn_pv_ms\":%.1f,\"attn_acc_ms\":%.1f,"
        "\"lin_npu_ms\":%.1f,\"lin_cpu_ms\":%.1f,\"lin_wait_ms\":%.1f,\"lin_bind_ms\":%.1f,"
        "\"lin_waitw_ms\":%.1f,\"pools_ms\":%.1f,"
        "\"clip_pct\":%.3f,\"qkt_clip_pct\":%.3f,\"pv_clip_pct\":%.3f,"
        "\"zc_mode\":0,\"nan\":%lld,\"seq\":%d}",
        total_ms, lin_ms, attn_ms, elem_ms,
        lin_qkv_ms, lin_o_ms, lin_up_ms, lin_down_ms,
        attn_prep_qk_ms, attn_prep_v_ms, attn_core_ms,
        attn_qkt_ms, attn_copy_ms, attn_softmax_ms,
        attn_pv_ms, attn_acc_ms,
        lin_npu_ms, lin_cpu_ms, lin_wait_ms, lin_bind_ms,
        lin_waitw_ms, pools_ms,
        clip_pct, qkt_clip_pct, pv_clip_pct,
        static_cast<long long>(nan_cnt), S);
    summary_json = jbuf;
    __android_log_print(ANDROID_LOG_INFO, "at2i_fast_dit", "pass done %s", jbuf);
    return true;
}

}

