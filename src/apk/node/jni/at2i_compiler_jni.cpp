#include "at2i_compiler_core.hpp"

#include <atomic>
#include <jni.h>
#include <string>

namespace {

std::atomic<bool> g_cancel{false};

std::string jstr_to_utf8(JNIEnv* env, jstring s) {
    if (s == nullptr) {
        return "";
    }
    const char* chars = env->GetStringUTFChars(s, nullptr);
    if (chars == nullptr) {
        return "";
    }
    std::string out(chars);
    env->ReleaseStringUTFChars(s, chars);
    return out;
}

at2i::ProgressFn make_cb(JNIEnv* env, jobject listener) {
    if (listener == nullptr) {
        return nullptr;
    }
    jclass cls = env->GetObjectClass(listener);
    jmethodID mid = env->GetMethodID(cls, "onProgress", "(JJLjava/lang/String;)V");
    env->DeleteLocalRef(cls);
    if (mid == nullptr) {
        return nullptr;
    }
    return [env, listener, mid](int64_t done, int64_t total, const std::string& msg) {
        jstring jmsg = env->NewStringUTF(msg.c_str());
        env->CallVoidMethod(listener, mid, static_cast<jlong>(done), static_cast<jlong>(total), jmsg);
        if (env->ExceptionCheck()) {
            env->ExceptionClear();
        }
        env->DeleteLocalRef(jmsg);
    };
}

}

extern "C" {

JNIEXPORT void JNICALL
Java_com_at2i_node_vk_NativeCompiler_nativeResetCancel(JNIEnv*, jclass) {
    g_cancel.store(false);
}

JNIEXPORT void JNICALL
Java_com_at2i_node_vk_NativeCompiler_nativeCancel(JNIEnv*, jclass) {
    g_cancel.store(true);
}

JNIEXPORT jstring JNICALL
Java_com_at2i_node_vk_NativeCompiler_nativeInspectFd(
    JNIEnv* env,
    jclass,
    jint fd,
    jstring displayName,
    jlong knownSize) {
    std::string name = jstr_to_utf8(env, displayName);
    std::string res = at2i::inspect_safetensors_fd(static_cast<int>(fd), name, static_cast<int64_t>(knownSize));
    return env->NewStringUTF(res.c_str());
}

JNIEXPORT jstring JNICALL
Java_com_at2i_node_vk_NativeCompiler_nativeCompilePteFd(
    JNIEnv* env,
    jclass,
    jint srcFd,
    jstring at2tGzPath,
    jstring outPtePath,
    jint layerBase,
    jstring prefixOverride,
    jboolean hasConvrotOverride,
    jboolean forceConvrot,
    jint convrotGsOverride,
    jobject listener) {
    std::string err;
    bool ok = at2i::compile_pte_from_fd(
        static_cast<int>(srcFd),
        jstr_to_utf8(env, at2tGzPath),
        jstr_to_utf8(env, outPtePath),
        static_cast<int>(layerBase),
        jstr_to_utf8(env, prefixOverride),
        hasConvrotOverride == JNI_TRUE,
        forceConvrot == JNI_TRUE,
        static_cast<int>(convrotGsOverride),
        make_cb(env, listener),
        &g_cancel,
        err);
    return env->NewStringUTF(ok ? "" : (err.empty() ? "compile failed" : err.c_str()));
}

JNIEXPORT jstring JNICALL
Java_com_at2i_node_vk_NativeCompiler_nativeCompileEmbedBinFd(
    JNIEnv* env,
    jclass,
    jint srcFd,
    jstring outBinPath,
    jstring embedPrefixOverride,
    jboolean hasConvrotOverride,
    jboolean forceConvrot,
    jint convrotGsOverride,
    jobject listener) {
    std::string err;
    bool ok = at2i::compile_embed_bin_fd(
        static_cast<int>(srcFd),
        jstr_to_utf8(env, outBinPath),
        jstr_to_utf8(env, embedPrefixOverride),
        hasConvrotOverride == JNI_TRUE,
        forceConvrot == JNI_TRUE,
        static_cast<int>(convrotGsOverride),
        make_cb(env, listener),
        &g_cancel,
        err);
    return env->NewStringUTF(ok ? "" : (err.empty() ? "embed compile failed" : err.c_str()));
}

JNIEXPORT jstring JNICALL
Java_com_at2i_node_vk_NativeCompiler_nativeCompileVaeBnFd(
    JNIEnv* env,
    jclass,
    jint srcFd,
    jstring outBinPath,
    jstring vaePrefixOverride) {
    std::string err;
    bool ok = at2i::compile_vae_bn_fd(
        static_cast<int>(srcFd),
        jstr_to_utf8(env, outBinPath),
        jstr_to_utf8(env, vaePrefixOverride),
        err);
    return env->NewStringUTF(ok ? "" : (err.empty() ? "vae bn failed" : err.c_str()));
}

JNIEXPORT jstring JNICALL
Java_com_at2i_node_vk_NativeCompiler_nativeRepackDit(
    JNIEnv* env,
    jclass,
    jstring srcPtePath,
    jstring srcAt2tGz,
    jstring dstAt2tGz,
    jstring dstPtePath,
    jobject listener) {
    std::string err;
    bool ok = at2i::repack_dit_resolution(
        jstr_to_utf8(env, srcPtePath),
        jstr_to_utf8(env, srcAt2tGz),
        jstr_to_utf8(env, dstAt2tGz),
        jstr_to_utf8(env, dstPtePath),
        make_cb(env, listener),
        &g_cancel,
        err);
    return env->NewStringUTF(ok ? "" : (err.empty() ? "repack failed" : err.c_str()));
}

JNIEXPORT jstring JNICALL
Java_com_at2i_node_vk_NativeCompiler_nativeCompilePteWithLorasFd(
    JNIEnv* env,
    jclass,
    jint srcFd,
    jstring at2tGzPath,
    jstring outPtePath,
    jint layerBase,
    jstring prefixOverride,
    jboolean hasConvrotOverride,
    jboolean forceConvrot,
    jint convrotGsOverride,
    jintArray loraFds,
    jfloatArray loraStrengths,
    jobject listener) {
    std::vector<at2i::LoraSpec> loras;
    if (loraFds != nullptr && loraStrengths != nullptr) {
        jsize nf = env->GetArrayLength(loraFds);
        jsize ns = env->GetArrayLength(loraStrengths);
        jsize n = nf < ns ? nf : ns;
        if (n > 0) {
            jint* fds = env->GetIntArrayElements(loraFds, nullptr);
            jfloat* strs = env->GetFloatArrayElements(loraStrengths, nullptr);
            for (jsize i = 0; i < n; ++i) {
                at2i::LoraSpec sp;
                sp.fd = static_cast<int>(fds[i]);
                sp.strength = static_cast<float>(strs[i]);
                loras.push_back(sp);
            }
            env->ReleaseIntArrayElements(loraFds, fds, JNI_ABORT);
            env->ReleaseFloatArrayElements(loraStrengths, strs, JNI_ABORT);
        }
    }
    std::string err;
    bool ok = at2i::compile_pte_with_loras_fd(
        static_cast<int>(srcFd),
        jstr_to_utf8(env, at2tGzPath),
        jstr_to_utf8(env, outPtePath),
        static_cast<int>(layerBase),
        jstr_to_utf8(env, prefixOverride),
        hasConvrotOverride == JNI_TRUE,
        forceConvrot == JNI_TRUE,
        static_cast<int>(convrotGsOverride),
        loras,
        make_cb(env, listener),
        &g_cancel,
        err);
    return env->NewStringUTF(ok ? "" : (err.empty() ? "compile with loras failed" : err.c_str()));
}

JNIEXPORT jstring JNICALL
Java_com_at2i_node_vk_NativeCompiler_nativeCompileDitLoraFromPte(
    JNIEnv* env,
    jclass,
    jstring basePtePath,
    jstring at2tGzPath,
    jstring outPtePath,
    jint layerBase,
    jintArray loraFds,
    jfloatArray loraStrengths,
    jobject listener) {
    std::vector<at2i::LoraSpec> loras;
    if (loraFds != nullptr && loraStrengths != nullptr) {
        jsize nf = env->GetArrayLength(loraFds);
        jsize ns = env->GetArrayLength(loraStrengths);
        jsize n = nf < ns ? nf : ns;
        if (n > 0) {
            jint* fds = env->GetIntArrayElements(loraFds, nullptr);
            jfloat* strs = env->GetFloatArrayElements(loraStrengths, nullptr);
            for (jsize i = 0; i < n; ++i) {
                at2i::LoraSpec sp;
                sp.fd = static_cast<int>(fds[i]);
                sp.strength = static_cast<float>(strs[i]);
                loras.push_back(sp);
            }
            env->ReleaseIntArrayElements(loraFds, fds, JNI_ABORT);
            env->ReleaseFloatArrayElements(loraStrengths, strs, JNI_ABORT);
        }
    }
    std::string err;
    bool ok = at2i::compile_dit_lora_from_pte(
        jstr_to_utf8(env, basePtePath),
        jstr_to_utf8(env, at2tGzPath),
        jstr_to_utf8(env, outPtePath),
        static_cast<int>(layerBase),
        loras,
        make_cb(env, listener),
        &g_cancel,
        err);
    return env->NewStringUTF(ok ? "" : (err.empty() ? "lora overlay compile failed" : err.c_str()));
}

JNIEXPORT jstring JNICALL
Java_com_at2i_node_vk_NativeCompiler_nativeCompileDitLoraBypassFromPte(
    JNIEnv* env,
    jclass,
    jstring basePtePath,
    jstring baseAt2tGzPath,
    jstring loraAt2tGzPath,
    jstring outPtePath,
    jint layerBase,
    jintArray loraFds,
    jfloatArray loraStrengths,
    jobject listener) {
    std::vector<at2i::LoraSpec> loras;
    if (loraFds != nullptr && loraStrengths != nullptr) {
        jsize nf = env->GetArrayLength(loraFds);
        jsize ns = env->GetArrayLength(loraStrengths);
        jsize n = nf < ns ? nf : ns;
        if (n > 0) {
            jint* fds = env->GetIntArrayElements(loraFds, nullptr);
            jfloat* strs = env->GetFloatArrayElements(loraStrengths, nullptr);
            for (jsize i = 0; i < n; ++i) {
                at2i::LoraSpec sp;
                sp.fd = static_cast<int>(fds[i]);
                sp.strength = static_cast<float>(strs[i]);
                loras.push_back(sp);
            }
            env->ReleaseIntArrayElements(loraFds, fds, JNI_ABORT);
            env->ReleaseFloatArrayElements(loraStrengths, strs, JNI_ABORT);
        }
    }
    std::string err;
    bool ok = at2i::compile_dit_lora_bypass_from_pte(
        jstr_to_utf8(env, basePtePath),
        jstr_to_utf8(env, baseAt2tGzPath),
        jstr_to_utf8(env, loraAt2tGzPath),
        jstr_to_utf8(env, outPtePath),
        static_cast<int>(layerBase),
        loras,
        make_cb(env, listener),
        &g_cancel,
        err);
    return env->NewStringUTF(ok ? "" : (err.empty() ? "lora bypass compile failed" : err.c_str()));
}

JNIEXPORT jstring JNICALL
Java_com_at2i_node_vk_NativeCompiler_nativeCompileDitW8CacheFd(
    JNIEnv* env,
    jclass,
    jint srcFd,
    jstring outW8Path,
    jintArray loraFds,
    jfloatArray loraStrengths,
    jobject listener) {
    std::vector<at2i::LoraSpec> loras;
    if (loraFds != nullptr && loraStrengths != nullptr) {
        jsize nf = env->GetArrayLength(loraFds);
        jsize ns = env->GetArrayLength(loraStrengths);
        jsize n = nf < ns ? nf : ns;
        if (n > 0) {
            jint* fds = env->GetIntArrayElements(loraFds, nullptr);
            jfloat* strs = env->GetFloatArrayElements(loraStrengths, nullptr);
            for (jsize i = 0; i < n; ++i) {
                at2i::LoraSpec sp;
                sp.fd = static_cast<int>(fds[i]);
                sp.strength = static_cast<float>(strs[i]);
                loras.push_back(sp);
            }
            env->ReleaseIntArrayElements(loraFds, fds, JNI_ABORT);
            env->ReleaseFloatArrayElements(loraStrengths, strs, JNI_ABORT);
        }
    }
    std::string err;
    bool ok = at2i::compile_dit_w8_cache_from_fd(
        static_cast<int>(srcFd),
        jstr_to_utf8(env, outW8Path),
        loras,
        make_cb(env, listener),
        &g_cancel,
        err);
    return env->NewStringUTF(ok ? "" : (err.empty() ? "w8 cache compile failed" : err.c_str()));
}

JNIEXPORT jstring JNICALL
Java_com_at2i_node_vk_NativeCompiler_nativeRepackQuant(
    JNIEnv* env,
    jclass,
    jstring srcPtePath,
    jstring srcAt2tGz,
    jstring dstAt2tGz,
    jstring dstPtePath,
    jobject listener) {
    std::string err;
    bool ok = at2i::repack_quant(
        jstr_to_utf8(env, srcPtePath),
        jstr_to_utf8(env, srcAt2tGz),
        jstr_to_utf8(env, dstAt2tGz),
        jstr_to_utf8(env, dstPtePath),
        make_cb(env, listener),
        &g_cancel,
        err);
    return env->NewStringUTF(ok ? "" : (err.empty() ? "repack quant failed" : err.c_str()));
}

JNIEXPORT jstring JNICALL
Java_com_at2i_node_vk_NativeCompiler_nativeSha256Fd(
    JNIEnv* env,
    jclass,
    jint fd,
    jobject listener) {
    std::string err;
    std::string hex = at2i::sha256_fd(static_cast<int>(fd), make_cb(env, listener), &g_cancel, err);
    if (hex.empty()) {
        return env->NewStringUTF(("ERR:" + err).c_str());
    }
    return env->NewStringUTF(hex.c_str());
}

}
