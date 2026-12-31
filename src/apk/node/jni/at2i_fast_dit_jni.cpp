#include "at2i_fast_dit.hpp"

#include <atomic>
#include <cstdlib>
#include <jni.h>
#include <string>

namespace {

std::atomic<bool> g_fast_cancel{false};

std::string jstr_to_utf8(JNIEnv* env, jstring s) {
    if (s == nullptr) return "";
    const char* chars = env->GetStringUTFChars(s, nullptr);
    if (chars == nullptr) return "";
    std::string out(chars);
    env->ReleaseStringUTFChars(s, chars);
    return out;
}

}

extern "C" {

JNIEXPORT jboolean JNICALL
Java_com_at2i_node_vk_NativeFastDit_nativeIsAvailable(JNIEnv*, jclass) {
    return at2i::fast_dit_is_available() ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jobject JNICALL
Java_com_at2i_node_vk_NativeFastDit_nativeAllocDirect(JNIEnv* env, jclass, jlong bytes) {
    if (bytes <= 0) {
        return nullptr;
    }
    void* ptr = std::calloc(1, static_cast<size_t>(bytes));
    if (!ptr) {
        return nullptr;
    }
    jobject buf = env->NewDirectByteBuffer(ptr, bytes);
    if (!buf) {
        std::free(ptr);
        return nullptr;
    }
    return buf;
}

JNIEXPORT void JNICALL
Java_com_at2i_node_vk_NativeFastDit_nativeFreeDirect(JNIEnv* env, jclass, jobject buf) {
    if (!buf) {
        return;
    }
    void* ptr = env->GetDirectBufferAddress(buf);
    if (ptr) {
        std::free(ptr);
    }
}

JNIEXPORT void JNICALL
Java_com_at2i_node_vk_NativeFastDit_nativeResetCancel(JNIEnv*, jclass) {
    g_fast_cancel.store(false);
}

JNIEXPORT void JNICALL
Java_com_at2i_node_vk_NativeFastDit_nativeCancel(JNIEnv*, jclass) {
    g_fast_cancel.store(true);
}

JNIEXPORT jlong JNICALL
Java_com_at2i_node_vk_NativeFastDit_nativeOpen(JNIEnv* env, jclass, jstring w8Path) {
    std::string err;
    int64_t h = at2i::fast_dit_open(jstr_to_utf8(env, w8Path), err);
    return static_cast<jlong>(h);
}

JNIEXPORT void JNICALL
Java_com_at2i_node_vk_NativeFastDit_nativeClose(JNIEnv*, jclass, jlong handle) {
    at2i::fast_dit_close(static_cast<int64_t>(handle));
}

JNIEXPORT jstring JNICALL
Java_com_at2i_node_vk_NativeFastDit_nativeSwitchWeights(JNIEnv* env, jclass, jlong handle, jstring w8Path) {
    std::string err;
    bool ok = at2i::fast_dit_switch_weights(
        static_cast<int64_t>(handle),
        jstr_to_utf8(env, w8Path),
        err);
    if (!ok) {
        std::string msg = "ERR:" + (err.empty() ? "fast dit switch weights failed" : err);
        return env->NewStringUTF(msg.c_str());
    }
    return env->NewStringUTF("OK");
}

JNIEXPORT jstring JNICALL
Java_com_at2i_node_vk_NativeFastDit_nativePrepare(JNIEnv* env, jclass, jlong handle, jint hw, jint validText) {
    std::string err;
    bool ok = at2i::fast_dit_prepare(
        static_cast<int64_t>(handle),
        static_cast<int>(hw),
        static_cast<int>(validText),
        err);
    if (!ok) {
        std::string msg = "ERR:" + (err.empty() ? "fast dit prepare failed" : err);
        return env->NewStringUTF(msg.c_str());
    }
    return env->NewStringUTF("OK");
}

JNIEXPORT jstring JNICALL
Java_com_at2i_node_vk_NativeFastDit_nativeRunPass(
    JNIEnv* env,
    jclass,
    jlong handle,
    jobject xDirectBuf,
    jfloatArray ropeArr,
    jobject modDirectBuf,
    jint hw,
    jint validText,
    jobject listener) {
    float* x_ptr = static_cast<float*>(env->GetDirectBufferAddress(xDirectBuf));
    float* mod_ptr = static_cast<float*>(env->GetDirectBufferAddress(modDirectBuf));
    if (!x_ptr || !mod_ptr || !ropeArr) {
        return env->NewStringUTF("ERR:null buffer");
    }
    jfloat* rope_ptr = env->GetFloatArrayElements(ropeArr, nullptr);
    if (!rope_ptr) {
        return env->NewStringUTF("ERR:null rope");
    }

    at2i::FastDitProgressFn cb = nullptr;
    if (listener != nullptr) {
        jclass cls = env->GetObjectClass(listener);
        jmethodID mid = env->GetMethodID(cls, "onProgress", "(IILjava/lang/String;)V");
        env->DeleteLocalRef(cls);
        if (mid != nullptr) {
            cb = [env, listener, mid](int done, int total, const std::string& msg) {
                jstring jmsg = env->NewStringUTF(msg.c_str());
                env->CallVoidMethod(listener, mid, static_cast<jint>(done), static_cast<jint>(total), jmsg);
                if (env->ExceptionCheck()) env->ExceptionClear();
                env->DeleteLocalRef(jmsg);
            };
        }
    }

    std::string summary;
    std::string err;
    bool ok = at2i::fast_dit_run_pass(
        static_cast<int64_t>(handle),
        x_ptr,
        rope_ptr,
        mod_ptr,
        static_cast<int>(hw),
        static_cast<int>(validText),
        &g_fast_cancel,
        cb,
        summary,
        err);
    env->ReleaseFloatArrayElements(ropeArr, rope_ptr, JNI_ABORT);
    if (!ok) {
        std::string msg = "ERR:" + (err.empty() ? "fast dit pass failed" : err);
        return env->NewStringUTF(msg.c_str());
    }
    return env->NewStringUTF(summary.c_str());
}

}
