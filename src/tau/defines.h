#pragma once

#include <math.h>
#include <stddef.h>
#include <stdint.h>

using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;

using i8 = int8_t;
using i16 = int16_t;
using i32 = int32_t;
using i64 = int64_t;

using f32 = float;
using f64 = double;

#if defined(WIN32) || defined(_WIN32) || defined(__WIN32__)
    #define TAU_PLATFORM_WIN 1
    #ifndef _WIN64
        #error "Only 64-Bit Windows is supported."
    #endif

#elif defined(__linux__) || defined(__gnu_linux__)
    #define TAU_PLATFORM_LINUX 1

#else
    #error "Only Windows and Linux are supported."
#endif

#if defined(TAU_STATIC_LINK)
    #define TAU_ENGINE_API
    #define TAU_GAME_API
#elif defined(TAU_PLATFORM_WIN)
    #if defined(TAU_ENGINE_EXPORT)
        #define TAU_ENGINE_API __declspec(dllexport)
    #else
        #define TAU_ENGINE_API __declspec(dllimport)
    #endif
    #if defined(TAU_GAME_EXPORT)
        #define TAU_GAME_API __declspec(dllexport)
    #else
        #define TAU_GAME_API __declspec(dllimport)
    #endif
#elif defined(__GNUC__) || defined(__clang__)
    #define TAU_ENGINE_API __attribute__((visibility("default")))
    #define TAU_GAME_API __attribute__((visibility("default")))
#else
    #define TAU_ENGINE_API
    #define TAU_GAME_API
#endif

#ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
#endif
// token pasting after expansion: unique registrar names from __COUNTER__
#define TAU_CAT_INNER(a, b) a##b
#define TAU_CAT(a, b) TAU_CAT_INNER(a, b)
