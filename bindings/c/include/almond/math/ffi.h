#pragma once

#if defined(_WIN32)
#if defined(ALMOND_MATH_FFI_BUILD)
#define ALMOND_MATH_FFI_API __declspec(dllexport)
#else
#define ALMOND_MATH_FFI_API __declspec(dllimport)
#endif
#else
#define ALMOND_MATH_FFI_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

ALMOND_MATH_FFI_API double almond_math_add(double lhs, double rhs);

#ifdef __cplusplus
}
#endif
