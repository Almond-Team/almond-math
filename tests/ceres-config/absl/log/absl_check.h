#pragma once
#include <stdexcept>
// The standalone Ceres grid header uses only these two precondition checks.
#define ABSL_CHECK_GE(a, b)                                                                                            \
	do                                                                                                                 \
	{                                                                                                                  \
		if (!((a) >= (b)))                                                                                             \
			throw std::invalid_argument("Ceres grid dimension");                                                       \
	}                                                                                                                  \
	while (false)
#define ABSL_CHECK_LT(a, b)                                                                                            \
	do                                                                                                                 \
	{                                                                                                                  \
		if (!((a) < (b)))                                                                                              \
			throw std::invalid_argument("Ceres grid extent");                                                          \
	}                                                                                                                  \
	while (false)
