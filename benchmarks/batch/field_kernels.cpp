#include "field_kernels.hpp"

namespace field_lab
{
// Observations, channels and states are separate contiguous planes.
// The scalar object uses identical loop order without vectorization.
#ifdef ALMOND_FIELD_SCALAR
#define FIELD_NAME scalar
#if defined(__clang__)
#define FIELD_LOOP _Pragma("clang loop vectorize(disable) interleave(disable)")
#else
#define FIELD_LOOP __pragma(loop(no_vector))
#endif
#else
#define FIELD_NAME planes
#define FIELD_LOOP
#endif
	void FIELD_NAME(Operation op, const double* __restrict x, double* __restrict y, const double* gain, std::size_t n)
	{
		if (op == Operation::sh || op == Operation::psh)
		{
			const auto width = op == Operation::sh ? 16uz : 56uz;
			for (std::size_t k = 0; k < width; ++k)
			{
				FIELD_LOOP
				for (std::size_t j = 0; j < n; ++j)
					y[k * n + j] = x[k * n + j] * gain[k];
			}
		}
		else if (op == Operation::markov)
		{
			FIELD_LOOP
			for (std::size_t j = 0; j < n; ++j)
				y[j] = x[n + j] >= (x[j] == 0 ? .9 : .2) ? 1. : 0.;
		}
		else if (op == Operation::mean)
		{
			FIELD_LOOP
			for (std::size_t j = 0; j < n; ++j)
				y[j] = x[j] * gain[0];
			for (std::size_t k = 1; k < 16; ++k)
			{
				FIELD_LOOP
				for (std::size_t j = 0; j < n; ++j)
					y[j] += x[k * n + j] * gain[k];
			}
		}
		else
		{
			for (std::size_t k = 0; k < 8; ++k)
			{
				auto r = (k + 1) % 8;
				FIELD_LOOP
				for (std::size_t j = 0; j < n; ++j)
					y[(k + 8) * n + j] = x[(2 * k + 1) * n + j] - .5 * (x[2 * k * n + j] + x[2 * r * n + j]);
			}
			for (std::size_t k = 0; k < 8; ++k)
			{
				auto l = (k + 7) % 8;
				FIELD_LOOP
				for (std::size_t j = 0; j < n; ++j)
					y[k * n + j] = x[2 * k * n + j] + .25 * (y[(8 + l) * n + j] + y[(8 + k) * n + j]);
			}
		}
	}
#undef FIELD_NAME
#undef FIELD_LOOP
} // namespace field_lab
