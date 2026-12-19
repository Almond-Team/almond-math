#include <immintrin.h>

#include "kernels.hpp"
namespace batch_lab
{
	namespace
	{
		struct Float
		{
			struct Packet
			{
				__m128 raw;
				friend auto operator+(Packet a, Packet b) -> Packet
				{
					return {_mm_add_ps(a.raw, b.raw)};
				}
				friend auto operator-(Packet a, Packet b) -> Packet
				{
					return {_mm_sub_ps(a.raw, b.raw)};
				}
				friend auto operator*(Packet a, Packet b) -> Packet
				{
					return {_mm_mul_ps(a.raw, b.raw)};
				}
				friend auto operator/(Packet a, Packet b) -> Packet
				{
					return {_mm_div_ps(a.raw, b.raw)};
				}
				friend auto operator<(Packet a, Packet b) -> Packet
				{
					return {_mm_cmplt_ps(a.raw, b.raw)};
				}
			};
			static constexpr std::size_t width = 4;
			static auto load(const float* p) -> Packet
			{
				return {_mm_loadu_ps(p)};
			}
			static void store(float* p, Packet x)
			{
				_mm_storeu_ps(p, x.raw);
			}
			static auto splat(float x) -> Packet
			{
				return {_mm_set1_ps(x)};
			}
			static auto sqrt(Packet x) -> Packet
			{
				return {_mm_sqrt_ps(x.raw)};
			}
			static auto abs(Packet x) -> Packet
			{
				return {_mm_andnot_ps(_mm_set1_ps(-0.0F), x.raw)};
			}
			static auto max(Packet x, Packet y) -> Packet
			{
				return {_mm_max_ps(x.raw, y.raw)};
			}
			static auto inverse(Packet x) -> Packet
			{
				return Packet{_mm_rsqrt_ps(x.raw)};
			}
			static auto pick(Packet m, Packet x, Packet y) -> Packet
			{
				return {_mm_or_ps(_mm_and_ps(m.raw, x.raw), _mm_andnot_ps(m.raw, y.raw))};
			}
		};
		struct Double
		{
			struct Packet
			{
				__m128d raw;
				friend auto operator+(Packet a, Packet b) -> Packet
				{
					return {_mm_add_pd(a.raw, b.raw)};
				}
				friend auto operator-(Packet a, Packet b) -> Packet
				{
					return {_mm_sub_pd(a.raw, b.raw)};
				}
				friend auto operator*(Packet a, Packet b) -> Packet
				{
					return {_mm_mul_pd(a.raw, b.raw)};
				}
				friend auto operator/(Packet a, Packet b) -> Packet
				{
					return {_mm_div_pd(a.raw, b.raw)};
				}
				friend auto operator<(Packet a, Packet b) -> Packet
				{
					return {_mm_cmplt_pd(a.raw, b.raw)};
				}
			};
			static constexpr std::size_t width = 2;
			static auto load(const double* p) -> Packet
			{
				return {_mm_loadu_pd(p)};
			}
			static void store(double* p, Packet x)
			{
				_mm_storeu_pd(p, x.raw);
			}
			static auto splat(double x) -> Packet
			{
				return {_mm_set1_pd(x)};
			}
			static auto sqrt(Packet x) -> Packet
			{
				return {_mm_sqrt_pd(x.raw)};
			}
			static auto abs(Packet x) -> Packet
			{
				return {_mm_andnot_pd(_mm_set1_pd(-0.0), x.raw)};
			}
			static auto max(Packet x, Packet y) -> Packet
			{
				return {_mm_max_pd(x.raw, y.raw)};
			}
			static auto inverse(Packet x) -> Packet
			{
				return splat(1.0) / sqrt(x);
			}
			static auto pick(Packet m, Packet x, Packet y) -> Packet
			{
				return {_mm_or_pd(_mm_and_pd(m.raw, x.raw), _mm_andnot_pd(m.raw, y.raw))};
			}
		};
	} // namespace
	auto sse2() -> Path
	{
		return {"sse2", Float::width, dispatch<Float, Double, float>, dispatch<Double, Double, double>, true};
	}
} // namespace batch_lab
