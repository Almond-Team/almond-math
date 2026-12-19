#include <cstring>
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
				__m256 raw;
				friend auto operator+(Packet a, Packet b) -> Packet
				{
					return {_mm256_add_ps(a.raw, b.raw)};
				}
				friend auto operator-(Packet a, Packet b) -> Packet
				{
					return {_mm256_sub_ps(a.raw, b.raw)};
				}
				friend auto operator*(Packet a, Packet b) -> Packet
				{
					return {_mm256_mul_ps(a.raw, b.raw)};
				}
				friend auto operator/(Packet a, Packet b) -> Packet
				{
					return {_mm256_div_ps(a.raw, b.raw)};
				}
				friend auto operator<(Packet a, Packet b) -> Packet
				{
					return {_mm256_cmp_ps(a.raw, b.raw, _CMP_LT_OQ)};
				}
			};
			static constexpr std::size_t width = 8;
			static auto load(const float* p) -> Packet
			{
				return {_mm256_loadu_ps(p)};
			}
			static void store(float* p, Packet x)
			{
				_mm256_storeu_ps(p, x.raw);
			}
			static auto splat(float x) -> Packet
			{
				return {_mm256_set1_ps(x)};
			}
			static auto sqrt(Packet x) -> Packet
			{
				return {_mm256_sqrt_ps(x.raw)};
			}
			static auto abs(Packet x) -> Packet
			{
				return {_mm256_andnot_ps(_mm256_set1_ps(-0.0F), x.raw)};
			}
			static auto max(Packet x, Packet y) -> Packet
			{
				return {_mm256_max_ps(x.raw, y.raw)};
			}
			static auto inverse(Packet x) -> Packet
			{
				return Packet{_mm256_rsqrt_ps(x.raw)};
			}
			static auto pick(Packet m, Packet x, Packet y) -> Packet
			{
				return {_mm256_or_ps(_mm256_and_ps(m.raw, x.raw), _mm256_andnot_ps(m.raw, y.raw))};
			}
		};
		struct Double
		{
			struct Packet
			{
				__m256d raw;
				friend auto operator+(Packet a, Packet b) -> Packet
				{
					return {_mm256_add_pd(a.raw, b.raw)};
				}
				friend auto operator-(Packet a, Packet b) -> Packet
				{
					return {_mm256_sub_pd(a.raw, b.raw)};
				}
				friend auto operator*(Packet a, Packet b) -> Packet
				{
					return {_mm256_mul_pd(a.raw, b.raw)};
				}
				friend auto operator/(Packet a, Packet b) -> Packet
				{
					return {_mm256_div_pd(a.raw, b.raw)};
				}
				friend auto operator<(Packet a, Packet b) -> Packet
				{
					return {_mm256_cmp_pd(a.raw, b.raw, _CMP_LT_OQ)};
				}
			};
			static constexpr std::size_t width = 4;
			static auto load(const double* p) -> Packet
			{
				return {_mm256_loadu_pd(p)};
			}
			static void store(double* p, Packet x)
			{
				_mm256_storeu_pd(p, x.raw);
			}
			static auto splat(double x) -> Packet
			{
				return {_mm256_set1_pd(x)};
			}
			static auto sqrt(Packet x) -> Packet
			{
				return {_mm256_sqrt_pd(x.raw)};
			}
			static auto abs(Packet x) -> Packet
			{
				return {_mm256_andnot_pd(_mm256_set1_pd(-0.0), x.raw)};
			}
			static auto max(Packet x, Packet y) -> Packet
			{
				return {_mm256_max_pd(x.raw, y.raw)};
			}
			static auto inverse(Packet x) -> Packet
			{
				return splat(1.0) / sqrt(x);
			}
			static auto pick(Packet m, Packet x, Packet y) -> Packet
			{
				return {_mm256_or_pd(_mm256_and_pd(m.raw, x.raw), _mm256_andnot_pd(m.raw, y.raw))};
			}
		};
		// Two widened halves preserve all input bits before rounding. Combine eight
		// independent words with AVX2 so integer packing does not rely on the vectorizer.
		auto quantize(__m128 four, __m256d scale) -> __m128i
		{
			const auto scaled = _mm256_mul_pd(_mm256_cvtps_pd(four), scale);
			return _mm256_cvttpd_epi32(_mm256_round_pd(scaled, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
		}
		void execute_float(Job job, const Work<float>& work)
		{
			if (job < Job::unorm8)
				return dispatch<Float, Double, float>(job, work);
			const unsigned bits = job == Job::unorm8 || job == Job::snorm8 ? 8U : 16U;
			const bool sign = job == Job::snorm8 || job == Job::snorm16;
			const auto mask = (1U << bits) - 1;
			const auto scale = _mm256_set1_pd(static_cast<double>(sign ? mask / 2 : mask));
			const auto max = _mm256_set1_ps(std::numeric_limits<float>::max());
			const auto lower = _mm256_set1_ps(sign ? -1.f : 0.f);
			const auto one = _mm256_set1_ps(1.f);
			std::size_t i = 0;
			for (; work.count - i >= 8; i += 8)
			{
				auto valid = one;
				auto words = _mm256_setzero_si256();
				for (unsigned k = 0; k < 32 / bits; ++k)
				{
					const auto raw = _mm256_loadu_ps(work.input[k] + i);
					const auto magnitude = _mm256_andnot_ps(_mm256_set1_ps(-0.f), raw);
					valid = _mm256_and_ps(valid, _mm256_cmp_ps(magnitude, max, _CMP_LE_OQ));
					const auto clipped = _mm256_min_ps(one, _mm256_max_ps(raw, lower));
					const auto lo = quantize(_mm256_castps256_ps128(clipped), scale);
					const auto hi = quantize(_mm256_extractf128_ps(clipped, 1), scale);
					const auto q = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
					const auto field = _mm256_and_si256(q, _mm256_set1_epi32(static_cast<int>(mask)));
					words =
						_mm256_or_si256(words, _mm256_sllv_epi32(field, _mm256_set1_epi32(static_cast<int>(k * bits))));
				}
				std::memcpy(work.words + i, &words, sizeof(words));
				_mm256_storeu_ps(work.output[0] + i, valid);
			}
			for (; i < work.count; ++i)
				pack<Scalar<double>>(work, i, bits, sign);
		}
	} // namespace
	auto avx2() -> Path
	{
		return {"avx2", Float::width, execute_float, dispatch<Double, Double, double>, true, Float::width};
	}
} // namespace batch_lab
