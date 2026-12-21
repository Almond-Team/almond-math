#include <algorithm>
#include <array>
#include <benchmark/benchmark.h>
#include <bit>
#include <cmath>
#include <cstdint>
#include <half.h>
#include <immintrin.h>
#include <intrin.h>
#include <vector>

#include "almond/math/numbers/compact.hpp"

namespace
{
	using namespace almond::math::numbers;
	using Half = std::uint16_t;
	enum class Provider
	{
		almond_f16,
		imath,
		f16c,
		almond_bf16
	};
	constexpr std::size_t count = 65536;

	auto available() -> bool
	{
		int cpu[4]{};
		__cpuid(cpu, 1);
		constexpr int mask = (1 << 27) | (1 << 28) | (1 << 29);
		return (cpu[2] & mask) == mask && (_xgetbv(0) & 6) == 6;
	}

	struct Mode
	{
		unsigned previous = _mm_getcsr();
		explicit Mode(bool flush)
		{
			constexpr unsigned ftz_daz = (1u << 15) | (1u << 6);
			_mm_setcsr((previous & ~ftz_daz) | (flush ? ftz_daz : 0u));
		}
		~Mode()
		{
			_mm_setcsr(previous);
		}
	};

	template <Provider P>
	void encode(const float* in, Half* out, std::size_t size)
	{
		if constexpr (P == Provider::f16c)
		{
			for (std::size_t i = 0; i < size; i += 4)
			{
				const auto code = _mm_cvtps_ph(_mm_loadu_ps(in + i), _MM_FROUND_TO_NEAREST_INT);
				_mm_storel_epi64(reinterpret_cast<__m128i*>(out + i), code);
			}
		}
		else
			for (std::size_t i = 0; i < size; ++i)
			{
				if constexpr (P == Provider::imath)
					out[i] = imath_float_to_half(in[i]);
				else if constexpr (P == Provider::almond_bf16)
					out[i] = narrow<BF16>(in[i]).bits();
				else
					out[i] = narrow<F16>(in[i]).bits();
			}
	}
	template <Provider P>
	void decode(const Half* in, float* out, std::size_t size)
	{
		if constexpr (P == Provider::f16c)
		{
			for (std::size_t i = 0; i < size; i += 4)
				_mm_storeu_ps(out + i, _mm_cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(in + i))));
		}
		else
			for (std::size_t i = 0; i < size; ++i)
			{
				if constexpr (P == Provider::imath)
					out[i] = imath_half_to_float(in[i]);
				else if constexpr (P == Provider::almond_bf16)
					out[i] = widen(BF16::from_bits(in[i]));
				else
					out[i] = widen(F16::from_bits(in[i]));
			}
	}

	template <Provider P, bool Expand>
	void measure(benchmark::State& state)
	{
		if (P == Provider::f16c && !available())
		{
			state.SkipWithError("F16C unavailable");
			return;
		}
		std::vector<Half> codes(count);
		std::vector<float> values(count);
		for (std::size_t i = 0; i < count; ++i)
			codes[i] = static_cast<Half>(i);
		constexpr bool bf = P == Provider::almond_bf16;
		constexpr unsigned inf = bf ? 0x7f80u : 0x7c00u;
		std::vector<float> probes;
		std::vector<Half> expected;
		for (unsigned i = 0; i < inf; ++i)
		{
			const auto m = (i & 1023u) + (i >= 1024 ? 1024u : 0u);
			const auto mid = bf ?
			                     ((i << 16) + 32768u) :
			                     std::bit_cast<unsigned>(std::ldexp(float(2 * m + 1), int(std::max(i >> 10, 1u)) - 26));
			for (unsigned bits : {mid - 1, mid, mid + 1})
				for (unsigned sign : {0u, 0x8000u})
				{
					probes.push_back(std::bit_cast<float>(bits | (sign << 16)));
					expected.push_back(
						static_cast<Half>(sign | (i + unsigned(bits > mid || (bits == mid && (i & 1))))));
				}
		}
		std::vector<Half> actual(probes.size());
		std::vector<Half> roundtrip(count);
		Mode mode(state.range(0) != 0);
		decode<P>(codes.data(), values.data(), count);
		encode<P>(values.data(), roundtrip.data(), count);
		encode<P>(probes.data(), actual.data(), probes.size());
		if (actual != expected)
		{
			state.SkipWithError("Midpoint mismatch");
			return;
		}
		unsigned special{};
		for (unsigned i = 0; i < count; ++i)
		{
			const auto magnitude = i & 32767u;
			const auto bits = std::bit_cast<unsigned>(values[i]);
			if (magnitude > inf)
			{
				if ((bits & 0x7fffffffu) <= 0x7f800000u || (roundtrip[i] & 32767u) <= inf)
				{
					state.SkipWithError("NaN lost");
					return;
				}
				special += unsigned(bits != 0x7fc00000u || roundtrip[i] != (bf ? 0x7fc0u : 0x7e00u));
			}
			else
			{
				const auto m = magnitude & 1023u, e = magnitude >> 10;
				const auto reference =
					bf ? (i << 16) :
					magnitude == inf ?
						 ((i >> 15) << 31) | 0x7f800000u :
						 std::bit_cast<unsigned>(std::ldexp(float(m + (e ? 1024 : 0)), int(std::max(e, 1u)) - 25)) |
							 ((i >> 15) << 31);
				if (bits != reference || roundtrip[i] != i)
				{
					state.SkipWithError("Expansion mismatch");
					return;
				}
			}
		}
		for (auto _ : state)
		{
			if constexpr (Expand)
				decode<P>(codes.data(), values.data(), count);
			else
				encode<P>(probes.data(), actual.data(), probes.size());
			benchmark::ClobberMemory();
		}
		state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(Expand ? count : probes.size()));
		state.counters["nan_policy_differences"] = special;
	}
	BENCHMARK_TEMPLATE(measure, Provider::almond_f16, true)->Name("compact/expand/F16")->Arg(0)->Arg(1);
	BENCHMARK_TEMPLATE(measure, Provider::almond_f16, false)->Name("compact/narrow/F16")->Arg(0)->Arg(1);
	BENCHMARK_TEMPLATE(measure, Provider::imath, true)->Name("compact/expand/Imath")->Arg(0)->Arg(1);
	BENCHMARK_TEMPLATE(measure, Provider::imath, false)->Name("compact/narrow/Imath")->Arg(0)->Arg(1);
	BENCHMARK_TEMPLATE(measure, Provider::f16c, true)->Name("compact/expand/F16C")->Arg(0)->Arg(1);
	BENCHMARK_TEMPLATE(measure, Provider::f16c, false)->Name("compact/narrow/F16C")->Arg(0)->Arg(1);
	BENCHMARK_TEMPLATE(measure, Provider::almond_bf16, true)->Name("compact/expand/BF16")->Arg(0)->Arg(1);
	BENCHMARK_TEMPLATE(measure, Provider::almond_bf16, false)->Name("compact/narrow/BF16")->Arg(0)->Arg(1);
} // namespace
