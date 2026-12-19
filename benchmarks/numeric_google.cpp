#include <algorithm>
#include <array>
#include <benchmark/benchmark.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#ifdef ALMOND_MATH_BENCH_REFERENCES
#include <glm/glm.hpp>
#include <hlsl++.h>
#include <rtm/vector4f.h>
#endif

#include "../src/batch_observation.hpp"
#include "almond/math/batch/numeric.hpp"
#include "almond/math/linalg/vector_ops.hpp"

namespace
{
	namespace math = almond::math;
	namespace bm = math::batch;
	namespace num = math::numeric;
	namespace la = math::linalg;

	void roots(benchmark::State& state, num::RsqrtPolicy policy, bm::RsqrtDispatch dispatch, std::size_t stride)
	{
		const auto size = static_cast<std::size_t>(state.range(0));
		std::vector<float> input(size * stride);
		std::vector<float> output(size * stride);
		for (std::size_t i = 0; i < size; ++i)
		{
			input.at(i * stride) = 0.125F + (0.25F * static_cast<float>(i % 997));
		}
		const auto read = *math::StridedSpan<const float>::make(std::span<const float>{input}, size, stride);
		const auto write = *math::StridedSpan<float>::make(std::span{output}, size, stride);
		for (auto iteration : state)
		{
			if (!bm::rsqrt(read, write, policy, dispatch))
			{
				state.SkipWithError("Batch reciprocal square root rejected the input");
				return;
			}
			benchmark::ClobberMemory();
		}
		double error = 0.0;
		for (std::size_t i = 0; i < size; ++i)
		{
			const auto product = static_cast<double>(write.at({i})) * std::sqrt(static_cast<double>(read.at({i})));
			error = std::max(error, std::abs(product - 1.0));
		}
		state.counters["max_rel_error"] = error;
		state.counters["backend_id"] = static_cast<double>(bm::rsqrt_backend(policy, dispatch));
		const auto observed = bm::detail::observe(read, write, policy, dispatch);
		state.counters["native_blocks"] = static_cast<double>(observed.blocks);
		state.counters["mixed_blocks"] = static_cast<double>(observed.mixed);
		state.counters["scalar_items"] = static_cast<double>(observed.scalar);
		state.counters["special_items"] = static_cast<double>(observed.special);
		state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(size));
	}

	void numeric_chain(benchmark::State& state)
	{
		float varying = 2.0F;
		for (auto iteration : state)
		{
			benchmark::DoNotOptimize(varying);
			const auto vector = la::make_vec(varying, -1.0F, 4.0F);
			const auto processed = num::select(num::greater_than(vector, 0.0F), vector, 0.0F);
			benchmark::DoNotOptimize(num::sum(processed));
			benchmark::DoNotOptimize(la::try_normalize(processed));
		}
	}

#ifdef ALMOND_MATH_BENCH_REFERENCES
	template <typename Function, typename Read>
	void reference_roots(benchmark::State& state, Function operation, Read read)
	{
		std::array input{0.125F, 0.5F, 1.25F, 8.0F};
		for (auto iteration : state)
		{
			benchmark::DoNotOptimize(input);
			benchmark::DoNotOptimize(operation(input));
		}
		const auto output = read(operation(input));
		double error = 0.0;
		for (std::size_t i = 0; i < input.size(); ++i)
		{
			const auto product = static_cast<double>(output.at(i)) * std::sqrt(static_cast<double>(input.at(i)));
			error = std::max(error, std::abs(product - 1.0));
		}
		state.counters["max_rel_error"] = error;
	}
#endif
} // namespace

void register_numeric_benchmarks()
{
	constexpr auto precise = num::RsqrtPolicy::precise;
	constexpr auto native = num::RsqrtPolicy::native_estimate;
	constexpr auto automatic = bm::RsqrtDispatch::automatic;
	constexpr auto portable = bm::RsqrtDispatch::portable_only;
	constexpr auto sse = bm::RsqrtDispatch::sse_only;
	const auto register_roots = [](const char* name, auto policy, auto dispatch, std::size_t stride)
	{
		benchmark::RegisterBenchmark(name, roots, policy, dispatch, stride)->Arg(1)->Arg(257)->Arg(65536);
	};
	register_roots("rsqrt/precise", precise, automatic, 1);
	register_roots("rsqrt/portable", native, portable, 1);
	register_roots("rsqrt/sse", native, sse, 1);
	register_roots("rsqrt/native", native, automatic, 1);
	register_roots("rsqrt/strided", native, automatic, 2);
	benchmark::RegisterBenchmark("numeric/compare_select_normalize", numeric_chain);
#ifdef ALMOND_MATH_BENCH_REFERENCES
	benchmark::RegisterBenchmark("rsqrt4/almond",
	                             [](benchmark::State& state)
	                             {
									 reference_roots(
										 state,
										 [](const auto& a)
										 {
											 return num::rsqrt(la::make_vec(a.at(0), a.at(1), a.at(2), a.at(3)),
											                   num::RsqrtPolicy::native_estimate);
										 },
										 [](const auto& v)
										 {
											 return std::array{v.at({0}), v.at({1}), v.at({2}), v.at({3})};
										 });
								 });
	benchmark::RegisterBenchmark("rsqrt4/glm",
	                             [](benchmark::State& state)
	                             {
									 reference_roots(
										 state,
										 [](const auto& a)
										 {
											 return glm::inversesqrt(glm::vec4{a.at(0), a.at(1), a.at(2), a.at(3)});
										 },
										 [](const auto& v)
										 {
											 return std::array{v.x, v.y, v.z, v.w};
										 });
								 });
	benchmark::RegisterBenchmark("rsqrt4/rtm",
	                             [](benchmark::State& state)
	                             {
									 reference_roots(
										 state,
										 [](const auto& a)
										 {
											 return rtm::vector_sqrt_reciprocal(
												 rtm::vector_set(a.at(0), a.at(1), a.at(2), a.at(3)));
										 },
										 [](const auto& v)
										 {
											 std::array<float, 4> components{};
											 rtm::vector_store(v, components.data());
											 return components;
										 });
								 });
	benchmark::RegisterBenchmark("rsqrt4/hlslpp",
	                             [](benchmark::State& state)
	                             {
									 reference_roots(
										 state,
										 [](const auto& a)
										 {
											 return hlslpp::rsqrt(hlslpp::float4{a.at(0), a.at(1), a.at(2), a.at(3)});
										 },
										 [](const auto& v)
										 {
											 return std::array{v[0], v[1], v[2], v[3]};
										 });
								 });
#endif
}
