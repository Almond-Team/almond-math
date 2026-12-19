#include <array>
#include <benchmark/benchmark.h>
#include <cmath>
#include <string>
#include <vector>

#include "../src/batch_dense.hpp"
#include "../src/batch_layout.hpp"
#include "../tests/batch_reference.hpp"
#include "almond/math/batch.hpp"

namespace
{
	namespace d = almond::math::batch::detail;
	namespace ref = almond::math::tests::reference;
	using Read = d::ReadBuffer<float>;
	using Write = d::WriteBuffer<float>;
	using Map = d::AffineCoefficients<float>;
	using Kernel = void (*)(const Read&, const Write&, const Map&);
	auto triple(const Map& map, float x, float y, float z) -> std::array<float, 3>
	{
		const auto& a = map.linear;
		const auto& t = map.translation;
		return {a[0] * x + a[3] * y + a[6] * z + t[0], a[1] * x + a[4] * y + a[7] * z + t[1],
		        a[2] * x + a[5] * y + a[8] * z + t[2]};
	}
	enum class Step
	{
		original,
		count,
		snapshot,
		reads
	};
	template <Step step>
	void stage(const Read& in, const Write& out, const Map& map)
	{
		const auto [x, y, z] = in.channels;
		const auto [u, v, w] = out.channels;
		const auto n = in.size;
		const auto local = map;
		const auto& coeff = step >= Step::snapshot ? local : map;
		for (std::size_t i = 0; i < (step == Step::original ? in.size : n); ++i)
		{
			if constexpr (step == Step::reads)
			{
				const auto a = x[i], b = y[i], c = z[i];
				const auto [p, q, r] = triple(coeff, a, b, c);
				u[i] = p;
				v[i] = q;
				w[i] = r;
			}
			else
			{
				const auto [p, q, r] = triple(coeff, x[i], y[i], z[i]);
				u[i] = p;
				v[i] = q;
				w[i] = r;
			}
		}
	}
	void independent(const Read& in, const Write& out, const Map& map)
	{
		const auto [x, y, z] = in.channels;
		float* __restrict u = out.channels[0];
		float* __restrict v = out.channels[1];
		float* __restrict w = out.channels[2];
		const auto n = in.size;
		const auto local = map;
		for (std::size_t i = 0; i < n; ++i)
		{
			const auto [p, q, r] = triple(local, x[i], y[i], z[i]);
			u[i] = p;
			v[i] = q;
			w[i] = r;
		}
	}
	void measure(benchmark::State& state, Kernel fn, const std::string& name, bool inPlace)
	{
		const auto n = static_cast<std::size_t>(state.range(0));
		Read src{};
		Write dst{};
		src.size = n;
		dst.size = n;
		std::vector<float> input(n * 3);
		std::vector<float> output(n * 3, NAN);
		Map map{};
		for (std::size_t k = 0; k < 3; ++k)
		{
			src.channels[k] = input.data() + k * n;
			dst.channels[k] = (inPlace ? input : output).data() + k * n;
			map.translation[k] = static_cast<float>(ref::matrix[k][3]);
			for (std::size_t j = 0; j < 3; ++j)
				map.linear[j * 3 + k] = static_cast<float>(ref::matrix[k][j]);
			for (std::size_t i = 0; i < n; ++i)
				input[k * n + i] = static_cast<float>(ref::point(i)[k]);
		}
		fn(src, dst, map);
		for (std::size_t i = 0; i < n; ++i)
		{
			const std::array value{dst.channels[0][i], dst.channels[1][i], dst.channels[2][i]};
			if (!ref::matches<float>(ref::affine(ref::matrix, ref::point(i)), value))
			{
				state.SkipWithError("invalid XYZ stage");
				return;
			}
		}
		// A signed permutation keeps repeated in-place iterations bounded.
		if (inPlace)
			map = Map{{0, 1, 0, 0, 0, -1, 1, 0, 0}, {}};
		for (auto _ : state)
		{
			fn(src, dst, map);
			benchmark::ClobberMemory();
		}
		state.SetLabel(name);
		state.counters["bytes_per_element"] = 24;
	}
	void validation(benchmark::State& state)
	{
		const auto n = static_cast<std::size_t>(state.range(0));
		const d::MemoryRegion x{16, 12, 4, n}, y{20, 12, 4, n};
		if (d::overlaps(x, y))
		{
			state.SkipWithError("disjoint channels rejected");
			return;
		}
		for (auto _ : state)
			benchmark::DoNotOptimize(d::overlaps(x, y));
		state.SetLabel("intervals");
	}
} // namespace
void register_batch_stages()
{
	for (const auto& [name, fn] : std::array<std::pair<std::string, Kernel>, 6>{{{"original", stage<Step::original>},
	                                                                             {"count", stage<Step::count>},
	                                                                             {"snapshot", stage<Step::snapshot>},
	                                                                             {"reads", stage<Step::reads>},
	                                                                             {"cpp", d::dense<float>},
	                                                                             {"restrict", independent}}})
	{
		for (bool inplace : {false, true})
		{
			if (inplace && name == "restrict")
				continue;
			const auto key = std::string{"lab/stages/f32/strict/"} + (inplace ? "inplace/" : "soa/") + name;
			benchmark::RegisterBenchmark(key.c_str(), measure, fn, name, inplace)
				->Arg(8)
				->Arg(257)
				->Arg(1024)
				->Arg(65536)
				->UseRealTime();
		}
	}
	benchmark::RegisterBenchmark("lab/validation/f32/strict/stride3/intervals", validation)
		->Arg(8)
		->Arg(65536)
		->UseRealTime();
}
