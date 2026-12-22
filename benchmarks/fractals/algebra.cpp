#include <benchmark/benchmark.h>
#include <vector>

#include "almond/math/fractals/algebraic_batch.hpp"

namespace
{
	using namespace almond::math;
	using namespace numbers;
	using namespace fractals;
	enum class Mode
	{
		direct,
		prepared,
		batch
	};
	template <class N, bool Derivative>
	void algebra_step(benchmark::State& state, N seed, N constant)
	{
		using Lane = std::conditional_t<Derivative, Directed<N>, N>;
		constexpr size_t n = 1025;
		const Mode mode = Mode(state.range(0));
		std::vector<Lane> in(n), out(n), ref(n);
		const auto one = coefficient_traits<N>::one();
		AlgebraicMap<N> map{constant};
		benchmark::DoNotOptimize(map);
		for (unsigned i = 0; i < n; ++i)
		{
			N z = i % 3 == 0 ? seed : seed + constant;
			if constexpr (Derivative)
			{
				in[i] = {z, one + seed};
				ref[i] = {z * z + constant, z * in[i].direction + in[i].direction * z};
			}
			else
			{
				in[i] = z;
				ref[i] = z * z + constant;
			}
		}
		auto input = StridedSpan<const Lane>::make(std::span<const Lane>{in}, n).value();
		auto output = StridedSpan<Lane>::make(std::span{out}, n).value();
		const auto run = [&]
		{
			if (mode == Mode::batch)
				return step_batch(map, input, output).has_value();
			if (mode == Mode::direct)
			{
				for (unsigned i = 0; i < n; ++i)
				{
					if constexpr (Derivative)
					{
						const auto& [x, v] = in[i];
						out[i] = {x * x + constant, x * v + v * x};
					}
					else
						out[i] = in[i] * in[i] + constant;
				}
			}
			else
			{
				for (unsigned i = 0; i < n; ++i)
				{
					if constexpr (Derivative)
						out[i] = {map(in[i].value), map.directional(in[i].value, in[i].direction)};
					else
						out[i] = map(in[i]);
				}
			}
			return true;
		};
		if (!run() || ref != out)
		{
			state.SkipWithError("invalid input");
			return;
		}
		for (auto _ : state)
		{
			benchmark::DoNotOptimize(in.data());
			const bool ok = run();
			benchmark::DoNotOptimize(ok);
			benchmark::ClobberMemory();
		}
		if (out != ref)
			state.SkipWithError("incorrect step");
		state.counters["channels"] = sizeof(Lane) / sizeof(float);
		state.counters["bytes"] = sizeof(Lane) * 2 * n;
		state.SetItemsProcessed(n * state.iterations());
	}
	template <class N>
	auto add(const std::string& tag, N z, N c) -> bool
	{
		for (auto mode : {"value", "variation"})
		{
			auto name = "hyper/" + tag + "/" + mode;
			auto fn = std::string_view(mode) == "value" ? algebra_step<N, false> : algebra_step<N, true>;
			benchmark::RegisterBenchmark(name.c_str(),
			                             [=](benchmark::State& s)
			                             {
											 fn(s, z, c);
										 })
				->Arg(0)
				->Arg(1)
				->Arg(2);
		}
		return true;
	}
	const Quat<float> q{.5f, .25f, -.5f, .25f}, r{.25f, .125f, .125f, -.25f};
	const Multicomplex<float, 2> m{{.5f, .25f}, {-.5f, .25f}}, n{{.25f, .125f}, {.125f, -.25f}};
	const bool registered = add("complex", Complex<float>{.5f, .25f}, Complex<float>{.25f, .125f}) &&
	                        add("dual", Dual<float>{.5f, .25f}, Dual<float>{.25f, .125f}) &&
	                        add("split", SplitComplex<float>{.5f, .25f}, SplitComplex<float>{.25f, .125f}) &&
	                        add("quat", q, r) &&
	                        add("splitquat", SplitQuat<float>{q.coefficients()}, SplitQuat<float>{r.coefficients()}) &&
	                        add("bicomplex", m, n) && add("biquat", BiQuat<float>{q, r}, BiQuat<float>{r, q}) &&
	                        add("tricomplex", Multicomplex<float, 3>{m, n}, Multicomplex<float, 3>{n, m}) &&
	                        add("octonion", Octonion<float>{q, r}, Octonion<float>{r, q});
} // namespace
