#include <benchmark/benchmark.h>

#include "../tests/cases/root_workloads.hpp"

namespace
{
	using namespace almond::math;
	using namespace exact;
	auto input(std::int64_t n) -> Polynomial
	{
		if (n == 0)
			return {{-2, 0, 1}};
		if (n == 1)
			return polynomial::multiply(Polynomial{{4, 0, -4, 0, 1}}, Polynomial{{-1, 3, -3, 1}}).value();
		Rational step{1, BigInt{1} << 100};
		return polynomial::multiply(Polynomial{{1, -2, 1}}, Polynomial{{-1 - step, 1}}).value();
	}
	// (1+t)^n R((a+bt)/(1+t)) has the signs of the Bernstein coefficients.
	// Positive roots correspond to the open interval (a,b), so endpoints are excluded.
	auto variations(const Polynomial& p, const Rational& a, const Rational& b, std::vector<Rational>& work)
		-> std::size_t
	{
		std::fill(work.begin(), work.end(), Rational{0});
		work[0] = p[p.size() - 1];
		for (std::size_t k = 1; k < p.size(); ++k)
		{
			BigInt choose = 1;
			for (auto i = k; i > 0; --i)
			{
				work[i] = a * work[i] + b * work[i - 1] + choose * p[p.size() - k - 1];
				choose = choose * i / (k - i + 1);
			}
			work[0] = a * work[0] + p[p.size() - k - 1];
		}
		int previous = 0;
		std::size_t changes = 0;
		for (const auto& term : work)
		{
			if (!term)
				continue;
			int sign = term > 0 ? 1 : -1;
			if (previous && sign != previous)
				++changes;
			previous = sign;
		}
		return changes;
	}
	template <bool Filter>
	void exact_count(benchmark::State& state)
	{
		const auto factors = square_free(input(state.range(0)));
		const auto chain = sturm(factors.radical);
		std::array<Rational, 17> edges{};
		for (unsigned i = 0; i < edges.size(); ++i)
			edges[i] = Rational{int(i) * 6 - 47, 16};
		std::vector<Rational> work(factors.radical.size());
		auto count = [&](unsigned i) -> std::pair<std::size_t, bool>
		{
			const auto& a = edges[i];
			const auto& b = edges[i + 1];
			if constexpr (Filter)
			{
				auto v = variations(factors.radical, a, b, work);
				if (v <= 1)
					return {v, false};
			}
			return {chain.open_count(a, b), true};
		};
		unsigned sturm_calls = 0;
		for (unsigned i = 0; i < 16; ++i)
		{
			auto [n, used] = count(i);
			if (n != chain.open_count(edges[i], edges[i + 1]))
			{
				state.SkipWithError("Wrong Descartes count");
				return;
			}
			sturm_calls += used;
		}
		for (auto _ : state)
			for (unsigned i = 0; i < 16; ++i)
			{
				const auto answer = count(i);
				benchmark::DoNotOptimize(answer);
			}
		state.counters["sturm_calls"] = sturm_calls;
		state.counters["scratch_bytes"] = Filter ? double(work.size() * sizeof(Rational)) : 0.;
		state.SetItemsProcessed(state.iterations() * 16);
	}
	void exact_isolate(benchmark::State& state)
	{
		const auto p = input(state.range(0));
		const auto s = isolate(p);
		if (!verify(p, {}, s))
		{
			state.SkipWithError("Wrong root certificate");
			return;
		}
		for (auto _ : state)
		{
			auto answer = isolate(p);
			benchmark::DoNotOptimize(answer);
		}
		state.counters["peak_pending"] = double(s.statistics.max_pending);
		state.counters["bits"] = double(s.statistics.max_bits);
		state.counters["counts"] = double(s.statistics.counts);
		state.counters["splits"] = double(s.statistics.subdivisions);
		state.counters["root_bytes"] = double(s.roots.size() * sizeof(Root));
	}
	void distortion_inverse(benchmark::State& state)
	{
		auto model = tests::distortion::branch();
		if (!model || model->pixel_error >= 1.e-9)
		{
			state.SkipWithError("Missing or inaccurate first camera branch");
			return;
		}
		for (auto _ : state)
		{
			auto result = tests::distortion::invert(model->limit, model->target);
			benchmark::DoNotOptimize(result);
		}
		state.counters["calls"] = double(model->calls);
		state.counters["pixels"] = model->pixel_error;
	}
	BENCHMARK_TEMPLATE(exact_count, false)->Arg(0)->Arg(1)->Arg(2);
	BENCHMARK_TEMPLATE(exact_count, true)->Arg(0)->Arg(1)->Arg(2);
	BENCHMARK(exact_isolate)->Arg(0)->Arg(1)->Arg(2);
	BENCHMARK(distortion_inverse);
} // namespace
