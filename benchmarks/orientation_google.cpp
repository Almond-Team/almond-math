#include <array>
#include <benchmark/benchmark.h>
#include <predicates.h>

#include "almond/math/geometry/triangle_query.hpp"
#include "almond/math/numbers/interval_arithmetic.hpp"

namespace
{
	using namespace almond::math;
	using namespace geometry::predicate_detail;
	using Sample = std::array<std::array<double, 3>, 4>;
	enum class Method
	{
		scaled,
		enclosure,
		adaptive,
		shewchuk
	};

	template <std::size_t D>
	auto differences(const Sample& s)
	{
		OrientationInput<D> m{};
		for (std::size_t i = 0; i < D; ++i)
			for (std::size_t j = 0; j < D; ++j)
				m[i][j] = {s[i + 1][j], s[0][j]};
		return m;
	}

	// The bounded corpus guarantees finite intermediate enclosures in qualified FP mode.
	template <std::size_t D>
	auto enclosed(const OrientationInput<D>& m) -> SignResult
	{
		using I = numbers::Interval<double>;
		using namespace interval;
		const auto diff = [&](unsigned i, unsigned j)
		{
			const auto [a, b] = m[i][j];
			return subtract(*I::point(a), *I::point(b)).value();
		};
		const auto minor = [&](unsigned i, unsigned j, unsigned k)
		{
			return subtract(multiply(diff(i, j), diff(i + 1, k)).value(), multiply(diff(i, k), diff(i + 1, j)).value())
			    .value();
		};
		auto value = I::point(0.).value();
		if constexpr (D == 2)
			value = minor(0, 0, 1);
		else
			for (unsigned i = 0; i < 3; ++i)
				value = add(value, multiply(diff(0, i), minor(1, (i + 1) % 3, (i + 2) % 3)).value()).value();
		switch (sign(value))
		{
			case Sign::positive:
				return {1, SignPath::filtered};
			case Sign::negative:
				return {-1, SignPath::filtered};
			case Sign::zero:
				return {0, SignPath::filtered};
			default:
				return integer_sign(m);
		}
	}

	template <std::size_t D, Method M>
	auto run(const Sample& s) -> SignResult
	{
		const auto m = differences<D>(s);
		if constexpr (M == Method::adaptive)
			return adaptive_sign(m);
		if constexpr (M == Method::enclosure)
			return enclosed(m);
		if constexpr (M == Method::shewchuk)
		{
			const auto& [a, b, c, d] = s;
			const auto det =
				D == 2 ? ::orient2d(a.data(), b.data(), c.data()) : ::orient3d(b.data(), c.data(), d.data(), a.data());
			return {(det > 0) - (det < 0), SignPath::filtered};
		}
		OrientationInput<3> lifted{};
		for (std::size_t i = 0; i < D; ++i)
			for (std::size_t j = 0; j < D; ++j)
				lifted[i][j] = m[i][j];
		if constexpr (D == 2)
			lifted[2][2] = {1, 0};
		bool refined = false;
		const auto det = triple(lifted[0], lifted[1], lifted[2], &refined);
		return {det.sign(), refined ? SignPath::integer : SignPath::filtered};
	}

	template <std::size_t D, Method M>
	void orientation(benchmark::State& state)
	{
		std::array<Sample, 128> cases{};
		double expanded = 0, integer = 0;
		if (!fp::supported())
		{
			state.SkipWithError("Unsupported FP mode");
			return;
		}
		for (unsigned i = 0; i < cases.size(); ++i)
		{
			double x = i + 1.;
			auto& s = cases[i];
			s = {{{x, -1., 2.}, {2 * x, 3., 0.}, {0., x, -1.}, {1., 0., 3.}}};
			if (i % 8 == 0)
			{
				double n = 0x1p27 + x;
				s = {{{0, 0, 0}, {n, n - 1, 0}, {n + 1, n, 0}, {0, 0, 1}}};
			}
			else if (i % 16 == 1)
				s[2] = s[1];
			const auto r = run<D, M>(s);
			if (r.sign != integer_sign(differences<D>(s)).sign)
			{
				state.SkipWithError("Orientation mismatch");
				return;
			}
			expanded += r.path == SignPath::expansion;
			integer += r.path == SignPath::integer;
		}
		for (auto _ : state)
			for (const auto& s : cases)
			{
				const auto r = run<D, M>(s);
				benchmark::DoNotOptimize(r.sign);
			}
		if constexpr (M != Method::shewchuk)
		{
			state.counters["expanded"] = expanded / cases.size();
			state.counters["integer"] = integer / cases.size();
		}
		state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(cases.size()));
	}
	BENCHMARK_TEMPLATE(orientation, 2, Method::scaled);
	BENCHMARK_TEMPLATE(orientation, 2, Method::enclosure);
	BENCHMARK_TEMPLATE(orientation, 2, Method::adaptive);
	BENCHMARK_TEMPLATE(orientation, 2, Method::shewchuk);
	BENCHMARK_TEMPLATE(orientation, 3, Method::scaled);
	BENCHMARK_TEMPLATE(orientation, 3, Method::enclosure);
	BENCHMARK_TEMPLATE(orientation, 3, Method::adaptive);
	BENCHMARK_TEMPLATE(orientation, 3, Method::shewchuk);
} // namespace
