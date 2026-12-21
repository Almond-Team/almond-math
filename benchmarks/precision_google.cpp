#include <benchmark/benchmark.h>

#include "almond/math/interop/mpfr.hpp"
#include "almond/math/interop/multiprecision.hpp"

namespace
{
	namespace dynamic = almond::math::mpfr;
	using namespace almond::math::multiprecision;

	template <unsigned Bits>
	void static_division(benchmark::State& state)
	{
		using F = BigFloat<Bits>;
		F x = 1, y = 3;
		for (auto _ : state)
		{
			benchmark::DoNotOptimize(x);
			auto result = x / y;
			benchmark::DoNotOptimize(result);
		}
		state.counters["object_bytes"] = sizeof(F);
		state.counters["bits"] = Bits;
	}
	void dynamic_division(benchmark::State& state)
	{
		const dynamic::Precision precision{static_cast<mpfr_prec_t>(state.range(0))};
		const dynamic::Real x{precision, 1.}, y{precision, 3.};
		for (auto _ : state)
		{
			auto result = dynamic::divide(precision, x, y);
			benchmark::DoNotOptimize(result);
		}
		state.counters["bits"] = precision.bits;
		state.counters["object_bytes"] = sizeof(dynamic::Real);
		state.counters["significand_bytes"] = static_cast<double>(mpfr_custom_get_size(precision.bits));
	}
	void integer_division(benchmark::State& state)
	{
		const auto bits = static_cast<unsigned>(state.range(0));
		const BigInt x = (BigInt(1) << bits) - 1, y = 3;
		for (auto _ : state)
		{
			auto result = divmod(x, y);
			benchmark::DoNotOptimize(result);
		}
		const auto sample = divmod(x, y);
		state.counters["bits"] = bits;
		state.counters["object_bytes"] = sizeof(Division);
		state.counters["used_limb_bytes"] =
			double((sample->quotient.backend().size() + sample->remainder.backend().size()) *
			       sizeof(boost::multiprecision::limb_type));
	}
	BENCHMARK_TEMPLATE(static_division, 53)->Name("precision/static/53");
	BENCHMARK_TEMPLATE(static_division, 113)->Name("precision/static/113");
	BENCHMARK_TEMPLATE(static_division, 128)->Name("precision/static/128");
	BENCHMARK_TEMPLATE(static_division, 256)->Name("precision/static/256");
	BENCHMARK(dynamic_division)->Name("precision/mpfr")->Arg(53)->Arg(113)->Arg(128)->Arg(256);
	BENCHMARK(integer_division)->Name("precision/integer")->Arg(53)->Arg(113)->Arg(128)->Arg(256);
} // namespace
