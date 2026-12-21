#include <benchmark/benchmark.h>

#include "almond/math/batch/sampling.hpp"
namespace
{
	using namespace almond::math;
	using polynomial::Fusion;
	template <int Path, Fusion Mode>
	void batch_polynomial(benchmark::State& s)
	{
		std::array<float, 16> coefficients{};
		std::array<float, 15> diff{};
		for (int i = 0; i < 16; ++i)
		{
			coefficients[i] = 1.f / float(i + 1);
			if (i)
				diff[i - 1] = float(i) * coefficients[i];
		}
		auto n = std::size_t(s.range(0));
		std::vector<float> x(n), v(n), d(n);
		std::vector<batch::SampleStatus> status(n);
		for (std::size_t i = 0; i < n; ++i)
			x[i] = float(i % 257) / 256 - .5f;
		auto input = StridedSpan<const float>::make(std::span<const float>{x}, n).value();
		auto y = StridedSpan<float>::make(std::span{v}, n).value();
		auto dy = StridedSpan<float>::make(std::span{d}, n).value();
		auto flags = StridedSpan<batch::SampleStatus>::make(std::span{status}, n).value();
		polynomial::Polynomial<float, 15> p{coefficients};
		polynomial::Polynomial<float, 14> derivative{diff};
		std::array<float, 8> temp{};
		auto run = [&]()
		{
			if constexpr (Path == 0)
				return bool(batch::polynomial_values(coefficients, input, y, dy, flags, Mode));
			else
			{
				for (std::size_t i = 0; i < n; ++i)
				{
					if constexpr (Path == 1)
					{
						auto r = polynomial::value_derivative<Mode>(p, x[i]);
						v[i] = r[0];
						d[i] = r[1];
					}
					else
					{
						v[i] = *polynomial::estrin<Mode>(p, x[i], temp);
						d[i] = *polynomial::estrin<Mode>(derivative, x[i], temp);
					}
					if (!std::isfinite(v[i]) || !std::isfinite(d[i]))
						return false;
					status[i].reset();
				}
				return true;
			}
		};
		if (!run())
		{
			s.SkipWithError("invalid batch");
			return;
		}
		for (std::size_t i = 0; i < n; ++i)
		{
			double a{}, b{};
			for (int j = 15; j >= 0; --j)
			{
				b = b * x[i] + a;
				a = a * x[i] + coefficients[j];
			}
			if (status[i] || !(std::abs(v[i] - a) + std::abs(d[i] - b) < 2e-6))
			{
				s.SkipWithError("incorrect polynomial");
				return;
			}
		}
		for (auto _ : s)
		{
			benchmark::DoNotOptimize(x.data());
			auto ok = run();
			benchmark::DoNotOptimize(ok);
			benchmark::ClobberMemory();
		}
		s.SetItemsProcessed(s.iterations() * s.range(0));
		s.counters["scratch"] = Path == 0 ? 384 : Path == 2 ? 32 : 0;
	}
	BENCHMARK_TEMPLATE(batch_polynomial, 0, Fusion::ordinary)->Arg(65)->Arg(4097);
	BENCHMARK_TEMPLATE(batch_polynomial, 1, Fusion::ordinary)->Arg(65)->Arg(4097);
	BENCHMARK_TEMPLATE(batch_polynomial, 2, Fusion::ordinary)->Arg(65)->Arg(4097);
	BENCHMARK_TEMPLATE(batch_polynomial, 0, Fusion::fused)->Arg(65)->Arg(4097);
	BENCHMARK_TEMPLATE(batch_polynomial, 1, Fusion::fused)->Arg(65)->Arg(4097);
	BENCHMARK_TEMPLATE(batch_polynomial, 2, Fusion::fused)->Arg(65)->Arg(4097);
} // namespace
