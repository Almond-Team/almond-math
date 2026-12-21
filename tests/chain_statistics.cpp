#include "almond/math/markov/diagnostics.hpp"
#include "almond/math/markov/step.hpp"
#include "fourier_cases.hpp"
namespace almond::math::tests
{
	auto chain_statistics() -> bool
	{
		using namespace markov;
		Trace analytic(160);
		for (unsigned i = 0; i < analytic.size(); i++)
			analytic[i] = 2. / 9 * std::pow(.7, i);
		auto e = estimate(analytic, 10000).value();
		if (std::abs(e.ess / 10000 - 3. / 17) > 1e-14 || std::abs(e.mcse - std::sqrt(2. / 9 / e.ess)) > 1.e-14)
			return false;
		for (auto n : {7uz, 8uz, 63uz, 64uz})
			for (auto div : {Denominator::fixed, Denominator::overlap})
			{
				Trace x(n);
				for (std::size_t i = 0; i < n; i++)
					x[i] = std::sin(double(i) * .27) + double(i) / double(n);
				auto a = autocovariance(x, Correlation::direct, div).value(),
					 b = autocovariance(x, Correlation::fft, div).value();
				for (std::size_t k = 0; k < n; k++)
					if (std::abs(a[k] - b[k]) > 1e-12)
						return false;
			}
		if (diagnose(Trace(14), 2, 0) || diagnose(Trace(100, 2.), 2, 1))
			return false;
		Trace records;
		for (unsigned j = 0; j < 8; j++)
		{
			Binary c{j};
			for (unsigned k = 0; k < 4225; k++)
			{
				c.advance({123456789, 3}, 1, 2).value();
				records.push_back(k < 128 ? NAN : double(c.value));
			}
		}
		// Compare the two diagnostic paths on a retained stochastic trajectory.
		auto trajectory = std::span<const double>(records).subspan(128, 1024);
		auto direct = autocovariance(trajectory, Correlation::direct, Denominator::fixed).value();
		auto fft = autocovariance(trajectory, Correlation::fft, Denominator::fixed).value();
		for (std::size_t k = 0; k < direct.size(); ++k)
			if (std::abs(direct[k] - fft[k]) > 1.e-12)
				return false;
		if (std::abs(estimate(direct, 1024)->ess - estimate(fft, 1024)->ess) > 1.e-8)
			return false;
		auto d = diagnose(records, 8, 128).value();
		if (d.retained != 32768 || std::abs(d.mean.ess / 32768 - 3. / 17) > .05 || std::abs(d.split_rhat - 1) > .02)
			return false;
		for (std::size_t i = 0; i < records.size() / 2; ++i)
			records[i] += 10;
		return diagnose(records, 8, 128, Correlation::fft, Scores::rank_normal)->split_rhat > 1.3 &&
		       diagnose(records, 8, 128, Correlation::fft, Scores::original, Window::fixed, 32)->split_rhat > 2;
	}
} // namespace almond::math::tests
