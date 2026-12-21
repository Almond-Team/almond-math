#pragma once

#include <array>

#include "almond/math/probability/continuous_law.hpp"

namespace almond::math::tests::cases
{
	namespace distributions
	{
		constexpr unsigned per_repeat = 4096, repeat_count = 16, size = per_repeat * repeat_count;
		constexpr probability::Support domain{7, 1};
		inline auto laws()
		{
			using probability::ContinuousLaw;
			return std::array{*ContinuousLaw::normal(domain, 0, 1), *ContinuousLaw::lognormal(domain, 0, .5),
			                  *ContinuousLaw::exponential(domain, 2)};
		}
		inline constexpr std::array levels{.01, .5, .975};
		struct Summary
		{
			std::array<double, 3> sum{}, squares{};
			std::array<std::array<unsigned, 3>, 3> counts{};
			std::array<std::array<double, 3>, 3> thresholds{};
			Summary()
			{
				const auto models = laws();
				for (std::size_t k = 0; k < 3; ++k)
					for (std::size_t j = 0; j < 3; ++j)
						thresholds[k][j] = *models[k].quantile(levels[j]);
			}
			void add(std::size_t k, double x)
			{
				sum[k] += x;
				squares[k] += x * x;
				for (std::size_t j = 0; j < 3; ++j)
					counts[k][j] += x <= thresholds[k][j];
			}
			auto valid() const -> bool
			{
				// Three two-sided CDF tests for three laws on two devices. Bonferroni family alpha 0.001.
				const double bound = std::sqrt(std::log(36 / .001) / (2 * size));
				const std::array means{0., std::exp(.125), .5};
				const std::array second{1., std::exp(.5), .5};
				const std::array fourth{3., std::exp(2.), 1.5};
				for (std::size_t k = 0; k < 3; ++k)
				{
					if (!(std::abs(sum[k] / size - means[k]) <=
					      6 * std::sqrt((second[k] - means[k] * means[k]) / size)))
						return false;
					if (!(std::abs(squares[k] / size - second[k]) <=
					      6 * std::sqrt((fourth[k] - second[k] * second[k]) / size)))
						return false;
					for (std::size_t j = 0; j < 3; ++j)
						if (std::abs(double(counts[k][j]) / size - levels[j]) > bound)
							return false;
				}
				return true;
			}
		};
		inline auto sample(const std::array<probability::ContinuousLaw, 3>& models, std::size_t k, unsigned i)
		{
			return models[k].sample({123456789, i / per_repeat}, {i % per_repeat});
		}
	} // namespace distributions
} // namespace almond::math::tests::cases
