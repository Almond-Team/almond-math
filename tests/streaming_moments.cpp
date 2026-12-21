#include "almond/math/statistics/moments.hpp"

namespace almond::math::tests
{
	auto streaming_moments() -> bool
	{
		using statistics::Moments;
		using enum statistics::Normalization;
		Moments<> left, right, empty;
		if (empty.mean() || empty.variance(0, population) || !left.add(1) || !left.add(2) || !right.add(3) ||
		    !right.add(4) || !left.merge(empty))
			return false;
		auto reversed = right;
		if (!reversed.merge(left) || !left.merge(right) || !empty.merge(left))
			return false;
		for (auto& sample : {left, reversed, empty})
			if (sample.count() != 4 || (*sample.mean())[0] != 2.5 || sample.variance(0, population) != 1.25 ||
			    sample.variance(0, frequency) != 5. / 3 || sample.variance(0, reliability) != 5. / 3)
				return false;
		Moments<> weighted;
		if (!weighted.add(0, 2) || !weighted.add(3, 1) || (*weighted.mean())[0] != 1 ||
		    weighted.variance(0, frequency) != 3. || weighted.variance(0, reliability) != 4.5 ||
		    weighted.independent_standard_error(0, frequency) != 1. || weighted.squared_weights() != 5 ||
		    weighted.add(1, -1) || weighted.add(std::numeric_limits<double>::quiet_NaN(), 0) || !weighted.add(9, 0) ||
		    weighted.count() != 2)
			return false;
		Moments<2> whole, first, second;
		constexpr std::array x{0., 3., 1., -5., 6.}, y{4., 2., 6., -7., 3.}, weights{.25, .25, .5, .75, .25};
		double sx = 0, sy = 0, total = 0;
		for (std::size_t i = 0; i < x.size(); ++i)
		{
			const auto v = linalg::make_vec(x[i] + 1e12, y[i] - 1e12);
			if (!whole.add(v, weights[i]) || !(i < 2 ? first : second).add(v, weights[i]))
				return false;
			total += weights[i];
			sx += x[i] * weights[i];
			sy += y[i] * weights[i];
		}
		double xx = 0, yy = 0, xy = 0;
		for (std::size_t i = 0; i < x.size(); ++i)
		{
			const auto dx = x[i] - sx / total, dy = y[i] - sy / total;
			xx += weights[i] * dx * dx;
			yy += weights[i] * dy * dy;
			xy += weights[i] * dx * dy;
		}
		if (!second.merge(first))
			return false;
		for (const auto& block : {whole, second})
		{
			const auto matrix = block.covariance(population);
			if (!matrix || block.covariance(frequency) || std::abs((*matrix)(0, 1) - xy / total) > 1e-13 ||
			    std::abs((*matrix)(1, 1) - yy / total) > 1e-13 || std::abs((*matrix)(0, 0) - xx / total) > 1e-13 ||
			    std::abs(*block.correlation(0, 1) - xy / std::sqrt(xx * yy)) > 1e-13)
				return false;
		}
		Moments<> constant;
		return constant.add(4) && !constant.variance(0, reliability) && constant.add(4) &&
		       constant.variance(0, frequency) == 0. && !constant.correlation(0, 0);
	}
} // namespace almond::math::tests
