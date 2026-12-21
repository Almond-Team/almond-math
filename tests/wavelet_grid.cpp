#include <vector>

#include "almond/math/wavelet/plan.hpp"
#include "fourier_cases.hpp"
namespace almond::math::tests
{
	namespace
	{
		using namespace wavelet;
		bool filters()
		{
			for (auto boundary : {Boundary::periodic, Boundary::symmetric})
				for (auto n : {2uz, 7uz, 8uz, 16uz})
				{
					const auto p = Plan::make({n, 1, 1}, 1, Filter::cdf53, boundary).value();
					for (std::size_t pos = 0; pos <= n; pos++)
					{
						std::vector<double> x(n, 1), w(n);
						if (pos < n)
						{
							std::ranges::fill(x, 0);
							x[pos] = 1;
						}
						auto y = x;
						if (!p.transform<double>(y, w))
							return false;
						const auto m = n / 2, l = n - m;
						auto edge = [&](std::ptrdiff_t i, std::size_t count)
						{
							return i < 0                          ? (boundary == Boundary::periodic ? count - 1 : 0) :
							       std::size_t(i) < count         ? std::size_t(i) :
							       boundary == Boundary::periodic ? 0 :
							                                        count - 1;
						};
						auto even = [&](std::size_t i)
						{
							return x[2 * edge(std::ptrdiff_t(i), l)];
						};
						auto high = [&](std::ptrdiff_t j)
						{
							auto i = edge(j, m);
							return x[2 * i + 1] - (even(i) + even(i + 1)) * .5;
						};
						for (std::size_t i = 0; i < l; i++)
							if (y[i] != even(i) + .25 * (high(std::ptrdiff_t(i) - 1) + high(std::ptrdiff_t(i))))
								return false;
						for (std::size_t i = 0; i < m; i++)
							if (y[l + i] != high(std::ptrdiff_t(i)))
								return false;
						if (!p.transform<double>(y, w, true) || y != x)
							return false;
					}
				}
			// Independently tabulated centred bior4.4 taps. The sign of our detail is
			// positive for a unit odd sample. Even periodization needs no edge corrections.
			const double lo[]{.8526986790088938, .37740285561283066, -.11062440441843718, -.023849465019556843,
			                  .03782845550726404};
			const double hi[]{.7884856164055829, -.41809227322161724, -.04068941760916406, .06453888262869706};
			auto p = Plan::make({16, 1, 1}, 1, Filter::cdf97, Boundary::periodic).value();
			for (int pos = 0; pos < 16; pos++)
			{
				std::array<double, 16> x{}, w{};
				x[pos] = 1;
				if (!p.transform<double>(x, w))
					return false;
				for (int i = 0; i < 8; i++)
				{
					auto distance = [&](int center)
					{
						auto j = std::abs(center - pos);
						return std::min(j, 16 - j);
					};
					auto j = distance(2 * i), k = distance(2 * i + 1);
					if (std::abs(x[i] - (j <= 4 ? lo[j] : 0.)) > 3e-12 ||
					    std::abs(x[8 + i] - (k <= 3 ? hi[k] : 0.)) > 3e-12)
						return false;
				}
			}
			return true;
		}
		bool integers()
		{
			using T = std::int32_t;
			for (auto bound : {Boundary::periodic, Boundary::symmetric})
			{
				for (std::size_t n = 2, total = 25; n <= 7; n++, total *= 5)
				{
					auto p = Plan::make({n, 1, 1}, 1, Filter::cdf53, bound).value();
					std::vector<T> x(n), w(n);
					for (std::size_t i = 0; i < total; i++)
					{
						auto code = i;
						for (auto& v : x)
						{
							v = int(code % 5) - 2;
							code /= 5;
						}
						auto y = x;
						if (!p.transform<T>(y, w) || !p.transform<T>(y, w, true) || x != y)
							return false;
					}
				}
			}
			auto p = Plan::make({2, 1, 1}, 1, Filter::cdf53).value();
			T x[]{INT32_MIN, INT32_MAX}, w[2]{};
			auto result = p.transform<T>(x, w);
			return !result && result.error() == NumericError::out_of_range && wavelet::detail::floor_div(-5, 4) == -2;
		}
		template <class T>
		bool reconstruction()
		{
			for (auto filter : {Filter::haar, Filter::cdf53, Filter::cdf97})
				for (auto b : {Boundary::symmetric, Boundary::periodic})
					for (auto traversal : {Traversal::tiles, Traversal::lines})
						for (auto shape :
						     {Extent{1, 1, 1}, Extent{2, 1, 1}, Extent{7, 1, 1}, Extent{7, 5, 1}, Extent{9, 7, 5}})
							for (auto mask : {1u, 2u, 3u, 4u, 5u, 6u, 7u})
							{
								for (unsigned depth = 0; depth <= 4; ++depth)
								{
									auto p = Plan::make(shape, depth, filter, b, mask);
									if (!p)
										break;
									std::vector<T> x(p->size()), w(p->scratch(traversal));
									for (std::size_t i = 0; i < x.size(); i++)
										x[i] = T(std::sin(double(i) * .27) + .2);
									auto y = x;
									if (!p->template transform<T>(y, w, false, traversal) ||
									    !p->template transform<T>(y, w, true, traversal))
										return false;
									if (rmse<T>(x, y).value() > (std::same_as<T, float> ? 8e-6 : 1e-13))
										return false;
								}
							}
			return true;
		}
	} // namespace
	auto wavelet_grid() -> bool
	{
		using namespace wavelet;
		if (Plan::make({1, 1, 1}, 1, Filter::haar) || Plan::make({7, 5, 1}, 4, Filter::haar, Boundary::periodic, 3))
			return false;
		auto p = Plan::make({7, 5, 1}, 2, Filter::haar, Boundary::periodic, 3).value();
		if (p.levels()[0].low != Extent{4, 3, 1} || p.levels()[1].low != Extent{2, 2, 1})
			return false;
		std::vector<double> coeff(35, 1), w(7);
		coeff[2] = 2;
		auto soft = coeff;
		if (p.threshold<double>(coeff, 1, Threshold::hard) != 1 || coeff[0] != 1 || coeff[2] != 2 || coeff[3] != 0 ||
		    p.threshold<double>(soft, 1, Threshold::soft) != 1 || soft[2] != 1 || soft[3] != 0)
			return false;
		std::vector<double> image(35);
		image.back() = 1;
		auto y = image;
		if (!p.transform<double>(y, w) || !p.threshold<double>(y, 0, Threshold::hard) ||
		    !p.transform<double>(y, w, true) || rmse<double>(y, image).value() > 1e-14)
			return false;
		return filters() && integers() && reconstruction<double>() && reconstruction<float>();
	}
} // namespace almond::math::tests
