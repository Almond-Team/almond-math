#include "almond/math/spectral/fft/chebyshev.hpp"
#include "fourier_cases.hpp"
namespace almond::math::tests
{
	auto fft_chebyshev() -> bool
	{
		using namespace polynomial;
		for (auto nodes : {Nodes::roots, Nodes::lobatto})
		{
			auto cubic = [](double x)
			{
				return 2 + 3 * x - (4 * x * x * x - 3 * x);
			};
			constexpr Domain d{-1, 1};
			std::vector<double> visited;
			auto p = fit_chebyshev(
				[&](double x)
				{
					visited.push_back(x);
					return cubic(x);
				},
				d, {nodes, 3, 7, {}}, DctCoefficients{});
			if (!p || !p->series || p->evaluations != 7 || p->controls != 3 || visited.size() != 7 ||
			    !std::is_sorted(visited.begin(), visited.begin() + 4, std::greater{}))
				return false;
			if (nodes == Nodes::lobatto && (visited[0] != 1 || visited[3] != -1))
				return false;
			constexpr std::array<double, 4> target{2, 3, 0, -1};
			for (unsigned k = 0; k < 4; k++)
				if (std::abs((*p->series)[k] - target[k]) > 1e-13)
					return false;
			auto constant = fit_chebyshev(
				[](double)
				{
					return 3.;
				},
				d, {nodes, 0, 3, {}}, DctCoefficients{});
			if (!constant || constant->series->size() != 1 || (*constant->series)[0] != 3 || constant->controls != 2 ||
			    constant->evaluations != 3)
				return false;
			for (auto limit : {1uz, 2uz, 8uz})
				for (auto budget : {1uz, 6uz, 8uz, 32uz})
				{
					FitOptions options{nodes, limit, budget, 1e-13};
					auto f = [](double x)
					{
						return x * x;
					};
					auto direct = fit_chebyshev(f, d, options).value();
					auto fast = fit_chebyshev(f, d, options, DctCoefficients{}).value();
					if (direct.evaluations != fast.evaluations || direct.controls != fast.controls ||
					    direct.stop != fast.stop ||
					    direct.estimated_error.has_value() != fast.estimated_error.has_value() ||
					    direct.series.has_value() != fast.series.has_value())
						return false;
					if (fast.series)
						for (std::size_t k = 0; k < fast.series->size(); k++)
							if (std::abs((*fast.series)[k] - (*direct.series)[k]) > 1.e-13)
								return false;
				}
		}
		return true;
	}
} // namespace almond::math::tests
