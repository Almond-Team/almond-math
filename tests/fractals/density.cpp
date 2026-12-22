#include <array>

#include "almond/math/fractals/density.hpp"
#include "cases.hpp"

namespace almond::math::tests
{
	auto fractal_density() -> bool
	{
		using namespace fractals;
		using C = numbers::Complex<double>;
		const auto parameter = [](std::uint64_t id)
		{
			return id == 91 ? C{1} : id == 7 ? C{2} : C{-2};
		};
		const std::array bands{Band{1, 3, 0}, Band{3, 5, 1}, Band{5, 17, 2}};
		const std::array single{Band{1, 17, 0}};
		for (auto ranges : {std::span<const Band>{bands}, std::span<const Band>{single}})
		{
			std::vector<Visit<double>> history, replay;
			for (auto id : {91, 7, 103})
			{
				const auto a = visits(id, parameter, 16, ranges, Retention::history,
				                      [&](auto v)
				                      {
										  history.push_back(v);
									  });
				const auto b = visits(id, parameter, 16, ranges, Retention::replay,
				                      [&](auto v)
				                      {
										  replay.push_back(v);
									  });
				if (!a || !b || a->visits != b->replayed || a->replayed || a->stop != b->stop ||
				    a->channel != b->channel ||
				    a->first_exit_or_limit != (id == 91 ? 3 :
				                               id == 7  ? 2 :
				                                          16))
					return false;
			}
			const auto color = ranges.size() == 1 ? 0u : 1u;
			const std::vector<Visit<double>> expected{{91, 1, color, C{1}}, {91, 2, color, C{2}}, {7, 1, 0, C{2}}};
			if (history != expected || replay != history)
				return false;
		}
		const std::array invalid{Band{1, 4, 0}, Band{3, 5, 2}};
		unsigned calls = 0;
		return !visits(91, parameter, 16, invalid, Retention::history,
		               [&](auto)
		               {
						   ++calls;
					   }) &&
		       !calls;
	}
} // namespace almond::math::tests
