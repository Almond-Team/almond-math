#include "almond/math/fractals/flame.hpp"
#include "extended_cases.hpp"

namespace almond::math::tests
{
	auto fractal_flame() -> bool
	{
		using namespace fractals::flame;
		using enum Kind;
		using V = linalg::Vec2<double>;
		using P = geometry::Point<double, void, 2>;
		const auto xy = [](double x, double y)
		{
			return linalg::make_vec(x, y);
		};
		Map<double, 2> map;
		map.variations = {{linear, .5}, {spherical, .5}};
		map.color = 1;
		map.speed = .25;
		map.opacity = .125;
		const auto zero = [](size_t, unsigned)
		{
			return Draws{};
		};
		auto p = map.apply({P{xy(2, 0)}}, zero);
		if (!p || p->position.coordinates()[0] != 1.25 || p->color != .25 || p->opacity != .125 ||
		    map.apply({}, zero).error() != NumericError::singular)
			return false;
		map.before.translation = geometry::Displacement<double, void, 2>{xy(1, 0)};
		map.after.translation = geometry::Displacement<double, void, 2>{xy(-1, 1)};
		auto q = map.apply({P{xy(1, 0)}}, zero).value();
		if (q.position.coordinates()[0] != .25 || q.position.coordinates()[1] != 1)
			return false;
		const double s = std::sin(1.), c = std::cos(1.);
		const std::array values{xy(1, 0), xy(s, 0),  xy(1, 0),   xy(s, c), xy(1, 0), xy(s, 1 - c),
		                        xy(1, 0), xy(.5, 0), xy(0, -.5), xy(1, 0), xy(c, 0), xy(1, 0)};
		for (unsigned i = 0; i < values.size(); ++i)
		{
			Variation<double> v{Kind(i)};
			auto value = vary(v, xy(1, 0));
			if (!value || linalg::length(*value - values[i]) > 1e-12)
				return false;
			const bool pole = i == 2 || i == 5 || i == 6 || i == 7 || i == 8 || i == 10;
			if (bool(vary(v, V{})) == pole)
				return false;
		}
		map.variations = {{inversion, 1, {1}}};
		return !map.valid();
	}
} // namespace almond::math::tests
