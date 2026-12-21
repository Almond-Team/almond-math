#include <algorithm>
#include <array>
#include <predicates.h>

#include "almond/math/geometry/triangle_query.hpp"
#include "almond/math/interop/multiprecision.hpp"

namespace
{
	using namespace almond::math;
	using namespace geometry;
	using namespace multiprecision;
	using Point3 = std::array<double, 3>;
	using Sample = std::array<Point3, 4>;
	auto point(const Point3& p) -> Point<double>
	{
		return Point<double>{linalg::make_vec(p[0], p[1], p[2])};
	}
	auto xy(const Point3& p)
	{
		return linalg::make_vec(p[0], p[1]);
	}

	auto check(const Sample& s) -> bool
	{
		std::array<std::array<Rational, 3>, 3> m;
		for (unsigned i = 0; i < 3; ++i)
			for (unsigned j = 0; j < 3; ++j)
				m[i][j] = *from_binary(s[i + 1][j]) - *from_binary(s[0][j]);
		const Rational area = m[0][0] * m[1][1] - m[0][1] * m[1][0];
		Rational volume{};
		for (unsigned i = 0; i < 3; ++i)
		{
			const auto j = (i + 1) % 3, k = (i + 2) % 3;
			volume += m[0][i] * (m[1][j] * m[2][k] - m[1][k] * m[2][j]);
		}
		const auto classify = [](const auto& value)
		{
			return value > 0 ? Orientation::positive : value < 0 ? Orientation::negative : Orientation::zero;
		};
		const auto& [a, b, c, d] = s;
		const auto flat = orientation(xy(a), xy(b), xy(c));
		const auto space = orientation(point(a), point(b), point(c), point(d));
		return flat == classify(area) && space == classify(volume) &&
		       flat == classify(::orient2d(a.data(), b.data(), c.data())) &&
		       space == classify(::orient3d(b.data(), c.data(), d.data(), a.data()));
	}
} // namespace

auto orientation_reference() -> bool
{
	constexpr double n = 0x1p27;
	const std::array samples{Sample{{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}}},
	                         Sample{{{0, 0, 0}, {n, n - 1, 0}, {n + 1, n, 0}, {0, 0, 1}}},
	                         Sample{{{0x1p-80, 0, 0}, {1, 1, 0}, {2, 2, 0}, {0, 0, 1}}},
	                         Sample{{{1, 1, 1}, {1, 1, 1}, {0, 1, 0}, {0, 0, 1}}},
	                         Sample{{{1, 2, 3}, {-1, 3, 4}, {0, 0, 1}, {1, 2, std::nextafter(3., 4.)}}}};
	for (const auto& points : samples)
	{
		std::array order{0, 1, 2, 3};
		do
		{
			if (!check({points[order[0]], points[order[1]], points[order[2]], points[order[3]]}))
				return false;
		}
		while (std::next_permutation(order.begin(), order.end()));
	}
	const auto a = linalg::make_vec(0., 0.);
	const auto b = linalg::make_vec(0x1p-600, 0.);
	const auto c = linalg::make_vec(0., 0x1p-600);
	const auto nan = linalg::make_vec(std::numeric_limits<double>::quiet_NaN(), 0.);
	if (orientation(a, b, c) != Orientation::positive || orientation(a, b, nan))
		return false;
	const auto old = _mm_getcsr();
	const float tiny = std::numeric_limits<float>::denorm_min();
	const auto x = linalg::make_vec(tiny, 0.f), y = linalg::make_vec(0.f, tiny);
	_mm_setcsr(old | (1u << 6) | (1u << 15));
	const auto result = orientation(linalg::Vec2<float>{}, x, y);
	_mm_setcsr(old);
	return result == Orientation::positive;
}
