#pragma once

#include <cmath>

#include "almond/math/fractals/subdivision.hpp"
#include "almond/math/linalg/vector_ops.hpp"

namespace almond::math::fractals::recursive
{
	using XY = linalg::Vec2<double>;
	struct Segment
	{
		XY a, b;
	};
	inline auto quarter(XY v) -> XY
	{
		return linalg::make_vec(-v[1], v[0]);
	}
	enum class Curve
	{
		cantor,
		koch,
		dragon,
		hilbert,
		peano
	};
	inline auto curve(Curve f, unsigned level, Limits limit, auto&& sink,
	                  Segment root = {XY{}, linalg::make_vec(1., 0.)}) -> Result<Traversal>
	{
		if (level == 0)
			return traverse(
				root, 0, 1, limit,
				[](Segment a, auto)
				{
					return a;
				},
				sink);
		if (f == Curve::hilbert || f == Curve::peano)
		{
			struct Square
			{
				XY a, x, y;
			};
			auto x = root.b - root.a;
			bool h = f == Curve::hilbert;
			auto n = power(h ? 4 : 9, level, limit.depth);
			if (!n)
				return std::unexpected(n.error());
			Traversal t{0, *n - 1};
			if (!limit.objects)
				return t;
			XY prev{};
			auto r = traverse(
				Square{root.a, x, quarter(x)}, level, h ? 4 : 9, {limit.depth},
				[=](Square s, unsigned i) -> Square
				{
					auto u = scale(s.x, 1. / (h ? 2 : 3)), v = scale(s.y, 1. / (h ? 2 : 3));
					auto a = s.a;
					if (h)
					{
						switch (i)
						{
							case 0:
								return {a, v, u};
							case 1:
								return {a + v, u, v};
							case 2:
								return {a + u + v, u, v};
							default:
								return {a + s.x + v, scale(v, -1.), scale(u, -1.)};
						}
					}
					unsigned y = i / 3, k = y == 1 ? 2 - i % 3 : i % 3;
					return {a + scale(u, double(k + y % 2)) + scale(v, double(y + k % 2)), scale(u, y % 2 ? -1. : 1.),
					        scale(v, k % 2 ? -1. : 1.)};
				},
				[&](Path p, Square s)
				{
					auto b = s.a + scale(s.x + s.y, .5);
					if (p.id)
					{
						++t.emitted;
						if (!sink(Path{p.id - 1, p.level}, Segment{prev, b}) || t.emitted == limit.objects)
							return false;
					}
					prev = b;
					return true;
				});
			if (!r)
				return std::unexpected(r.error());
			return t;
		}
		struct Step
		{
			Segment edge;
			bool reverse;
		};
		return traverse(
			Step{root, false}, level, f == Curve::koch ? 4 : 2, limit,
			[=](Step s, unsigned i) -> Step
			{
				auto [a, b] = s.edge;
				auto d = b - a;
				if (f == Curve::dragon)
				{
					auto m = a + scale(d + scale(quarter(d), s.reverse ? -1. : 1.), .5);
					return {i ? Segment{m, b} : Segment{a, m}, i != 0};
				}
				auto u = scale(d, 1. / 3.);
				if (f == Curve::cantor)
					return {i ? Segment{b - u, b} : Segment{a, a + u}, false};
				const XY v[] = {a, a + u, a + scale(d, .5) + scale(quarter(d), std::sqrt(3.) / 6), b - u, b};
				return {{v[i], v[i + 1]}, false};
			},
			[&](Path p, Step s)
			{
				return sink(p, s.edge);
			});
	}
	inline auto snowflake(unsigned level, Limits limit, auto&& sink) -> Result<Traversal>
	{
		auto n = power(4, level, limit.depth);
		if (!n || *n > UINT64_MAX / 3)
			return std::unexpected(NumericError::out_of_range);
		XY v[] = {XY{}, linalg::make_vec(1., 0.), linalg::make_vec(.5, -std::sqrt(3.) * .5)};
		Traversal t{0, *n * 3};
		bool more = true;
		for (unsigned i = 0; i < 3 && more && t.emitted < limit.objects; ++i)
		{
			auto part = curve(Curve::koch, level, {limit.depth, limit.objects - t.emitted},
			                  [&](Path p, Segment s)
			                  {
								  p.id += i * *n;
								  ++t.emitted;
								  more = sink(p, s);
								  return more;
							  },
			                  {v[i], v[(i + 1) % 3]});
			if (!part)
				return std::unexpected(part.error());
		}
		return t;
	}
	inline auto pythagoras(unsigned level, Limits limit, auto&& sink) -> Result<Traversal>
	{
		auto n = power(2, level, limit.depth);
		if (!n)
			return std::unexpected(n.error());
		Traversal t{0, (*n - 1) * 2 + 1};
		auto draw = [&](auto&& self, Path p, XY a, XY b) -> bool
		{
			if (t.emitted >= limit.objects)
				return false;
			auto d = quarter(b - a), u = a + d, v = b + d, m = u + scale(b - a + d, .5);
			++t.emitted;
			if (!sink(p, std::array{a, b, v, u}))
				return false;
			return p.level == level ||
			       (self(self, {2 * p.id, p.level + 1}, u, m) && self(self, {2 * p.id + 1, p.level + 1}, m, v));
		};
		draw(draw, {}, XY{}, linalg::make_vec(1., 0.));
		return t;
	}
} // namespace almond::math::fractals::recursive
