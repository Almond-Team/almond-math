#include "almond/math/discrete/mass.hpp"
#include "cases/discrete.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	bool triangle_masses()
	{
		using namespace discrete;
		cases::Mesh m(cases::square());
		auto& c = m.c;
		auto h = triangle_stars(c, m.x).value();
		auto diag = c.find(topology::Edge{0, 2})->id;
		if (h.positive(1) || h.weights[1][diag] != 0 || std::abs(h.weights[2][0] - 2) > 1e-13 ||
		    std::abs(h.weights[2][1] - 2) > 1e-13)
			return false;
		for (Id i = 0; i < 4; ++i)
			if (std::abs(h.weights[0][i] - (i % 2 ? 1. / 6 : 1. / 3)) > 1e-12)
				return false;
		for (Id i = 0; i < 5; ++i)
			if (i != diag && std::abs(h.weights[1][i] - .5) > 1e-12)
				return false;
		auto w = Cochain<1>::make(c, sp::Vector(5, 1)).value();
		if (h.star(c, *h.star(c, w), true))
			return false;
		auto k = h.stiffness(c).value(), p = p1_stiffness(c, m.x).value();
		auto b = c.reversed(1, diag).value();
		auto z = triangle_stars(b, m.x)->stiffness(b).value();
		for (Id i = 0; i < 4; ++i)
			for (Id j = 0; j < 4; ++j)
				if (std::abs(k.at(i, j) - p.at(i, j)) > 1e-12 || k.at(i, j) != z.at(i, j))
					return false;
		sp::Vector x{0, 1, 1, 0};
		if (std::abs(sp::dot(x, *k.apply(x)) - 1) > 1e-12 || sp::norm(*k.apply(sp::Vector(4, 1))) > 1e-12)
			return false;
		cases::Mesh t(cases::Surface{{{0, 0, 0}, {1, 0, 0}, {.5, .9, 0}}, {{0, 1, 2}}});
		auto a = triangle_stars(t.c, t.x).value();
		auto v = Cochain<1>::make(t.c, {1, 2, 3}).value();
		auto y = a.star(t.c, v).value();
		if (!a.positive(1) || std::abs(a.star(t.c, y)->values()[1] + 2) > 1e-12 ||
		    std::abs(a.star(t.c, y, true)->values()[1] - 2) > 1e-12)
			return false;
		t.x[2][1] = .1;
		auto signed_h = triangle_stars(t.c, t.x).value();
		return !signed_h.positive(1) && signed_h.weights[1][t.c.find(topology::Edge{0, 1})->id] < 0;
	}
} // namespace almond::math::tests
