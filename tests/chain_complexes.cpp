#include "almond/math/topology/chains.hpp"
#include "cases/surfaces.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	bool chain_complexes()
	{
		using namespace topology;
		auto zero = [](const Chain& c)
		{
			return std::ranges::all_of(c,
			                           [](auto x)
			                           {
										   return x == 0;
									   });
		};
		auto t = Complex::make<4>(5, std::array{Tet{2, 0, 1, 3}, Tet{1, 0, 2, 4}}).value();
		for (auto& c : {t, t.reversed(1, 2).value(), t.reversed(2, 1).value()})
		{
			for (Id k = 2; k <= 3; ++k)
			{
				Chain x(c.count(k), -3);
				x[0] = 7;
				if (!zero(*boundary(c, k - 1, *boundary(c, k, x))))
					return false;
				Chain y(c.count(k - 2), -7);
				y[1] = 5;
				if (!zero(*coboundary(c, k - 1, *coboundary(c, k - 2, y))))
					return false;
			}
		}
		auto mesh = [](const cases::Surface& s)
		{
			return Complex::surface(s.points.size(), s.faces).value();
		};
		auto disk = mesh(cases::square());
		auto bd = Relative::boundary(disk).value();
		if (!zero(*boundary(disk, 2, Chain{1, 1}, bd)) || homology(disk, Field::real, 1e-10, bd)->betti[2] != 1)
			return false;
		Relative::Selection invalid;
		invalid[1] = {1};
		if (Relative::quotient(disk, invalid) ||
		    boundary(disk, 2, Chain{std::numeric_limits<std::int64_t>::min(), 1}).error().issue != Issue::overflow)
			return false;
		std::array rp{Face{0, 1, 2}, Face{0, 1, 3}, Face{0, 2, 4}, Face{0, 3, 5}, Face{0, 4, 5},
		              Face{1, 2, 5}, Face{1, 3, 4}, Face{1, 4, 5}, Face{2, 3, 4}, Face{2, 3, 5}};
		auto projective = *Complex::surface(6, rp);
		auto two = cases::sphere();
		for (auto f : cases::sphere().faces)
			two.faces.push_back({f[0] + 6, f[1] + 6, f[2] + 6});
		two.points.resize(12);
		auto check = [&](auto c, Field field, Id a, Id b, Id d)
		{
			auto h = homology(c, field, 1e-10).value();
			if (h.betti != Tet{a, b, d, 0} ||
			    h.euler != static_cast<std::ptrdiff_t>(a + d) - static_cast<std::ptrdiff_t>(b))
				return false;
			for (auto& cycle : h.representatives[1])
			{
				Chain x;
				for (auto val : cycle)
					x.push_back(std::llround(val));
				auto y = boundary(c, 1, x).value();
				if (field == Field::mod2)
					for (auto& i : y)
						i %= 2;
				if (!zero(y))
					return false;
			}
			return true;
		};
		for (auto f : {Field::real, Field::mod2})
			if (!check(mesh(cases::sphere()), f, 1, 0, 1) || !check(mesh(cases::torus()), f, 1, 2, 1) ||
			    !check(mesh(two), f, 2, 0, 2) || !check(projective, f, 1, f == Field::mod2, f == Field::mod2))
				return false;
		for (auto s : {cases::ring(), cases::torus()})
		{
			auto c = mesh(s);
			auto r = Relative::boundary(c).value();
			for (bool relative : {false, true})
			{
				auto g = tree_cotree(c, relative).value();
				if (g.cycles.size() != (s.faces.size() == 8 ? 1u : 2u))
					return false;
				for (Id i = 0; i < g.cycles.size(); ++i)
				{
					if (!zero(*boundary(c, 1, g.cycles[i], relative ? r : Relative{})) ||
					    !zero(*coboundary(c, 1, g.dual_cycles[i])))
						return false;
					for (Id j = 0; j < g.cycles.size(); ++j)
						if (g.intersections[i][j] != (i == j))
							return false;
				}
			}
		}
		return true;
	}
} // namespace almond::math::tests
