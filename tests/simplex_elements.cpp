#include "almond/math/geometry/p1.hpp"
#include "almond/math/geometry/triangle_query.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	bool simplex_elements()
	{
		using namespace geometry;
		using S = Simplex<2, double>;
		using P = S::Position;
		P o{}, x{linalg::make_vec(1., 0., 0.)}, y{linalg::make_vec(0., 1., 0.)}, z{linalg::make_vec(0., 0., 1.)};
		auto tri = *S::make({o, x, y});
		auto d = tri.differentials().value();
		if (d[0][0] != -1 || d[0][1] != -1 || S::make({x, x, y})->differentials())
			return false;
		std::array<P, 3> verts{o, x, y};
		std::array<int, 3> order{0, 1, 2};
		auto eq = [](double a, double b)
		{
			return std::abs(a - b) < 1e-12;
		};
		do
		{
			auto q = S::make({verts[order[0]], verts[order[1]], verts[order[2]]})->differentials().value();
			for (std::size_t i = 0; i < 3; ++i)
				for (std::size_t j = 0; j < 3; ++j)
				{
					if (!eq(q[i][j], d[order[i]][j]))
						return false;
					double sum{};
					for (std::size_t k = 0; k < 3; ++k)
						sum += verts[order[k]].coordinates()[i] * q[k][j];
					if (!eq(sum, i == j && i < 2 ? 1 : 0))
						return false;
				}
		}
		while (std::next_permutation(order.begin(), order.end()));
		auto ray = Ray<double>::make(P{linalg::make_vec(.125, .25, 1.)},
		                             *UnitDirection<double>::make(Direction<double>{linalg::make_vec(0., 0., -1.)}));
		auto hit = intersect(*ray, *Triangle<double>::make(o, x, y))->hit.value();
		auto outside = tri.project(P{linalg::make_vec(2., 0., 0.)}).value();
		if (hit.barycentric != tri.barycentric(hit.point).value() || outside.contained || outside.barycentric[0] != -1)
			return false;
		auto check = [&](auto p, double expected)
		{
			double total{};
			for (std::size_t i = 0; i < p.mass.size(); ++i)
			{
				double mass{}, stiff{};
				for (std::size_t j = 0; j < p.mass.size(); ++j)
				{
					mass += p.mass[i][j];
					stiff += p.stiffness[i][j];
				}
				if (!eq(mass, p.lumped[i]) || !eq(stiff, 0))
					return false;
				total += mass;
			}
			return eq(total, expected);
		};
		auto line = P1<1>::prepare(*Simplex<1, double>::make({o, x})).value();
		auto face = P1<2>::prepare(tri).value();
		auto cell = P1<3>::prepare(*Simplex<3, double>::make({o, x, y, z})).value();
		auto grad = cell.gradient({0, 1, 2, -1});
		return check(line, 1) && check(face, .5) && check(cell, 1. / 6) && line.energy({1, 3}) == 4 &&
		       face.gradient({1, 3, 4})[1] == 3 && face.energy({1, 3, 4}) == 6.5 &&
		       face.stiffness[0] == std::array{1., -.5, -.5} && eq(cell.energy({0, 1, 2, -1}), 1) && grad[0] == 1 &&
		       grad[1] == 2 && grad[2] == -1 && face.interpolate(std::array{1., 3., 4.}, hit.barycentric) == 2;
	}
} // namespace almond::math::tests
