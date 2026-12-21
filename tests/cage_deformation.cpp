#include "../examples/harmonic_cage.hpp"
#include "cases/discrete.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	bool cage_deformation()
	{
		using namespace discrete;
		examples::HarmonicSquare square;
		auto cage = square.prepare().value();
		auto w = cage.weights(square.vertices).value();
		if (w.residual > 1e-12 || std::abs(w.rows[8][1] - .25) > 1e-12 || w.rows[4][1] != .5 || !w.nonnegative(1e-12) ||
		    cage.locator().locate(square.vertices[8])->cell != 0)
			return false;
		if (cage.locator().locate(linalg::make_vec(1.1, 0., 0.)) ||
		    square.prepare()->deform(w, Positions{square.vertices}.first(4)).error() != DomainError::stale)
			return false;
		for (double shear : {0., .75})
		{
			auto pose = square.vertices;
			for (auto& x : pose)
			{
				x[0] += 2 + shear * x[1];
				x[1] -= 1;
			}
			auto control = Positions{pose}.first(4);
			auto a = cage.deform(w, control).value(), b = cage.deform(square.vertices, control).value();
			if (a.solves || b.solves != 2 || b.additional_bytes == 0 ||
			    a.additional_bytes != 9uz * 4 * sizeof(double) || cage.counters().factorizations != 1)
				return false;
			for (Id i = 0; i < 9; ++i)
				if (linalg::length(a.positions[i] - pose[i]) > 1e-11 ||
				    linalg::length(a.positions[i] - b.positions[i]) > 1e-11)
					return false;
		}
		square.bindings.pop_back();
		if (square.prepare().error() != DomainError::missing_boundary)
			return false;
		cases::Mesh fan(cases::fan());
		std::array bindings{Binding{0, {0}}, Binding{1, {1}}, Binding{2, {2}}, Binding{3, {3}}};
		auto f = Cage::prepare(2, fan.c, fan.x, Positions{fan.x}.first(4), bindings).value();
		auto fw = f.weights(Positions{fan.x}.last(1)).value();
		std::array expected{-7., 105., 57., 105.};
		for (Id j = 0; j < 4; ++j)
			if (std::abs(fw.rows[0][j] - expected[j] / 260) > 1e-11)
				return false;
		if (fw.nonnegative() || std::abs(fw.minimum + 7. / 260) > 1e-11)
			return false;
		cases::Mesh t(cases::tetrahedron());
		auto points = t.x;
		points.push_back(linalg::make_vec(.5, .25, .125));
		if (Cage::prepare(3, t.c, t.x, t.x, bindings))
			return false;
		std::vector<topology::Tet> tet;
		for (Id i = 0; i < 4; ++i)
		{
			auto [a, b, c] = t.c.face(i);
			tet.push_back({a, b, c, 4});
		}
		auto vol = Complex::make<4>(5, tet).value();
		for (auto& b : bindings)
			b.parent = {b.node, (b.node + 1) % 4, (b.node + 2) % 4};
		auto volume = Cage::prepare(3, vol, points, t.x, bindings).value();
		auto z = volume.weights(Positions{points}.last(1)).value();
		for (Id i = 0; i < 4; ++i)
			if (std::abs(z.rows[0][i] - std::array{.125, .5, .25, .125}[i]) > 1e-10)
				return false;
		auto extra = Complex::make<4>(6, tet).value();
		points.push_back(Vec{});
		if (Cage::prepare(3, extra, points, t.x, bindings).error() != DomainError::unconstrained)
			return false;
		bindings[2].parent = {0, 1, 3};
		return Cage::prepare(3, vol, Positions{points}.first(5), t.x, bindings).error() == DomainError::invalid_parent;
	}
} // namespace almond::math::tests
