#include <numbers>
#include <numeric>

#include "almond/math/discrete/surface.hpp"
#include "cases/discrete.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	bool intrinsic_surfaces()
	{
		using namespace discrete;
		constexpr double pi = std::numbers::pi;
		auto near = [](double a, double b)
		{
			return std::abs(a - b) < 1e-10;
		};
		auto sum = [](auto& v)
		{
			return std::accumulate(v.begin(), v.end(), 0.);
		};
		cases::Mesh disk(cases::square());
		auto& c = disk.c;
		if (Metric::from_lengths(c, sp::Vector(5, 0)).error().reason != SurfaceError::length)
			return false;
		std::array<Triple, 2> bad{Triple{1, 1, 1}, Triple{1, 1, 2}};
		if (Metric::from_faces(c, bad).error().reason != SurfaceError::inconsistent)
			return false;
		auto tri = Complex::surface(3, std::array<topology::Face, 1>{{{0, 1, 2}}}).value();
		if (Metric::from_lengths(tri, Triple{1, 1, 2}).error().reason != SurfaceError::collapsed ||
		    Metric::from_lengths(tri, Triple{1, 1, 3}).error().reason != SurfaceError::triangle_inequality)
			return false;
		for (double s : {1e-50, 1., 1e50})
		{
			auto m = Metric::from_lengths(tri, Triple{s * std::sqrt(2.), s, s}).value();
			if (!near(m.faces[0].area / s / s, .5) || !near(m.faces[0].angles[0], pi / 2) ||
			    !near(m.faces[0].gradients[1].real * s, 1.))
				return false;
		}
		auto square = Metric::from_positions(c, disk.x).value();
		auto diag = c.find(topology::Edge{0, 2})->id;
		if (!near(sum(square.turn), 2 * pi) || !near(square.weights[diag], 0))
			return false;
		auto gc = [&](auto& mesh)
		{
			auto m = Metric::from_positions(mesh.c, mesh.x).value();
			auto stars = triangle_stars(mesh.c, mesh.x).value();
			for (Id i = 0; i < mesh.c.count(2); ++i)
			{
				auto& f = mesh.c.cell(2, i);
				for (Id j = 0; j < 3; ++j)
				{
					double a = m.lengths[f.boundary[j].id], b = m.lengths[f.boundary[(j + 1) % 3].id],
						   d = m.lengths[f.boundary[(j + 2) % 3].id];
					double h = .5 * (a + b + d);
					if (!near(std::sqrt(h * (h - a) * (h - b) * (h - d)), m.faces[i].area) ||
					    !near(std::acos((b * b + d * d - a * a) / (2 * b * d)), m.faces[i].angles[j]))
						return false;
				}
			}
			for (Id i = 0; i < m.weights.size(); ++i)
				if (!near(m.weights[i], stars.weights[1][i]))
					return false;
			return true;
		};
		cases::Mesh t(cases::tetrahedron());
		if (!gc(t) || !gc(disk))
			return false;
		auto m = Metric::from_positions(t.c, t.x).value();
		auto loop = vertex_loop(t.c, 0).value();
		auto r = m.along(t.c, loop).value();
		if (!near(sum(m.defect), 4 * pi) || !near(angle(r), pi / 2) ||
		    !near(angle(m.along(t.c, loop, sp::Vector{.1, .2, -.3, 1.}).value()), pi / 2))
			return false;
		std::ranges::reverse(loop);
		if (!near(angle(r * m.along(t.c, loop).value()), 0))
			return false;
		cases::Mesh plane(cases::plane(2));
		auto flat = Metric::from_positions(plane.c, plane.x).value();
		if (!near(angle(flat.along(plane.c, *vertex_loop(plane.c, 4)).value()), 0) || !near(flat.defect[4], 0))
			return false;
		SurfacePlan plan;
		plan.update(c, disk.x).value();
		auto before = plan.revisions();
		disk.x[3] = linalg::make_vec(.5, .5, std::sqrt(.5));
		plan.update(c, disk.x).value();
		if (before.metric != plan.revisions().metric || before.embedding == plan.revisions().embedding ||
		    !near(std::abs(plan.embedding().dihedral[diag].value()), pi / 2))
			return false;
		for (auto& x : disk.x)
			x = linalg::make_vec(-x[1], x[0], x[2]);
		plan.update(c, disk.x).value();
		disk.x[3][2] += .1;
		plan.update(c, disk.x).value();
		plan.update(c, disk.x, 4).value();
		auto other = Complex::surface(4, std::array{topology::Face{0, 1, 3}, topology::Face{1, 2, 3}}).value();
		plan.update(other, disk.x, 4).value();
		auto count = plan.counts();
		return !square.stiffness(other) && count.connectivity == 2 && count.intrinsic == 3 && count.extrinsic == 5 &&
		       count.attributes == 3;
	}
} // namespace almond::math::tests
