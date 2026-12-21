#include <cstdio>
#include <geometrycentral/surface/heat_method_distance.h>
#include <geometrycentral/surface/manifold_surface_mesh.h>
#include <geometrycentral/surface/vertex_position_geometry.h>
#include <igl/heat_geodesics.h>
#include <igl/massmatrix.h>

#include "../../tests/cases/discrete.hpp"
#include "almond/math/discrete/heat.hpp"
int main()
{
	using namespace almond::math;
	using namespace discrete;
	for (Id n : {4uz, 8uz, 16uz})
	{
		auto input = tests::cases::plane(n);
		tests::cases::Mesh mesh(input);
		auto& c = mesh.c;
		auto& x = mesh.x;
		Id source = x.size() / 2;
		Eigen::MatrixXd v(x.size(), 3);
		Eigen::MatrixXi f(input.faces.size(), 3);
		for (Id i = 0; i < x.size(); ++i)
			for (Id j = 0; j < 3; ++j)
				v(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) = x[i][j];
		for (Id i = 0; i < input.faces.size(); ++i)
			for (Id j = 0; j < 3; ++j)
				f(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) = static_cast<int>(input.faces[i][j]);
		namespace gc = geometrycentral::surface;
		gc::ManifoldSurfaceMesh surface(f);
		gc::VertexPositionGeometry geom(surface, v);
		gc::HeatMethodDistanceSolver solver(geom, 1., false);
		auto central = solver.computeDistance(surface.vertex(source));
		auto base = HeatPlan::prepare(c, x).value();
		auto time = base.times()[0];
		igl::HeatGeodesicsData<double> data;
		if (!igl::heat_geodesics_precompute(v, f, time, data))
			return 2;
		Eigen::VectorXi src(1);
		src[0] = static_cast<int>(source);
		Eigen::VectorXd dist;
		igl::heat_geodesics_solve(data, src, dist);
		Eigen::SparseMatrix<double> mass;
		igl::massmatrix(v, f, igl::MASSMATRIX_TYPE_DEFAULT, mass);
		HeatOptions opt;
		opt.time = time;
		opt.rule = TimeRule::absolute;
		auto solve = [&]()
		{
			return HeatPlan::prepare(c, x, opt).value().distance(c, std::array{Source::vertex(source)}).value();
		};
		auto a = solve();
		opt.poisson_shift = 1e-6;
		auto b = solve();
		opt.poisson_shift = 0;
		for (Id i = 0; i < x.size(); ++i)
			opt.diagonal_mass.push_back(mass.coeff(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(i)));
		auto m = solve();
		opt.boundary = HeatBoundary::average;
		auto avg = solve();
		double gc_error = 0, igl_error = 0, rms = 0, shift = 0, mass_delta = 0, boundary_delta = 0;
		for (Id i = 0; i < x.size(); ++i)
		{
			double e = a.values[i] - linalg::length(x[i] - x[source]);
			rms += e * e;
			gc_error = std::max(gc_error, std::abs(central[surface.vertex(i)] - b.values[i]));
			igl_error = std::max(igl_error, std::abs(dist[static_cast<Eigen::Index>(i)] - avg.values[i]));
			shift = std::max(shift, std::abs(a.values[i] - b.values[i]));
			mass_delta = std::max(mass_delta, std::abs(a.values[i] - m.values[i]));
			boundary_delta = std::max(boundary_delta, std::abs(m.values[i] - avg.values[i]));
		}
		std::printf(
			"n=%zu t=%.9g rms=%.8g heat=%.3g poisson=%.3g gc=%.5g igl=%.5g shift=%.5g mass=%.5g boundary=%.5g\n", n,
			time, std::sqrt(rms / static_cast<double>(x.size())), a.heat_residual, a.poisson_residual, gc_error,
			igl_error, shift, mass_delta, boundary_delta);
		if (!(gc_error < 1e-8 && igl_error < 1e-8))
			return 3;
	}
}
