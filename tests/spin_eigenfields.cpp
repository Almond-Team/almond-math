#include "almond/math/discrete/spin_transform.hpp"
#include "cases/refine.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	bool spin_eigenfields()
	{
		using namespace discrete;
		cases::Mesh input(cases::refine(cases::sphere()));
		auto& c = input.c;
		auto m = Metric::from_positions(c, input.x).value();
		auto op = SurfaceDirac::prepare(c, m, input.x).value();
		sp::Vector rho(c.count(2));
		auto p = SpinPencil::prepare(c, op, rho).value();
		auto free = minimize(p);
		if (!free || free->multiplicity[0] != 4 || std::abs(free->eigenvalues[0]) > 1e-10)
			return false;
		for (auto& q : free->lambda)
			if (length(q - identity_spin()) > 1e-8)
				return false;
		auto modes = signed_spectrum(p);
		if (!modes || modes->common_kernel != 4 || modes->infinite != 12 || modes->modes.size() != 8 ||
		    modes->modes.front().gamma >= 0 || modes->modes.back().gamma <= 0)
			return false;
		for (auto& mode : modes->modes)
			if (mode.residual > 1e-9)
				return false;
		rho[0] = .8;
		auto edited = minimize(SpinPencil::prepare(c, op, rho).value(), {}, false);
		if (!edited || edited->eigenvalues[0] <= 0 || edited->eigen_residual[0] > 1e-8)
			return false;
		auto x = pack(edited->lambda);
		if (std::abs(sp::dot(x, *op.vertex_mass.apply(x)) - 1) > 1e-10)
			return false;
		cases::Mesh disk(cases::square());
		auto surface = SurfaceDirac::prepare(disk.c, *Metric::from_positions(disk.c, disk.x), disk.x).value();
		auto open = SpinPencil::prepare(disk.c, surface, sp::Vector(2)).value();
		return signed_spectrum(open).error().reason == SpinError::not_hermitian && minimize(open).has_value();
	}
} // namespace almond::math::tests
