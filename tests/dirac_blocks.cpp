#include "almond/math/discrete/spin_transform.hpp"
#include "cases/discrete.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	bool dirac_blocks()
	{
		using namespace discrete;
		cases::Mesh input(cases::Surface{{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}, {{0, 1, 2}}});
		auto& c = input.c;
		auto m = Metric::from_positions(c, input.x).value();
		auto op = SurfaceDirac::prepare(c, m, input.x).value();
		auto i = basis_spin(1), j = basis_spin(2), k = basis_spin(3), one = identity_spin();
		auto apply = [&](auto& a, Spinors v)
		{
			return unpack(*a.apply(pack(v)))[0];
		};
		Spinors f{{}, i, j};
		if (length(apply(op.d, f) + 2. * k) > 1e-12 || length(apply(op.d, {{}, one, {}}) - j) > 1e-12 ||
		    length(apply(op.d, {{}, {}, one}) + i) > 1e-12)
			return false;
		for (auto* a : {&op.d, &op.b})
		{
			Quaternion q{.1, -.2, 1.3, 2.4};
			if (length(apply(*a, {{}, i * q, j * q}) - apply(*a, f) * q) > 1e-12)
				return false;
			auto w = pack(Spinors{q}), x = pack(f);
			auto adj = op.adjoint(*a).value();
			if (std::abs(sp::dot(*a->apply(x), *op.face_mass.apply(w)) -
			             sp::dot(*op.vertex_mass.apply(x), *adj.apply(w))) > 1e-12)
				return false;
		}
		for (double sign : {1., -1.})
		{
			auto plane = tangent_space(i.imaginary(), (i * sign).imaginary()).value();
			for (Id r = 0; r < 2; ++r)
				if (std::abs(inner(plane[r], basis_spin((sign == 1 ? 0 : 2) + r)) - 1) > 1e-12)
					return false;
		}
		TangentCondition t{0, i.imaginary(), -i.imaginary()};
		auto p = SpinPencil::prepare(c, op, sp::Vector{0}, std::array{t}).value();
		auto x = unpack(*p.basis.apply(sp::Vector(10, 1)));
		return p.basis.cols() == 10 && length(i * x[0] + x[0] * i) < 1e-12 &&
		       !SpinPencil::prepare(c, op, sp::Vector{0},
		                            std::array{t, TangentCondition{0, i.imaginary(), i.imaginary()}});
	}
} // namespace almond::math::tests
