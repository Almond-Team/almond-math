#include "almond/math/fractals/parameters.hpp"
#include "extended_cases.hpp"

namespace almond::math::tests
{
	auto fractal_parameters() -> bool
	{
		using namespace fractals;
		Parameter<double> scale{"width", 1, .01, 100, .1, 10, Impact::samples, Interpolation::logarithmic};
		Parameter<unsigned> map{"kind", 0, 0, 9, 0, 4, Impact::series},
			dim{"dimension", 2, 2, 8, 2, 4, Impact::structure};
		double x = 1;
		unsigned n = 2;
		if (!scale.edit(x, 3) || scale.edit(x, NAN) || x != 3 || scale.mix(1, 9, 0) != 1 || scale.mix(1, 9, 1) != 9 ||
		    std::abs(*scale.mix(1, 9, .5) - 3) > 1e-12 || map.mix(1, 4, .49) != 1 || map.mix(1, 4, .5) != 4 ||
		    dim.edit(n, 4) || n != 2)
			return false;
		using S = spin::Spin4<double>;
		auto q = [](double t)
		{
			return S::Unit::from_quat({std::cos(t), std::sin(t), 0, 0}).value();
		};
		S target{q(.2), q(2.)};
		RotationParameter<double> r{"orientation"};
		for (double t : {0., .5, 1.})
		{
			auto y = r.mix(r.initial, target, t);
			if (!y || linalg::frobenius_norm(y->matrix() - S{q(.2 * t), q(2 * t)}.matrix()) > 1e-11)
				return false;
		}
		return !r.mix(target, target, -1);
	}
} // namespace almond::math::tests
