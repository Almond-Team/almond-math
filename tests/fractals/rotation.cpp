#include "almond/math/geometry/rotated_frame.hpp"
#include "cases.hpp"

namespace almond::math::tests
{
	auto fractal_rotation() -> bool
	{
		using namespace geometry;
		using V = VectorSpace<4>;
		using R = linalg::Givens<V, double>;
		using S = spin::Spin4<double>;
		const double a = .65, b = -.31;
		const std::array planes{R::make(0, 1, a).value(), R::make(2, 3, b).value()};
		const auto q = [](double t)
		{
			return S::Unit::from_quat({std::cos(t), std::sin(t), 0, 0}).value();
		};
		const S rotor{q((a + b) / 2), q((b - a) / 2)};
		const S wrong{rotor.opposite().left, rotor.right};
		const auto matrix = R::compose_sequence(planes);
		if (linalg::frobenius_norm(matrix - rotor.matrix()) > 1e-12 ||
		    linalg::frobenius_norm(matrix - rotor.opposite().matrix()) > 1e-12 ||
		    linalg::frobenius_norm(matrix + wrong.matrix()) > 1e-12 ||
		    linalg::frobenius_norm(linalg::compose(linalg::transpose(matrix), matrix) - linalg::identity<V, double>()) >
		        1e-12 ||
		    std::abs(linalg::determinant(matrix) - 1.) > 1e-12)
			return false;
		const std::array<std::size_t, 2> axes{0, 3};
		const Point<double, void, 4> origin{};
		const auto via_angles = rotated_frame(origin, axes, planes);
		const auto via_spin = rotated_frame(origin, axes, rotor);
		if (!via_angles || !via_spin || linalg::frobenius_norm(via_angles->embedding() - via_spin->embedding()) > 1e-12)
			return false;
		for (const double t : {0., .5, 1.})
		{
			auto step = frame_rotation(S::identity(), rotor.opposite(), t);
			const std::array expected{R::make(0, 1, t * a).value(), R::make(2, 3, t * b).value()};
			if (!step || linalg::frobenius_norm(step->matrix() - R::compose_sequence(expected)) > 1e-12)
				return false;
		}
		return !rotated_frame(origin, std::array<std::size_t, 2>{2, 2}, rotor);
	}
} // namespace almond::math::tests
