#pragma once
#include "almond/math/lie/group.hpp"
#include "almond/math/linalg/quaternion.hpp"
#include "almond/math/sampling/geometric.hpp"

namespace almond::math::sampling
{
	template <class Frame = void>
	[[nodiscard]] auto haar_so2(probability::Support s, double u) noexcept
		-> geometric_detail::Draw<lie::SO<2, double, Frame>, probability::Measure::normalized_haar>
	{
		if (!geometric_detail::unit(u))
			return std::unexpected(NumericError::invalid_argument);
		using R = lie::SO<2, double, Frame>;
		typename R::Matrix m;
		const double t = geometric_detail::tau * u;
		m(0, 0) = m(1, 1) = std::cos(t);
		m(1, 0) = std::sin(t);
		m(0, 1) = -m(1, 0);
		auto rotation = R::from_matrix(m);
		if (!rotation)
			return std::unexpected(rotation.error());
		return geometric_detail::result<probability::Measure::normalized_haar>(s, *rotation, 1);
	}

	/// Two circular phases and a uniform squared radius split produce a uniform point on S^3.
	template <class Frame = void>
	[[nodiscard]] auto haar_so3(probability::Support s, double u, double v, double w) noexcept
		-> geometric_detail::Draw<lie::SO<3, double, Frame>, probability::Measure::normalized_haar>
	{
		using namespace geometric_detail;
		if (!unit(u) || !unit(v) || !unit(w))
			return std::unexpected(NumericError::invalid_argument);
		const double a = std::sqrt(1 - u), b = std::sqrt(u);
		const auto q = linalg::UnitQuat<double, Frame, Frame>::from_quat(linalg::Quat<double>{
			b * std::cos(tau * w), a * std::sin(tau * v), a * std::cos(tau * v), b * std::sin(tau * w)});
		if (!q)
			return std::unexpected(q.error());
		auto rotation = lie::SO<3, double, Frame>::from_matrix(linalg::to_matrix(*q));
		if (!rotation)
			return std::unexpected(rotation.error());
		return result<Measure::normalized_haar>(s, *rotation, 1);
	}
} // namespace almond::math::sampling
