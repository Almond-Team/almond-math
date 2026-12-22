#pragma once
#include "almond/math/gs/geometry.hpp"
#include "almond/math/linalg/quaternion.hpp"

namespace almond::math::gs
{
	enum class QuaternionOrder
	{
		wxyz,
		xyzw
	};

	template <class T = float, class F = void>
	struct Parameters
	{
		geometry::Point<T, F> center{};
		linalg::Vec3<T, F> log_scale{};
		std::array<T, 4> quaternion{1, 0, 0, 0};
		T logit{};
		QuaternionOrder order = QuaternionOrder::wxyz;
	};

	template <class T = float, class F = void>
	struct Physical
	{
		geometry::Point<T, F> center{};
		linalg::Vec3<T, F> scale = linalg::make_vec<T, F>(T(1), T(1), T(1));
		linalg::UnitQuat<T, F> orientation = linalg::UnitQuat<T, F>::identity();
		T alpha{1};

		[[nodiscard]] auto geometry_value() const -> Geometry<T, F>
		{
			return {center, linalg::compose(linalg::to_matrix(orientation), linalg::diagonal(scale))};
		}
	};

	template <std::floating_point T>
	[[nodiscard]] auto sigmoid(T v) noexcept -> T
	{
		auto e = std::exp(-std::abs(v));
		return v >= 0 ? T(1) / (T(1) + e) : e / (T(1) + e);
	}

	template <class T, class F>
	[[nodiscard]] auto activate(const Parameters<T, F>& p) -> std::expected<Physical<T, F>, NumericError>
	{
		if (!detail::finite(p.center.coordinates()) || !detail::finite(p.log_scale) || !std::isfinite(p.logit))
			return std::unexpected(NumericError::non_finite);
		auto [a, b, c, d] = p.quaternion;
		if (p.order != QuaternionOrder::wxyz && p.order != QuaternionOrder::xyzw)
			return std::unexpected(NumericError::invalid_argument);
		auto q = linalg::UnitQuat<T, F>::from_quat(p.order == QuaternionOrder::wxyz ? linalg::Quat<T>{a, b, c, d} :
		                                                                              linalg::Quat<T>{d, a, b, c});
		if (!q)
			return std::unexpected(q.error());
		Physical<T, F> out{p.center, {}, *q, sigmoid(p.logit)};
		for (size_t i = 0; i < 3; ++i)
		{
			auto s = std::exp(p.log_scale[i]);
			if (!(s > 0) || !std::isfinite(s))
				return std::unexpected(NumericError::out_of_range);
			out.scale[i] = s;
		}
		return out;
	}

	template <class T, class F>
	[[nodiscard]] auto parameterize(const Physical<T, F>& p, QuaternionOrder order = QuaternionOrder::wxyz)
		-> std::expected<Parameters<T, F>, NumericError>
	{
		if (!detail::finite(p.center.coordinates()) || !detail::finite(p.scale) || !std::isfinite(p.alpha))
			return std::unexpected(NumericError::non_finite);
		if (!(p.alpha > 0 && p.alpha < 1) || (order != QuaternionOrder::wxyz && order != QuaternionOrder::xyzw))
			return std::unexpected(NumericError::invalid_argument);
		const auto q = p.orientation.raw().coefficients();
		Parameters<T, F> result;
		result.order = order;
		result.center = p.center;
		result.logit = std::log(p.alpha) - std::log1p(-p.alpha);
		for (size_t i = 0; i < 4; ++i)
			result.quaternion[i] = q[(i + (order == QuaternionOrder::xyzw ? 1 : 0)) % 4];
		for (size_t i = 0; i < 3; ++i)
		{
			if (p.scale[i] <= 0)
				return std::unexpected(NumericError::invalid_argument);
			result.log_scale[i] = std::log(p.scale[i]);
		}
		return result;
	}
} // namespace almond::math::gs
