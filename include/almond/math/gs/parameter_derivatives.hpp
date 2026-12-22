#pragma once

#include "almond/math/gs/parameters.hpp"
#include "almond/math/tensor/symmetry.hpp"

namespace almond::math::gs
{
	template <typename T, typename F = void>
	struct GeometryVariation
	{
		linalg::Vec3<T, F> center{};
		typename Geometry<T, F>::Factor factor{};
	};
	template <typename T, typename F = void>
	struct PoseVariation
	{
		linalg::Vec3<T, F> translation{}, angular{};
	};
	template <typename T, typename F = void>
	struct ParameterVariation
	{
		linalg::Vec3<T, F> center{}, log_scale{};
		std::array<T, 4> quaternion{};
		T logit{};
	};
	template <typename T, typename F = void>
	struct ActivatedVariation
	{
		GeometryVariation<T, F> geometry{};
		T alpha{};
	};

	/// Left-trivialized increment exp(delta) * pose. The geometry is already in the target frame.
	template <typename T, typename F>
	[[nodiscard]] auto left_pose_jvp(const Geometry<T, F>& g, const PoseVariation<T, F>& delta)
		-> GeometryVariation<T, F>
	{
		GeometryVariation<T, F> out{};
		out.center = delta.translation + linalg::cross(delta.angular, g.center.coordinates());
		for (std::size_t i = 0; i < 3; i++)
			linalg::set_column(out.factor, i, linalg::cross(delta.angular, linalg::column(g.factor, i)));
		return out;
	}
	template <typename T, typename F>
	[[nodiscard]] auto left_pose_vjp(const Geometry<T, F>& g, const GeometryVariation<T, F>& seed)
		-> PoseVariation<T, F>
	{
		PoseVariation<T, F> out{seed.center, linalg::cross(g.center.coordinates(), seed.center)};
		for (std::size_t i = 0; i < 3; i++)
			out.angular = out.angular + linalg::cross(linalg::column(g.factor, i), linalg::column(seed.factor, i));
		return out;
	}

	/// The quaternion tangent is expressed in the caller's component order.
	template <typename T, typename F = void>
	class ActivationAD
	{
	public:
		using Input = ParameterVariation<T, F>;
		using Output = ActivatedVariation<T, F>;
		[[nodiscard]] static auto prepare(const Parameters<T, F>& raw) -> std::expected<ActivationAD, NumericError>
		{
			auto p = activate(raw);
			if (!p)
				return std::unexpected(p.error());
			ActivationAD out{};
			out.offset_ = raw.order == QuaternionOrder::wxyz ? 0 : 3;
			out.geometry_ = p->geometry_value();
			out.alpha_ = p->alpha;
			const auto& q = p->orientation.raw().coefficients();
			out.w_ = q[0];
			out.v_ = linalg::make_vec<T, F>(q[1], q[2], q[3]);
			T norm{};
			for (T x : raw.quaternion)
				norm = std::hypot(norm, x);
			out.gain_ = 2 / norm;
			if (!std::isfinite(out.gain_) || out.gain_ == 0)
				return std::unexpected(NumericError::out_of_range);
			return out;
		}

		[[nodiscard]] auto jvp(const Input& delta) const -> std::expected<Output, NumericError>
		{
			const auto q = [&](std::size_t i)
			{
				return delta.quaternion[(i + offset_) % 4];
			};
			const auto v = linalg::make_vec<T, F>(q(1), q(2), q(3));
			// 2 Im(dq conjugate(q_unit)) / |q| annihilates radial changes of q.
			const auto angular = scale(scale(v, w_) - scale(v_, q(0)) + linalg::cross(v_, v), gain_);
			Output out{};
			out.geometry.center = delta.center;
			for (std::size_t j = 0; j < 3; j++)
			{
				const auto column = linalg::column(geometry_.factor, j);
				linalg::set_column(out.geometry.factor, j,
				                   linalg::cross(angular, column) + scale(column, delta.log_scale[j]));
			}
			out.alpha = alpha_ * (1 - alpha_) * delta.logit;
			if (!detail::finite(out.geometry.center) || !detail::finite(out.geometry.factor) ||
			    !std::isfinite(out.alpha))
				return std::unexpected(NumericError::out_of_range);
			return out;
		}
		[[nodiscard]] auto vjp(const Output& seed) const -> std::expected<Input, NumericError>
		{
			Input out{};
			out.center = seed.geometry.center;
			out.logit = alpha_ * (1 - alpha_) * seed.alpha;
			linalg::Vec3<T, F> angular{};
			for (std::size_t j = 0; j < 3; j++)
			{
				const auto b = linalg::column(geometry_.factor, j);
				const auto g = linalg::column(seed.geometry.factor, j);
				out.log_scale[j] = linalg::dot(b, g);
				angular = angular + linalg::cross(b, g);
			}
			const auto v = scale(scale(angular, w_) + linalg::cross(angular, v_), gain_);
			out.quaternion[offset_] = -gain_ * linalg::dot(v_, angular);
			for (std::size_t i = 0; i < 3; i++)
				out.quaternion[(i + 1 + offset_) % 4] = v[i];
			if (!detail::finite(out.center) || !detail::finite(out.log_scale) || !std::isfinite(out.logit) ||
			    !detail::finite(v) || !std::isfinite(out.quaternion[offset_]))
				return std::unexpected(NumericError::out_of_range);
			return out;
		}

	private:
		ActivationAD() = default;
		Geometry<T, F> geometry_{};
		T alpha_{}, gain_{}, w_{};
		linalg::Vec3<T, F> v_{};
		std::size_t offset_{};
	};

	/// One packed entry per upper-triangular pair. Off-diagonal cotangents add both mirrored entries.
	template <typename V, typename T>
	[[nodiscard]] auto symmetric_pack_vjp(const linalg::LinearMap<V, V, T>& full) -> tensor::SymmetricSquare<V, T>
	{
		tensor::SymmetricSquare<V, T> packed{};
		std::size_t index{};
		for (std::size_t i = 0; i < space_traits<V>::dimension; ++i)
			for (std::size_t j = i; j < space_traits<V>::dimension; ++j)
				packed.at({index++}) = i == j ? full(i, i) : full(i, j) + full(j, i);
		return packed;
	}

	template <typename L, typename V, typename T>
	[[nodiscard]] auto covariance_jvp(const linalg::LinearMap<L, V, T>& b, const linalg::LinearMap<L, V, T>& db)
		-> tensor::SymmetricSquare<V, T>
	{
		const auto half = linalg::compose(db, linalg::transpose(b));
		tensor::SymmetricSquare<V, T> out{};
		std::size_t index{};
		for (std::size_t i = 0; i < space_traits<V>::dimension; i++)
			for (std::size_t j = i; j < space_traits<V>::dimension; j++)
				out.at({index++}) = half(i, j) + half(j, i);
		return out;
	}

	template <typename L, typename V, typename T>
	[[nodiscard]] auto covariance_vjp(const linalg::LinearMap<L, V, T>& b, const tensor::SymmetricSquare<V, T>& seed)
		-> linalg::LinearMap<L, V, T>
	{
		linalg::LinearMap<V, V, T> full{};
		full.coefficients() = tensor::expand(seed).coefficients();
		for (std::size_t i = 0; i < space_traits<V>::dimension; ++i)
			full(i, i) *= T{2};
		return linalg::compose(full, b);
	}
} // namespace almond::math::gs
