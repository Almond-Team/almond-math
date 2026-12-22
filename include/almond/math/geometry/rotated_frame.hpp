#pragma once

#include "almond/math/geometry/rectangular_frame.hpp"
#include "almond/math/linalg/givens.hpp"
#include "almond/math/spin/lift.hpp"

namespace almond::math::geometry
{
	namespace frame_detail
	{
		template <class Local, class T, class F, std::size_t N, std::size_t K>
		auto select(Point<T, F, N> origin, const std::array<std::size_t, K>& axes,
		            const linalg::LinearMap<VectorSpace<N, F>, VectorSpace<N, F>, T>& rotation)
			-> std::expected<RectangularFrame<T, N, K, F, Local>, NumericError>
		{
			std::array<linalg::Vec<T, N, F>, K> columns{};
			for (std::size_t i = 0; i < K; ++i)
			{
				if (axes[i] >= N)
					return std::unexpected(NumericError::invalid_argument);
				columns[i] = linalg::column(rotation, axes[i]);
			}
			return RectangularFrame<T, N, K, F, Local>::make(origin, columns);
		}
	} // namespace frame_detail
	template <class Local = void, class T, class F, std::size_t N, std::size_t K>
	[[nodiscard]] auto
	rotated_frame(Point<T, F, N> origin, const std::array<std::size_t, K>& axes,
	              std::type_identity_t<std::span<const linalg::Givens<VectorSpace<N, F>, T>>> rotations)
	{
		return frame_detail::select<Local>(origin, axes,
		                                   linalg::Givens<VectorSpace<N, F>, T>::compose_sequence(rotations));
	}
	template <class Local = void, class T, class F, std::size_t K>
	[[nodiscard]] auto rotated_frame(Point<T, F, 4> origin, const std::array<std::size_t, K>& axes,
	                                 const spin::Spin4<T, F, F>& rotation)
	{
		return frame_detail::select<Local>(origin, axes, rotation.matrix());
	}

	enum class LiftPath
	{
		nearest,
		as_given
	};
	/// A single sign change preserves the intended lift only when applied to both factors together.
	template <class T, class A, class B>
	[[nodiscard]] auto frame_rotation(const spin::Spin4<T, A, B>& a, const spin::Spin4<T, A, B>& b,
	                                  std::type_identity_t<T> t, LiftPath path = LiftPath::nearest)
		-> std::expected<spin::Spin4<T, A, B>, NumericError>
	{
		if (path == LiftPath::as_given)
			return spin::interpolate(a, b, t);
		const auto score = spin::alignment(a, b);
		if (std::abs(score) <= T{16} * std::numeric_limits<T>::epsilon())
			return std::unexpected(NumericError::ill_conditioned);
		return spin::interpolate(a, score < 0 ? b.opposite() : b, t);
	}
} // namespace almond::math::geometry
