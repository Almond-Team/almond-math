#pragma once
#include <span>

#include "almond/math/lie/differential.hpp"
#include "almond/math/linalg/symmetric_eigen.hpp"

namespace almond::math::geometry
{
	template <typename F, typename T, typename A, typename B>
	struct Registration
	{
		lie::Group<F, T, A, B> pose;
		std::size_t rank;
		T eigen_gap;
		T rms;
	};

	template <lie::Side S, typename F, typename T, typename A, typename B>
	[[nodiscard]] auto point_residual(const lie::Group<F, T, A, B>& g, Point<T, A> source, Point<T, B> target)
	{
		return std::pair{g.apply(source) - target, lie::action_jacobian<S>(g, source)};
	}

	/// Horn's absolute orientation with an optional positive isotropic scale.
	template <typename F, typename T, typename A, typename B, std::size_t N, std::size_t M>
	requires(std::same_as<F, lie::Motion<3>> || std::same_as<F, lie::Similarity<3>>)
	[[nodiscard]] auto register_points(std::span<const Point<T, A>, N> source, std::span<const Point<T, B>, M> target)
		-> std::expected<Registration<F, T, A, B>, NumericError>
	{
		if (source.size() != target.size() || source.size() < 3)
			return std::unexpected(NumericError::invalid_argument);
		linalg::Vec3<T, A> x;
		linalg::Vec3<T, B> y;
		const T n = static_cast<T>(source.size());
		for (std::size_t k = 0; k < source.size(); ++k)
		{
			x += source[k].coordinates() / n;
			y += target[k].coordinates() / n;
		}
		if (!detail::finite(x) || !detail::finite(y))
			return std::unexpected(NumericError::non_finite);
		linalg::LinearMap<VectorSpace<3, B>, VectorSpace<3, A>, T> s;
		T energy{};
		for (std::size_t k = 0; k < source.size(); ++k)
		{
			auto a = source[k].coordinates() - x;
			auto b = target[k].coordinates() - y;
			energy += linalg::dot(a, a);
			for (std::size_t i = 0; i < 3; ++i)
				for (std::size_t j = 0; j < 3; ++j)
					s(i, j) += a[i] * b[j];
		}
		if (!std::isfinite(energy) || !detail::finite(s))
			return std::unexpected(NumericError::out_of_range);
		auto rank = linalg::qr(s).and_then(
			[](const auto& factor)
			{
				return linalg::numerical_rank(factor);
			});
		if (!rank)
			return std::unexpected(rank.error());
		if (rank->count < 2 || energy == 0)
			return std::unexpected(NumericError::degenerate);
		linalg::Mat4<T> h;
		T trace = s(0, 0) + s(1, 1) + s(2, 2);
		h(0, 0) = trace;
		for (std::size_t i = 0; i < 3; ++i)
		{
			auto j = (i + 1) % 3, k = (i + 2) % 3;
			h(0, i + 1) = h(i + 1, 0) = s(j, k) - s(k, j);
			for (std::size_t c = 0; c < 3; ++c)
				h(i + 1, c + 1) = s(i, c) + s(c, i) - (i == c ? trace : T{});
		}
		auto eig = linalg::symmetric_eigen(h);
		if (!eig)
			return std::unexpected(eig.error());
		auto gap = eig->values[0] - eig->values[1];
		if (!(gap > 128 * std::numeric_limits<T>::epsilon() * std::abs(eig->values[0])))
			return std::unexpected(NumericError::ill_conditioned);
		auto q = linalg::UnitQuat<T, A, B>::from_quat(linalg::Quat<T>{linalg::column(eig->vectors, 0)});
		if (!q)
			return std::unexpected(q.error());
		T scale = 1;
		if constexpr (std::same_as<F, lie::Similarity<3>>)
		{
			T numerator{};
			for (std::size_t k = 0; k < source.size(); ++k)
				numerator += linalg::dot(linalg::rotate(*q, source[k].coordinates() - x), target[k].coordinates() - y);
			scale = numerator / energy;
			if (!(scale > 0) || !std::isfinite(scale))
				return std::unexpected(NumericError::degenerate);
		}
		auto pose = lie::from_affine<F>(
			Affine<T, A, B>{linalg::to_matrix(*q) * scale, Displacement<T, B>{y - linalg::rotate(*q, x) * scale}});
		if (!pose)
			return std::unexpected(pose.error());
		T error{};
		for (std::size_t k = 0; k < source.size(); ++k)
		{
			auto d = pose->apply(source[k]).coordinates() - target[k].coordinates();
			error += linalg::dot(d, d);
		}
		if (!std::isfinite(error))
			return std::unexpected(NumericError::out_of_range);
		return Registration<F, T, A, B>{*pose, rank->count, gap, std::sqrt(error / n)};
	}
} // namespace almond::math::geometry
