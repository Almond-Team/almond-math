#pragma once
#include "almond/math/coordinates/chart.hpp"
#include "almond/math/linalg/metric.hpp"
#include "almond/math/spaces/orientation.hpp"

namespace almond::math::coordinates
{
	template <class C>
	struct CoordinateFrame
	{
		using T = typename C::Scalar;
		using U = typename C::Local;
		using V = typename C::World;
		using Vector = Element<U, T>;
		using Matrix = linalg::LinearMap<U, U, T>;
		static constexpr auto dimension = C::DomainType::dimension;
		struct PhysicalAxes;
		using Physical = linalg::Vec<T, dimension, PhysicalAxes>;
		typename C::Arguments point;
		typename C::Differential jacobian;
		linalg::LinearMap<V, U, T> reciprocal;
		Matrix gram;
		linalg::Metric<U, T> metric;
		T density;
		linalg::RankEstimate<T> rank;
		calculus::Orientation orientation;
		[[nodiscard]] auto tangent_projector() const
		{
			return linalg::compose(jacobian, reciprocal);
		}
		[[nodiscard]] auto normal_projector() const
		{
			return linalg::identity<V, T>() - tangent_projector();
		}
		[[nodiscard]] auto lame(T tolerance = 64 * std::numeric_limits<T>::epsilon()) const
			-> std::expected<std::array<T, dimension>, NumericError>
		{
			if (!(tolerance >= 0) || !std::isfinite(tolerance))
				return std::unexpected(NumericError::invalid_argument);
			std::array<T, dimension> h{};
			for (std::size_t i = 0; i < dimension; ++i)
			{
				h[i] = std::sqrt(gram(i, i));
				for (std::size_t j = 0; j < i; ++j)
					if (std::abs(gram(i, j)) / h[i] / h[j] > tolerance)
						return std::unexpected(NumericError::invalid_argument);
			}
			return h;
		}
		[[nodiscard]] auto physical(const Vector& v) const -> std::expected<Physical, NumericError>
		{
			auto h = lame();
			if (!h)
				return std::unexpected(h.error());
			Physical out;
			for (std::size_t i = 0; i < dimension; ++i)
				out[i] = v[i] * (*h)[i];
			if (!linalg::factorization::finite(out))
				return std::unexpected(NumericError::non_finite);
			return out;
		}
		[[nodiscard]] auto contravariant(const Physical& v) const -> std::expected<Vector, NumericError>
		{
			auto h = lame();
			if (!h)
				return std::unexpected(h.error());
			Vector out;
			for (std::size_t i = 0; i < dimension; ++i)
				out[i] = v[i] / (*h)[i];
			if (!linalg::factorization::finite(out))
				return std::unexpected(NumericError::non_finite);
			return out;
		}
	};
	template <class C>
	[[nodiscard]] auto prepare_frame(const C& map, const typename C::Arguments& p,
	                                 calculus::Orientation orientation = calculus::Orientation::positive,
	                                 linalg::RankTolerance<typename C::Scalar> tolerance = {})
		-> std::expected<CoordinateFrame<C>, NumericError>
	{
		using T = typename C::Scalar;
		auto j = map.differential(p);
		if (!j)
			return std::unexpected(j.error());
		auto qr = linalg::qr(*j);
		if (!qr)
			return std::unexpected(qr.error());
		auto rank = linalg::numerical_rank(*qr, tolerance);
		if (!rank)
			return std::unexpected(rank.error());
		if (rank->count != C::DomainType::dimension)
			return std::unexpected(NumericError::singular);
		auto reciprocal = linalg::least_squares(*qr, linalg::identity<typename C::World, T>(), tolerance);
		if (!reciprocal)
			return std::unexpected(reciprocal.error());
		auto g = linalg::compose(linalg::transpose(*j), *j);
		auto metric = linalg::Metric<typename C::Local, T>::make(g, {0, 0});
		if (!metric)
			return std::unexpected(metric.error());
		if (!metric->positive_definite())
			return std::unexpected(NumericError::ill_conditioned);
		double log_volume = 0;
		for (std::size_t i = 0; i < rank->count; ++i)
			log_volume += std::log(std::abs(static_cast<double>(qr->r(i, i))));
		T volume = static_cast<T>(std::exp(log_volume));
		if (!std::isfinite(volume) || volume == 0)
			return std::unexpected(NumericError::out_of_range);
		return CoordinateFrame<C>{p, *j, *reciprocal, g, *metric, volume, *rank, orientation};
	}
} // namespace almond::math::coordinates
