#pragma once
#include "almond/math/ga/pga3/motor.hpp"
#include "almond/math/geometry/collineation.hpp"
#include "almond/math/geometry/subspace.hpp"

namespace almond::math::projective
{
	/// One checked representation, with explicit primal and dual coordinate order.
	template <typename T, typename F = void>
	class Plucker
	{
	public:
		using Dual = ga::pga3::Line<T, F>;
		using Vec = linalg::Vec3<T, F>;
		using Bivector = exterior::KVector<Space<3, F>, 2, T>;
		explicit Plucker(Dual line) noexcept : line_(line) {}
		[[nodiscard]] static auto make(Vec d, Vec m) noexcept -> std::expected<Plucker, NumericError>
		{
			return Dual::from_coefficients(typename Dual::Coefficients{{m[0], m[1], d[2], m[2], -d[1], d[0]}})
			    .transform(
					[](auto x)
					{
						return Plucker{x};
					});
		}
		[[nodiscard]] static auto from_exterior(const Bivector& b) noexcept
		{
			return make(linalg::make_vec<T, F>(b[0], b[1], b[3]), linalg::make_vec<T, F>(b[5], -b[4], b[2]));
		}
		[[nodiscard]] auto dual() const noexcept -> const Dual&
		{
			return line_;
		}
		[[nodiscard]] auto ideal() const noexcept
		{
			return line_.ideal();
		}
		[[nodiscard]] auto direction() const noexcept
		{
			const auto& c = line_.coefficients();
			return linalg::make_vec<T, F>(c.coefficient(12), -c.coefficient(10), c.coefficient(6));
		}
		[[nodiscard]] auto moment() const noexcept
		{
			const auto& c = line_.coefficients();
			return linalg::make_vec<T, F>(c.coefficient(3), c.coefficient(5), c.coefficient(9));
		}
		[[nodiscard]] auto primal() const noexcept -> Bivector
		{
			const auto c = ga::pga3::right_complement(line_.coefficients());
			Bivector b;
			std::ranges::copy(c.coefficients(), b.coefficients().data());
			return b;
		}

	private:
		Dual line_;
	};
	enum class LineRelation
	{
		skew,
		coincident,
		finite,
		ideal
	};
	template <typename T, typename F>
	struct LineIntersection
	{
		LineRelation relation;
		std::optional<Point<T, F>> point;
	};

	/// Solve x wedge L1 = x wedge L2 = 0 without choosing a finite origin on either line.
	template <typename T, typename F>
	[[nodiscard]] auto intersect(const Plucker<T, F>& a, const Plucker<T, F>& b,
	                             linalg::RankTolerance<T> tolerance = {}) noexcept
		-> std::expected<LineIntersection<T, F>, NumericError>
	{
		using V = Space<3, F>;
		linalg::LinearMap<V, VectorSpace<8>, T> constraints;
		auto add = [&](auto blade, std::size_t offset)
		{
			T magnitude{};
			for (std::size_t i = 0; i < 6; ++i)
				magnitude = std::max(magnitude, std::abs(blade.at({i})));
			for (std::size_t j = 0; j < 4; ++j)
			{
				const auto column = exterior::wedge(*exterior::basis_element<V, 1, T>(j), blade / magnitude);
				for (std::size_t i = 0; i < 4; ++i)
					constraints(offset + i, j) = column.at({i});
			}
		};
		add(a.primal(), 0);
		add(b.primal(), 4);
		const auto space = geometry::kernel(constraints, tolerance);
		if (!space)
			return std::unexpected(space.error());
		if (space->dimension() == 0)
			return LineIntersection<T, F>{LineRelation::skew, {}};
		if (space->dimension() == 2)
			return LineIntersection<T, F>{LineRelation::coincident, {}};
		if (space->dimension() != 1)
			return std::unexpected(NumericError::ill_conditioned);
		auto v = space->basis().front();
		if (std::abs(v[0]) <= std::max(tolerance.absolute, tolerance.relative))
			v[0] = 0;
		const auto point = Point<T, F>::make(v);
		if (!point)
			return std::unexpected(point.error());
		return LineIntersection<T, F>{point->ideal() ? LineRelation::ideal : LineRelation::finite, *point};
	}
	template <typename T, typename F>
	[[nodiscard]] auto to_pga(const Point<T, F>& p) noexcept
	{
		const auto x = p.weight_last();
		return ga::pga3::Point<T, F>::make(linalg::make_vec<T, F>(x[0], x[1], x[2]), x[3]);
	}
	template <typename T, typename F>
	[[nodiscard]] auto to_pga(const Hyperplane<T, F>& h) noexcept
	{
		const auto x = h.weight_last();
		return ga::pga3::Plane<T, F>::make(geometry::Normal<T, F>{linalg::make_vec<T, F>(x[0], x[1], x[2])}, x[3]);
	}
	template <typename T, typename F>
	[[nodiscard]] auto from_pga(const ga::pga3::Point<T, F>& p) noexcept
	{
		const auto x = p.numerator();
		return Point<T, F>::from_weight_last(linalg::make_vec<T, F>(x[0], x[1], x[2], p.weight()));
	}
	template <typename T, typename F>
	[[nodiscard]] auto from_pga(const ga::pga3::Plane<T, F>& h) noexcept
	{
		const auto x = h.normal().coordinates();
		return Hyperplane<T, F>::from_weight_last(linalg::make_vec<T, F>(x[0], x[1], x[2], h.offset()));
	}
} // namespace almond::math::projective
