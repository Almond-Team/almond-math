#pragma once

#include "almond/math/geometry/affine_frame.hpp"
#include "almond/math/storage/matrix_view.hpp"

namespace almond::math::geometry
{
	/// N and K are capacities for runtime views and exact dimensions for typed calls.
	template <class T, std::size_t N, std::size_t K, class Ambient = void, class Local = void>
	requires(K > 0 && K <= N)
	class RectangularFrame
	{
		using World = VectorSpace<N, Ambient>;
		using Domain = VectorSpace<K, Local>;
		using Position = Point<T, Ambient, N>;
		using Basis = std::array<Element<World, T>, K>;
		using Forward = linalg::LinearMap<World, Domain, T>;
		using Inverse = linalg::LinearMap<Domain, World, T>;
		Forward forward_{};
		Inverse inverse_{};
		Position origin_;
		std::size_t rows_, cols_;
		linalg::RankTolerance<T> tolerance_;
		RectangularFrame(Position origin, std::size_t rows, std::size_t cols, linalg::RankTolerance<T> tolerance)
			: origin_(origin), rows_(rows), cols_(cols), tolerance_(tolerance)
		{}
		static auto prepare(Position origin, std::span<const Element<World, T>> basis, std::size_t rows,
		                    linalg::RankTolerance<T> tolerance) -> std::expected<RectangularFrame, NumericError>
		{
			auto space = Subspace<World, T>::from_columns(basis, tolerance);
			if (!space)
				return std::unexpected(space.error());
			auto frame = AffineFrame<T, Ambient, N>::make(origin, *space, tolerance);
			if (!frame)
				return std::unexpected(frame.error());
			RectangularFrame result(origin, rows, basis.size(), tolerance);
			for (std::size_t j = 0; j < basis.size(); ++j)
				linalg::set_column(result.inverse_, j, basis[j]);
			for (std::size_t i = 0; i < rows; ++i)
			{
				Element<World, T> axis{};
				axis[i] = 1;
				const auto coords = frame->projector().evaluate(axis);
				if (!coords)
					return std::unexpected(coords.error());
				for (std::size_t j = 0; j < basis.size(); ++j)
					result.forward_(j, i) = coords->coordinates[j];
			}
			return result;
		}

	public:
		[[nodiscard]] static auto make(Position origin, const Basis& columns, linalg::RankTolerance<T> tol = {})
		{
			return prepare(origin, columns, N, tol);
		}
		[[nodiscard]] static auto make(std::span<const T> origin, MatrixView<const T> columns,
		                               linalg::RankTolerance<T> tol = {})
			-> std::expected<RectangularFrame, NumericError>
		{
			if (origin.size() != columns.rows() || columns.empty() || columns.rows() > N || columns.columns() > K ||
			    columns.columns() > columns.rows())
				return std::unexpected(NumericError::invalid_argument);
			Element<World, T> point{};
			Basis basis{};
			for (std::size_t i = 0; i < columns.rows(); ++i)
			{
				point[i] = origin[i];
				for (std::size_t j = 0; j < columns.columns(); ++j)
					basis[j][i] = columns(i, j);
			}
			return prepare(Position{point}, std::span{basis}.first(columns.columns()), columns.rows(), tol);
		}
		[[nodiscard]] auto ambient() const noexcept
		{
			return rows_;
		}
		[[nodiscard]] auto local() const noexcept
		{
			return cols_;
		}
		[[nodiscard]] auto origin() const noexcept
		{
			return origin_;
		}
		[[nodiscard]] auto embedding() const& noexcept -> const Inverse&
		{
			return inverse_;
		}
		[[nodiscard]] auto projection() const& noexcept -> const Forward&
		{
			return forward_;
		}
		template <SpatialRole Role>
		struct Result
		{
			SpatialValue<T, Local, Role, K> coordinates;
			Displacement<T, Ambient, N> residual;
			bool contained;
		};
		template <SpatialRole R>
		requires(R == SpatialRole::point || R == SpatialRole::displacement)
		[[nodiscard]] auto project(SpatialValue<T, Ambient, R, N> input) const -> std::expected<Result<R>, NumericError>
		{
			if (rows_ != N || cols_ != K)
				return std::unexpected(NumericError::invalid_argument);
			auto x = input.coordinates();
			if (!detail::finite(x))
				return std::unexpected(NumericError::non_finite);
			if constexpr (R == SpatialRole::point)
				x = x - origin_.coordinates();
			auto y = linalg::apply(forward_, x);
			auto residual = x - linalg::apply(inverse_, y);
			if (!detail::finite(y) || !detail::finite(residual))
				return std::unexpected(NumericError::out_of_range);
			const bool contained =
				linalg::length(residual) <= std::max(tolerance_.absolute, tolerance_.relative * linalg::length(x));
			return Result<R>{SpatialValue<T, Local, R, K>{y}, Displacement<T, Ambient, N>{residual}, contained};
		}
		template <SpatialRole R>
		requires(R == SpatialRole::point || R == SpatialRole::displacement)
		[[nodiscard]] auto coordinates(SpatialValue<T, Ambient, R, N> input) const
			-> std::expected<SpatialValue<T, Local, R, K>, NumericError>
		{
			auto value = project(input);
			if (!value)
				return std::unexpected(value.error());
			if (!value->contained)
				return std::unexpected(NumericError::out_of_range);
			return value->coordinates;
		}
		template <SpatialRole R>
		requires(R == SpatialRole::point || R == SpatialRole::displacement)
		[[nodiscard]] auto embed(SpatialValue<T, Local, R, K> input) const
			-> std::expected<SpatialValue<T, Ambient, R, N>, NumericError>
		{
			if (rows_ != N || cols_ != K)
				return std::unexpected(NumericError::invalid_argument);
			if (!detail::finite(input.coordinates()))
				return std::unexpected(NumericError::non_finite);
			auto x = linalg::apply(inverse_, input.coordinates());
			if constexpr (R == SpatialRole::point)
				x = x + origin_.coordinates();
			if (!detail::finite(x))
				return std::unexpected(NumericError::out_of_range);
			return SpatialValue<T, Ambient, R, N>{x};
		}
	};
} // namespace almond::math::geometry
