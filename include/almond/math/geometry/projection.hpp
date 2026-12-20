#pragma once
#include "almond/math/geometry/subspace.hpp"
#include "almond/math/linalg/cholesky.hpp"
#include "almond/math/linalg/metric.hpp"
namespace almond::math::geometry
{
	template <CoordinateSpace V, detail::SupportedCoefficient T>
	class Projector
	{
	public:
		static constexpr auto n = space_traits<V>::dimension;
		using Matrix = linalg::LinearMap<V, V, T>;
		using Vector = Element<V, T>;
		using Components = std::array<T, n>;
		struct Result
		{
			Vector projected, residual;
			Components coordinates{};
			T distance{};
			bool contained{};
		};
		template <std::size_t K>
		[[nodiscard]] static auto make(const Subspace<V, T, K>& space, const Matrix& gram = linalg::identity<V, T>(),
		                               linalg::RankTolerance<T> tol = {}) noexcept
			-> std::expected<Projector, NumericError>
		{
			const auto chol = linalg::cholesky(gram);
			if (!chol)
				return std::unexpected(chol.error());
			const auto c = linalg::transpose(chol->lower);
			Matrix basis;
			for (std::size_t j = 0; j < space.dimension(); ++j)
				linalg::set_column(basis, j, space.basis()[j]);
			const auto f = linalg::qr<linalg::QRSize::full>(linalg::compose(c, basis));
			if (!f)
				return std::unexpected(f.error());
			auto rank = linalg::numerical_rank(*f, tol);
			if (!rank)
				return std::unexpected(rank.error());
			if (rank->count != space.dimension())
				return std::unexpected(NumericError::degenerate);
			Matrix orthogonal, action;
			for (std::size_t j = 0; j < n; ++j)
			{
				const auto column = chol->solve_transposed_lower(linalg::column(f->q, j));
				if (!column)
					return std::unexpected(column.error());
				linalg::set_column(orthogonal, j, *column);
			}
			const auto dual = linalg::compose(linalg::transpose(f->q), c);
			for (std::size_t i = 0; i < n; ++i)
				for (std::size_t j = 0; j < n; ++j)
					for (std::size_t k = 0; k < rank->count; ++k)
						action(i, j) += orthogonal(i, k) * dual(k, j);
			if (!linalg::factorization::finite(action))
				return std::unexpected(NumericError::out_of_range);
			return Projector{basis, *f, dual, orthogonal, action, rank->count, tol};
		}
		template <std::size_t K>
		[[nodiscard]] static auto make(const Subspace<V, T, K>& space, const linalg::Metric<V, T>& metric,
		                               linalg::RankTolerance<T> tol = {}) noexcept
			-> std::expected<Projector, NumericError>
		{
			if (!metric.positive_definite())
				return std::unexpected(NumericError::degenerate);
			Matrix g;
			for (std::size_t i = 0; i < n; ++i)
				for (std::size_t j = 0; j < n; ++j)
					g(i, j) = metric.flat()(i, j);
			return make(space, g, tol);
		}
		[[nodiscard]] auto dimension() const noexcept
		{
			return count_;
		}
		[[nodiscard]] auto matrix() const noexcept -> const Matrix&
		{
			return action_;
		}
		[[nodiscard]] auto project(const Vector& x) const noexcept -> Vector
		{
			return linalg::apply(action_, x);
		}
		[[nodiscard]] auto orthogonal_complement() const noexcept
		{
			Matrix a;
			for (auto j = count_; j < n; ++j)
				linalg::set_column(a, j - count_, linalg::column(orthogonal_, j));
			return image(a, {0, 0});
		}
		[[nodiscard]] auto reconstruct(const Components& coefficients) const noexcept -> Vector
		{
			Vector result;
			for (std::size_t i = 0; i < count_; ++i)
				result = result + linalg::column(basis_, i) * coefficients.at(i);
			return result;
		}
		[[nodiscard]] auto evaluate(const Vector& x) const noexcept -> std::expected<Result, NumericError>
		{
			if (!linalg::factorization::finite(x))
				return std::unexpected(NumericError::non_finite);
			Result out;
			out.projected = project(x);
			out.residual = x - out.projected;
			auto b = linalg::apply(dual_, x);
			T size{};
			for (std::size_t i = 0; i < n; ++i)
			{
				const auto v = detail::coordinate(b, i);
				size = std::hypot(size, v);
				if (i >= count_)
					out.distance = std::hypot(out.distance, v);
			}
			if (!std::isfinite(size) || !linalg::factorization::finite(out.residual))
				return std::unexpected(NumericError::out_of_range);
			out.contained = out.distance <= std::max(tol_.absolute, tol_.relative * size);
			for (auto end = count_; end > 0; --end)
			{
				const auto i = end - 1;
				auto& v = detail::coordinate(b, i);
				for (auto j = i + 1; j < count_; ++j)
					v -= qr_.r(i, j) * detail::coordinate(b, j);
				v /= qr_.r(i, i);
				if (!std::isfinite(v))
					return std::unexpected(NumericError::out_of_range);
				out.coordinates.at(qr_.permutation.at(i)) = v;
			}
			return out;
		}
		[[nodiscard]] auto coordinates(const Vector& x) const noexcept -> std::expected<Components, NumericError>
		{
			auto r = evaluate(x);
			if (!r)
				return std::unexpected(r.error());
			if (!r->contained)
				return std::unexpected(NumericError::out_of_range);
			return r->coordinates;
		}
		[[nodiscard]] auto parallelotope_measure() const noexcept -> T
		{
			T result = 1;
			for (std::size_t i = 0; i < count_; ++i)
				result *= std::abs(qr_.r(i, i));
			return result;
		}
		[[nodiscard]] auto whitened_basis() const noexcept -> Matrix
		{
			Matrix a;
			for (std::size_t i = 0; i < count_; ++i)
				linalg::set_column(a, i, linalg::column(qr_.q, i));
			return a;
		}

	private:
		using QR = linalg::QR<V, V, T, linalg::QRSize::full>;
		Projector(Matrix basis, QR qr, linalg::LinearMap<V, typename QR::Intermediate, T> dual, Matrix orthogonal,
		          Matrix action, std::size_t count, linalg::RankTolerance<T> tol) noexcept
			: basis_(basis), qr_(qr), dual_(dual), orthogonal_(orthogonal), action_(action), count_(count), tol_(tol)
		{}
		Matrix basis_;
		QR qr_;
		linalg::LinearMap<V, typename QR::Intermediate, T> dual_;
		Matrix orthogonal_, action_;
		std::size_t count_;
		linalg::RankTolerance<T> tol_;
	};
} // namespace almond::math::geometry
