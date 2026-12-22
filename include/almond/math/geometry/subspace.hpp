#pragma once
#include <span>

#include "almond/math/exterior/blade.hpp"
#include "almond/math/linalg/least_squares.hpp"

namespace almond::math::geometry
{
	/// Original coordinates survive pivoting. Dynamic rank is bounded by the ambient dimension.
	template <CoordinateSpace V, detail::SupportedCoefficient T, std::size_t K = std::dynamic_extent>
	requires(K == std::dynamic_extent || K <= space_traits<V>::dimension)
	class Subspace
	{
	public:
		static constexpr auto n = space_traits<V>::dimension;
		static constexpr auto capacity = K == std::dynamic_extent ? n : K;
		using Vector = Element<V, T>;
		using Basis = std::array<Vector, capacity>;
		[[nodiscard]] auto dimension() const noexcept -> std::size_t
		{
			return count_;
		}
		[[nodiscard]] auto basis() const& noexcept -> std::span<const Vector>
		{
			return {basis_.data(), count_};
		}
		[[nodiscard]] auto basis() const&& = delete;
		[[nodiscard]] static auto make(const Basis& columns, linalg::RankTolerance<T> tolerance = {}) noexcept
			-> std::expected<Subspace, NumericError>
		requires(K != std::dynamic_extent)
		{
			if constexpr (K != 0)
			{
				linalg::LinearMap<VectorSpace<K>, V, T> a;
				for (std::size_t j = 0; j < K; ++j)
					linalg::set_column(a, j, columns.at(j));
				const auto f = linalg::qr(a);
				if (!f)
					return std::unexpected(f.error());
				const auto rank = linalg::numerical_rank(*f, tolerance);
				if (!rank)
					return std::unexpected(rank.error());
				if (rank->count != K)
					return std::unexpected(NumericError::degenerate);
			}
			return Subspace{columns, K};
		}
		/// Preserve the supplied coordinates when the number of columns is known only at runtime.
		[[nodiscard]] static auto from_columns(std::span<const Vector> columns,
		                                       linalg::RankTolerance<T> tolerance = {}) noexcept
			-> std::expected<Subspace, NumericError>
		requires(K == std::dynamic_extent)
		{
			if (columns.size() > n)
				return std::unexpected(NumericError::invalid_argument);
			linalg::LinearMap<V, V, T> matrix{};
			Basis original{};
			for (std::size_t j = 0; j < columns.size(); ++j)
			{
				linalg::set_column(matrix, j, columns[j]);
				original[j] = columns[j];
			}
			const auto f = linalg::qr(matrix);
			if (!f)
				return std::unexpected(f.error());
			const auto rank = linalg::numerical_rank(*f, tolerance);
			if (!rank)
				return std::unexpected(rank.error());
			if (rank->count != columns.size())
				return std::unexpected(NumericError::degenerate);
			return Subspace{original, columns.size()};
		}

		template <std::size_t R>
		requires(R <= n)
		[[nodiscard]] auto fixed() const noexcept -> std::expected<Subspace<V, T, R>, NumericError>
		{
			if (count_ != R)
				return std::unexpected(NumericError::degenerate);
			std::array<Vector, R> result{};
			std::copy_n(basis_.begin(), R, result.begin());
			return Subspace<V, T, R>::make(result, {0, 0});
		}
		[[nodiscard]] auto oriented_volume() const noexcept
		requires(K != std::dynamic_extent)
		{
			if constexpr (K == 0)
				return *exterior::basis_element<V, 0, T>(0);
			else
			{
				linalg::LinearMap<VectorSpace<K>, V, T> a;
				Index<K> axes{};
				for (std::size_t i = 0; i < K; ++i)
				{
					linalg::set_column(a, i, basis_.at(i));
					axes.at(i) = i;
				}
				return exterior::basis::column_wedge(a, axes);
			}
		}
		[[nodiscard]] static auto from_blade(const exterior::Blade<V, capacity, T>& blade) noexcept -> Subspace
		requires(K != std::dynamic_extent)
		{
			auto columns = blade.factors();
			if constexpr (K > 0)
				if (blade.scale() < 0)
					columns.front() = -columns.front();
			return Subspace{columns, K};
		}
		// A full QR supplies both the column space and its orthogonal complement.
		template <CoordinateSpace U>
		[[nodiscard]] static auto column_space(const linalg::LinearMap<U, V, T>& a, bool orthogonal,
		                                       linalg::RankTolerance<T> tol) noexcept
			-> std::expected<Subspace, NumericError>
		requires(K == std::dynamic_extent)
		{
			auto f = linalg::qr<linalg::QRSize::full>(a);
			if (!f)
				return std::unexpected(f.error());
			auto rank = linalg::numerical_rank(*f, tol);
			if (!rank)
				return std::unexpected(rank.error());
			const auto start = orthogonal ? rank->count : 0;
			const auto count = orthogonal ? n - rank->count : rank->count;
			Basis columns{};
			for (std::size_t j = 0; j < count; ++j)
				columns.at(j) = linalg::column(f->q, start + j);
			return Subspace{columns, count};
		}

	private:
		Subspace(Basis b, std::size_t size) noexcept : basis_(b), count_(size) {}
		Basis basis_;
		std::size_t count_;
	};

	template <typename U, typename V, typename T>
	[[nodiscard]] auto image(const linalg::LinearMap<U, V, T>& a, linalg::RankTolerance<T> tol = {}) noexcept
	{
		return Subspace<V, T>::column_space(a, false, tol);
	}
	template <typename U, typename V, typename T>
	[[nodiscard]] auto kernel(const linalg::LinearMap<U, V, T>& a, linalg::RankTolerance<T> tol = {}) noexcept
	{
		return Subspace<U, T>::column_space(linalg::transpose(a), true, tol);
	}
} // namespace almond::math::geometry
