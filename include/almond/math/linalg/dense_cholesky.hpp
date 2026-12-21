#pragma once

#include <memory_resource>
#include <vector>

#include "almond/math/linalg/cholesky.hpp"
#include "almond/math/storage/operation_buffers.hpp"

namespace almond::math::linalg
{
	enum class TriangularSolve
	{
		lower,
		transposed_lower,
		both
	};

	template <std::floating_point T>
	class DenseCholesky
	{
	public:
		[[nodiscard]] static auto workspace(std::size_t n, std::size_t columns) noexcept
			-> std::expected<storage::Workspace, storage::BufferError>
		{
			if (n && columns > std::numeric_limits<std::size_t>::max() / n)
				return std::unexpected(storage::BufferError::overflow);
			return storage::Workspace::for_elements<T>(n * columns);
		}
		[[nodiscard]] static auto make(MatrixView<const T> matrix, T symmetry_tolerance = T{},
		                               std::pmr::memory_resource& memory = *std::pmr::get_default_resource())
			-> std::expected<DenseCholesky, NumericError>
		{
			const auto n = matrix.rows();
			if (n == 0 || n != matrix.columns() || symmetry_tolerance < 0)
				return std::unexpected(NumericError::invalid_argument);
			if (!std::isfinite(symmetry_tolerance))
				return std::unexpected(NumericError::non_finite);
			if (!workspace(n, n))
				return std::unexpected(NumericError::out_of_range);
			DenseCholesky result{n, memory};
			auto lower = *MatrixView<T>::make(std::span{result.data_}, n, n, n, 1);
			const auto status = cholesky_detail::factor<T>(n, matrix, lower, symmetry_tolerance);
			if (!status)
				return std::unexpected(status.error());
			return result;
		}
		[[nodiscard]] auto size() const noexcept -> std::size_t
		{
			return n_;
		}
		[[nodiscard]] auto lower() const& noexcept -> MatrixView<const T>
		{
			return *MatrixView<const T>::make(std::span{data_}, n_, n_, n_, 1);
		}
		auto lower() const&& -> MatrixView<const T> = delete;
		[[nodiscard]] auto log_determinant() const noexcept -> T
		{
			return cholesky_detail::log_determinant<T>(n_, lower());
		}
		/// Transactional multi-RHS solve. Separate scratch holds n * columns elements.
		[[nodiscard]] auto solve(MatrixView<const T> rhs, MatrixView<T> output, std::span<T> scratch,
		                         TriangularSolve mode = TriangularSolve::both) const noexcept
			-> std::expected<void, NumericError>
		{
			if (rhs.rows() != n_ || rhs.extents() != output.extents())
				return std::unexpected(NumericError::invalid_argument);
			const auto columns = rhs.columns();
			if (!columns)
				return {};
			const auto required = workspace(n_, columns);
			if (!required || required->bytes > scratch.size_bytes())
				return std::unexpected(NumericError::out_of_range);
			if (!storage::validate_buffers(rhs, output, storage::Placement::allow_exact, *required,
			                               std::as_writable_bytes(scratch)))
				return std::unexpected(NumericError::invalid_argument);
			const auto l = lower();
			auto x = *MatrixView<T>::make(scratch, n_, columns, 1, n_);
			for (std::size_t j = 0; j < columns; ++j)
			{
				for (std::size_t i = 0; i < n_; ++i)
				{
					if (!std::isfinite(rhs(i, j)))
						return std::unexpected(NumericError::non_finite);
					x(i, j) = rhs(i, j);
					if (mode == TriangularSolve::transposed_lower)
						continue;
					for (std::size_t k = 0; k < i; ++k)
						x(i, j) -= l(i, k) * x(k, j);
					x(i, j) /= l(i, i);
					if (!std::isfinite(x(i, j)))
						return std::unexpected(NumericError::ill_conditioned);
				}
				if (mode == TriangularSolve::lower)
					continue;
				for (std::size_t end = n_; end > 0; --end)
				{
					const auto i = end - 1;
					for (std::size_t k = i + 1; k < n_; ++k)
						x(i, j) -= l(k, i) * x(k, j);
					x(i, j) /= l(i, i);
					if (!std::isfinite(x(i, j)))
						return std::unexpected(NumericError::ill_conditioned);
				}
			}
			for (std::size_t i = 0; i < n_; ++i)
				for (std::size_t j = 0; j < columns; ++j)
					output(i, j) = x(i, j);
			return {};
		}

	private:
		DenseCholesky(std::size_t n, std::pmr::memory_resource& memory) : n_(n), data_(n * n, &memory) {}
		std::size_t n_;
		std::pmr::vector<T> data_;
	};
} // namespace almond::math::linalg
