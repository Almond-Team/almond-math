#pragma once

#include <Eigen/Core>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <type_traits>
#include <utility>

#include "almond/math/core/coefficient_traits.hpp"
#include "almond/math/core/element.hpp"
#include "almond/math/core/space.hpp"
#include "almond/math/linalg/linear_map.hpp"
#include "almond/math/storage/matrix_view.hpp"

namespace almond::math::interop
{
	namespace detail
	{
		template <typename>
		inline constexpr bool is_eigen_matrix = false;

		template <typename T, int Rows, int Columns, int Options, int MaxRows, int MaxColumns>
		inline constexpr bool is_eigen_matrix<Eigen::Matrix<T, Rows, Columns, Options, MaxRows, MaxColumns>> = true;

		template <typename Space>
		struct EigenShape;

		template <std::size_t Dimension, typename Tag>
		struct EigenShape<VectorSpace<Dimension, Tag>>
		{
			static constexpr std::size_t rows = Dimension;
			static constexpr std::size_t columns = 1;
		};

		template <typename From, typename To>
		struct EigenShape<linalg::HomSpace<From, To>>
		{
			static constexpr std::size_t rows = space_traits<To>::dimension;
			static constexpr std::size_t columns = space_traits<From>::dimension;
		};

		template <typename Value>
		concept EigenValue =
			requires { EigenShape<typename Value::space_type>::rows; } && std::in_range<int>(Value::shape_type::size) &&
			almond::math::detail::SupportedCoefficient<typename Value::coefficient_type> &&
			std::same_as<Value, Element<typename Value::space_type, typename Value::coefficient_type>>;

		template <typename Value>
		constexpr auto coefficient_at(Value& value, std::size_t row, std::size_t column) noexcept -> decltype(auto)
		{
			if constexpr (Value::shape_type::rank == 1)
			{
				// NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
				return value[row];
			}
			else
			{
				return value(row, column);
			}
		}
	} // namespace detail

	/// Copies a fixed-size Eigen matrix into the explicitly selected Vec or LinearMap.
	/// Vectors require a column matrix. Rows, columns and scalar type must match.
	template <detail::EigenValue Target, typename T, int Rows, int Columns, int Options, int MaxRows, int MaxColumns>
	requires(Rows > 0 && Columns > 0 && std::same_as<T, typename Target::coefficient_type> &&
	         Rows == static_cast<int>(detail::EigenShape<typename Target::space_type>::rows) &&
	         Columns == static_cast<int>(detail::EigenShape<typename Target::space_type>::columns))
	[[nodiscard]] auto from_eigen(const Eigen::Matrix<T, Rows, Columns, Options, MaxRows, MaxColumns>& source) -> Target
	{
		Target result;
		for (int column = 0; column < Columns; ++column)
		{
			for (int row = 0; row < Rows; ++row)
			{
				detail::coefficient_at(result, static_cast<std::size_t>(row), static_cast<std::size_t>(column)) =
					source(row, column);
			}
		}
		return result;
	}

	/// Copies logical coefficients into an owning Eigen matrix with its default layout.
	template <typename Space, almond::math::detail::SupportedCoefficient T>
	requires detail::EigenValue<Element<Space, T>>
	[[nodiscard]] auto to_eigen(const Element<Space, T>& source)
	{
		constexpr auto rows = static_cast<int>(detail::EigenShape<Space>::rows);
		constexpr auto columns = static_cast<int>(detail::EigenShape<Space>::columns);
		Eigen::Matrix<T, rows, columns> result;
		for (int column = 0; column < columns; ++column)
		{
			for (int row = 0; row < rows; ++row)
			{
				result(row, column) =
					detail::coefficient_at(source, static_cast<std::size_t>(row), static_cast<std::size_t>(column));
			}
		}
		return result;
	}
	enum class EigenMapError
	{
		shape_mismatch,
		index_out_of_range,
		misaligned_buffer,
	};

	/// Maps an existing matrix without copying. Row/column strides are preserved in logical indices.
	/// The returned map borrows the same buffer as the view. A const buffer always produces a const map.
	template <typename Matrix, int Alignment = Eigen::Unaligned, typename T>
	requires(detail::is_eigen_matrix<std::remove_const_t<Matrix>> &&
	         almond::math::detail::SupportedCoefficient<std::remove_const_t<T>> &&
	         std::same_as<typename Matrix::Scalar, std::remove_const_t<T>> &&
	         (Alignment == Eigen::Unaligned || Alignment == Eigen::Aligned8 || Alignment == Eigen::Aligned16 ||
	          Alignment == Eigen::Aligned32 || Alignment == Eigen::Aligned64 || Alignment == Eigen::Aligned128))
	[[nodiscard]] auto map_eigen(MatrixView<T> view) noexcept
		-> std::expected<Eigen::Map<std::conditional_t<std::is_const_v<T>, const Matrix, Matrix>, Alignment,
		                            Eigen::Stride<Eigen::Dynamic, Eigen::Dynamic>>,
		                 EigenMapError>
	{
		using Stride = Eigen::Stride<Eigen::Dynamic, Eigen::Dynamic>;
		using Target = Eigen::Map<std::conditional_t<std::is_const_v<T>, const Matrix, Matrix>, Alignment, Stride>;
		if (view.empty() ||
		    (Matrix::RowsAtCompileTime != Eigen::Dynamic &&
		     view.rows() != static_cast<std::size_t>(Matrix::RowsAtCompileTime)) ||
		    (Matrix::ColsAtCompileTime != Eigen::Dynamic &&
		     view.columns() != static_cast<std::size_t>(Matrix::ColsAtCompileTime)) ||
		    (Matrix::MaxRowsAtCompileTime != Eigen::Dynamic &&
		     view.rows() > static_cast<std::size_t>(Matrix::MaxRowsAtCompileTime)) ||
		    (Matrix::MaxColsAtCompileTime != Eigen::Dynamic &&
		     view.columns() > static_cast<std::size_t>(Matrix::MaxColsAtCompileTime)))
		{
			return std::unexpected(EigenMapError::shape_mismatch);
		}
		const auto maximum = static_cast<std::size_t>(std::numeric_limits<Eigen::Index>::max());
		const auto last_offset =
			((view.rows() - 1) * view.row_stride()) + ((view.columns() - 1) * view.column_stride());
		if (view.rows() > maximum / view.columns() || view.row_stride() > maximum || view.column_stride() > maximum ||
		    last_offset > maximum)
		{
			return std::unexpected(EigenMapError::index_out_of_range);
		}
		if constexpr (Alignment != Eigen::Unaligned)
		{
			// Alignment is a property of the backing address, independently of logical matrix indices.
			// NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
			if ((reinterpret_cast<std::uintptr_t>(view.data()) % static_cast<std::uintptr_t>(Alignment)) != 0)
			{
				return std::unexpected(EigenMapError::misaligned_buffer);
			}
		}
		const auto outer = Matrix::IsRowMajor ? view.row_stride() : view.column_stride();
		const auto inner = Matrix::IsRowMajor ? view.column_stride() : view.row_stride();
		return Target{view.data(), static_cast<Eigen::Index>(view.rows()), static_cast<Eigen::Index>(view.columns()),
		              Stride{static_cast<Eigen::Index>(outer), static_cast<Eigen::Index>(inner)}};
	}
} // namespace almond::math::interop
