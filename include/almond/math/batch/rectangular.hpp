#pragma once

#include "almond/math/batch/prepared.hpp"
#include "almond/math/geometry/rectangular_frame.hpp"

namespace almond::math::batch
{
	namespace detail
	{
		template <class T, std::size_t Max>
		auto rectangular_regions(MatrixView<T> m) -> std::array<MemoryRegion, Max>
		{
			std::array<MemoryRegion, Max> result{};
			if (!m.empty())
				for (std::size_t j = 0; j < m.columns(); ++j)
					result[j] = {storage::detail::address(&m(0, j)), m.rows() > 1 ? m.row_stride() * sizeof(T) : 0,
					             sizeof(T), m.rows()};
			return result;
		}

		template <std::size_t M, std::size_t N, std::size_t R>
		auto disjoint(const std::array<MemoryRegion, M>& input, const std::array<MemoryRegion, N>& output,
		              const std::array<MemoryRegion, R>& residual, std::span<LaneStatus> statuses) -> bool
		{
			const MemoryRegion flags{storage::detail::address(statuses.data()), 0, statuses.size_bytes(), 1};
			std::array<MemoryRegion, N + R + 1> writes{};
			std::copy(output.begin(), output.end(), writes.begin());
			std::copy(residual.begin(), residual.end(), writes.begin() + N);
			writes.back() = flags;
			for (std::size_t i = 0; i < writes.size(); ++i)
			{
				for (const auto& src : input)
					if (storage::detail::intersects(src, writes[i]))
						return false;
				for (std::size_t j = 0; j < i; ++j)
					if (storage::detail::intersects(writes[j], writes[i]))
						return false;
			}
			return true;
		}
	} // namespace detail

	template <class T, std::size_t N, std::size_t K, class A, class B, geometry::SpatialRole R>
	requires(R == geometry::SpatialRole::point || R == geometry::SpatialRole::displacement)
	[[nodiscard]] auto project(
		const geometry::RectangularFrame<T, N, K, A, B>& frame, const geometry::SpatialSetView<const T, A, R, N>& input,
		const geometry::SpatialSetView<T, B, R, K>& output, std::span<LaneStatus> statuses,
		const std::type_identity_t<geometry::SpatialSetView<T, A, geometry::SpatialRole::displacement, N>>* residual =
			nullptr) -> std::expected<void, BatchError>
	{
		if (frame.ambient() != N || frame.local() != K || input.size() != output.size() ||
		    statuses.size() != input.size() || (residual && residual->size() != input.size()))
			return std::unexpected(BatchError{BatchErrorKind::size_mismatch});
		if (!input.size())
			return {};
		if (!detail::disjoint(
				detail::prepare_input(input).memory, detail::prepare_output(output).memory,
				residual ? detail::prepare_output(*residual).memory : std::array<detail::MemoryRegion, N>{}, statuses))
			return std::unexpected(BatchError{BatchErrorKind::overlap});
		for (std::size_t i = 0; i < input.size(); ++i)
		{
			auto value = frame.project(input.read(i));
			if (!value)
			{
				statuses[i] =
					value.error() == NumericError::non_finite ? LaneStatus::non_finite : LaneStatus::out_of_range;
				continue;
			}
			output.write(i, value->coordinates);
			if (residual)
				residual->write(i, value->residual);
			statuses[i] = LaneStatus::ok;
		}
		return {};
	}

	template <class T, std::size_t N, std::size_t K, class A, class B, geometry::SpatialRole R>
	requires(R == geometry::SpatialRole::point || R == geometry::SpatialRole::displacement)
	[[nodiscard]] auto embed(const geometry::RectangularFrame<T, N, K, A, B>& frame,
	                         const geometry::SpatialSetView<const T, B, R, K>& input,
	                         const geometry::SpatialSetView<T, A, R, N>& output, std::span<LaneStatus> statuses)
		-> std::expected<void, BatchError>
	{
		if (frame.ambient() != N || frame.local() != K || input.size() != output.size() ||
		    statuses.size() != input.size())
			return std::unexpected(BatchError{BatchErrorKind::size_mismatch});
		if (!input.size())
			return {};
		if (!detail::disjoint(detail::prepare_input(input).memory, detail::prepare_output(output).memory,
		                      std::array<detail::MemoryRegion, 0>{}, statuses))
			return std::unexpected(BatchError{BatchErrorKind::overlap});
		for (std::size_t i = 0; i < input.size(); ++i)
		{
			auto value = frame.embed(input.read(i));
			if (!value)
			{
				statuses[i] =
					value.error() == NumericError::non_finite ? LaneStatus::non_finite : LaneStatus::out_of_range;
				continue;
			}
			output.write(i, *value);
			statuses[i] = LaneStatus::ok;
		}
		return {};
	}

	enum class Direction
	{
		projection,
		embedding
	};
	/// Rows are samples. Unit column stride is AoS and unit row stride is SoA.
	template <geometry::SpatialRole Role, class T, std::size_t N, std::size_t K, class A, class B>
	requires(Role == geometry::SpatialRole::point || Role == geometry::SpatialRole::displacement)
	[[nodiscard]] auto rectangular(const geometry::RectangularFrame<T, N, K, A, B>& frame, Direction direction,
	                               MatrixView<const T> input, MatrixView<T> output, std::span<LaneStatus> status,
	                               std::optional<MatrixView<std::type_identity_t<T>>> residual = {})
		-> std::expected<void, BatchError>
	{
		const bool projection = direction == Direction::projection;
		const auto n = frame.ambient(), k = frame.local();
		if (input.rows() != output.rows() || input.rows() != status.size() || input.columns() != (projection ? n : k) ||
		    output.columns() != (projection ? k : n) ||
		    (residual && (!projection || residual->extents() != input.extents())))
			return std::unexpected(BatchError{BatchErrorKind::size_mismatch});
		if (input.empty())
			return {};
		if (!detail::disjoint(detail::rectangular_regions<const T, N>(input), detail::rectangular_regions<T, N>(output),
		                      residual ? detail::rectangular_regions<T, N>(*residual) :
		                                 std::array<detail::MemoryRegion, N>{},
		                      status))
			return std::unexpected(BatchError{BatchErrorKind::overlap});
		const auto offset = frame.origin().coordinates();
		for (std::size_t i = 0; i < input.rows(); ++i)
		{
			std::array<T, N> x{}, y{}, r{};
			bool finite = true, valid = true;
			for (std::size_t j = 0; j < input.columns(); ++j)
			{
				x[j] = input(i, j);
				finite &= std::isfinite(x[j]);
				if (projection && Role == geometry::SpatialRole::point)
					x[j] -= offset[j];
			}
			if (!finite)
			{
				status[i] = LaneStatus::non_finite;
				continue;
			}
			for (std::size_t j = 0; j < output.columns(); ++j)
			{
				for (std::size_t m = 0; m < input.columns(); ++m)
					y[j] += (projection ? frame.projection()(j, m) : frame.embedding()(j, m)) * x[m];
				if (!projection && Role == geometry::SpatialRole::point)
					y[j] += offset[j];
				valid &= std::isfinite(y[j]);
			}
			if (residual)
				for (std::size_t j = 0; j < n; ++j)
				{
					T v{};
					for (std::size_t m = 0; m < k; ++m)
						v += frame.embedding()(j, m) * y[m];
					r[j] = x[j] - v;
					valid &= std::isfinite(r[j]);
				}
			if (!valid)
			{
				status[i] = LaneStatus::out_of_range;
				continue;
			}
			for (std::size_t j = 0; j < output.columns(); ++j)
				output(i, j) = y[j];
			if (residual)
				for (std::size_t j = 0; j < n; ++j)
					(*residual)(i, j) = r[j];
			status[i] = LaneStatus::ok;
		}
		return {};
	}
} // namespace almond::math::batch
