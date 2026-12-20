#pragma once

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>

#include "almond/math/batch/detail/kernel.hpp"
#include "almond/math/batch/numeric.hpp"
#include "almond/math/geometry/affine.hpp"
#include "almond/math/geometry/point_set_view.hpp"

namespace almond::math::batch::detail
{
	template <typename T>
	[[nodiscard]] auto address_region(StridedSpan<T> span) noexcept -> MemoryRegion
	{
		if (span.empty())
		{
			return {};
		}
		// The span factory checked these element positions. A single item never advances its stride.
		// NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
		return {reinterpret_cast<std::uintptr_t>(span.data()), span.size() == 1 ? 0 : span.stride() * sizeof(T),
		        sizeof(T), span.size()};
	}

	template <typename T, typename Frame, geometry::SpatialRole Role, std::size_t N>
	[[nodiscard]] auto prepare_input(const geometry::SpatialSetView<const T, Frame, Role, N>& view) noexcept
		-> ReadBuffer<T, N>
	{
		ReadBuffer<T, N> result;
		result.size = view.size();
		if (const auto* channels = view.soa())
		{
			for (std::size_t axis = 0; axis < channels->size(); ++axis)
			{
				const auto& channel = channels->at(axis);
				result.channels.at(axis) = channel.data();
				result.strides.at(axis) = channel.stride();
				result.memory.at(axis) = address_region(channel);
			}
		}
		else
		{
			result.memory.front() = address_region(*view.aos());
			result.context = &view;
			result.read_object = [](const void* context, std::size_t index) noexcept -> std::array<T, N>
			{
				using View = geometry::SpatialSetView<const T, Frame, Role, N>;
				const auto coords = static_cast<const View*>(context)->read(index).coordinates();
				// NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
				std::array<T, N> result{};
				for (std::size_t k = 0; k < N; ++k)
					result.at(k) = coords.at({k});
				return result;
			};
		}
		return result;
	}

	template <typename T, typename Frame, geometry::SpatialRole Role, std::size_t N>
	[[nodiscard]] auto prepare_output(const geometry::SpatialSetView<T, Frame, Role, N>& view) noexcept
		-> WriteBuffer<T, N>
	{
		WriteBuffer<T, N> result;
		result.size = view.size();
		if (const auto* channels = view.soa())
		{
			for (std::size_t axis = 0; axis < channels->size(); ++axis)
			{
				const auto& channel = channels->at(axis);
				result.channels.at(axis) = channel.data();
				result.strides.at(axis) = channel.stride();
				result.memory.at(axis) = address_region(channel);
			}
		}
		else
		{
			result.memory.front() = address_region(*view.aos());
			result.context = &view;
			result.write_object = [](const void* context, std::size_t index, const std::array<T, N>& coords) noexcept
			{
				using View = geometry::SpatialSetView<T, Frame, Role, N>;
				using Value = View::value_type;
				linalg::Vec<T, N, Frame> point;
				for (std::size_t i = 0; i < N; ++i)
					point.at({i}) = coords.at(i);
				static_cast<const View*>(context)->write(index, Value{point});
			};
		}
		return result;
	}

	template <typename T, typename From, typename To, geometry::SpatialRole Role>
	[[nodiscard]] auto transform(const geometry::Affine<T, From, To>& map,
	                             const geometry::SpatialSetView<const T, From, Role>& input,
	                             const geometry::SpatialSetView<T, To, Role>& output) noexcept
		-> std::expected<void, BatchError>
	{
		if (input.size() == 0 && output.size() == 0)
		{
			return {};
		}
		AffineCoefficients<T> transform{};
		std::ranges::copy(std::span{map.linear.coefficients().data(), transform.linear.size()},
		                  transform.linear.begin());
		std::ranges::copy(std::span{map.translation.coordinates().coefficients().data(), transform.translation.size()},
		                  transform.translation.begin());
		return execute(prepare_input(input), prepare_output(output), transform, std::same_as<From, To>);
	}
} // namespace almond::math::batch::detail

namespace almond::math::batch
{
	/// Applies one affine map to finite points whose transformed values are representable.
	template <almond::math::detail::SupportedCoefficient T, typename From, typename To>
	[[nodiscard]] auto transform_points(const geometry::Affine<T, From, To>& map,
	                                    const geometry::PointSetView<const T, From>& input,
	                                    const geometry::PointSetView<T, To>& output) noexcept
		-> std::expected<void, BatchError>
	{
		return detail::transform(map, input, output);
	}

	template <typename T, typename Frame = void>
	using NormalSetView = geometry::SpatialSetView<T, Frame, geometry::SpatialRole::normal>;

	/// Applies the checked inverse transpose to finite, representable inputs and outputs.
	template <almond::math::detail::SupportedCoefficient T, typename From, typename To>
	[[nodiscard]] auto transform_normals(const geometry::Affine<T, From, To>& map,
	                                     const NormalSetView<const T, From>& input,
	                                     const NormalSetView<T, To>& output) noexcept -> std::expected<void, BatchError>
	{
		if (input.size() != output.size())
		{
			return std::unexpected(BatchError{BatchErrorKind::size_mismatch});
		}
		if (input.size() == 0)
		{
			return {};
		}
		const auto matrix = geometry::normal_matrix(map);
		if (!matrix)
		{
			return std::unexpected(BatchError{BatchErrorKind::numeric, matrix.error()});
		}
		return detail::transform(geometry::Affine<T, From, To>{*matrix, {}}, input, output);
	}
} // namespace almond::math::batch
