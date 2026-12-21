#pragma once

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <memory>
#include <span>
#include <tuple>
#include <type_traits>

#include "almond/math/storage/detail/memory_region.hpp"
#include "almond/math/storage/matrix_view.hpp"
#include "almond/math/storage/tensor_view.hpp"

namespace almond::math::storage
{
	enum class BufferError
	{
		overflow,
		size_mismatch,
		insufficient_workspace,
		invalid_alignment,
		overlap
	};

	enum class Placement
	{
		separate,
		allow_exact
	};

	struct Workspace
	{
		std::size_t bytes{};
		std::size_t alignment{1};

		template <typename T>
		[[nodiscard]] static constexpr auto for_elements(std::size_t count) noexcept
			-> std::expected<Workspace, BufferError>
		{
			if (count > std::numeric_limits<std::size_t>::max() / sizeof(T))
				return std::unexpected(BufferError::overflow);
			return Workspace{count * sizeof(T), alignof(T)};
		}
	};

	namespace detail
	{
		template <typename T>
		auto steps(StridedSpan<T> span) noexcept -> Index<1>
		{
			return {span.stride()};
		}

		template <typename T>
		auto steps(MatrixView<T> matrix) noexcept -> Index<2>
		{
			return {matrix.row_stride(), matrix.column_stride()};
		}

		template <typename T, std::size_t Rank>
		auto steps(TensorView<T, Rank> view) noexcept -> Index<Rank>
		{
			return view.strides();
		}

		// All views have positive strides and have already checked the last accessible element.
		template <class V>
		auto footprint(V view) noexcept -> Region
		{
			auto last = view.extents();
			for (auto& n : last)
			{
				if (!n)
					return {};
				--n;
			}
			const auto first = address(std::addressof(view.at({})));
			const auto end = address(std::addressof(view.at(last)));
			return {first, 0, end - first + sizeof(typename V::element_type), 1};
		}

		// Walk only the rows of intersecting envelopes. A single row can itself be interleaved.
		template <class V, class Predicate>
		auto any_row(V view, const Predicate& predicate) noexcept -> bool
		{
			auto dims = view.extents();
			if constexpr (std::tuple_size_v<decltype(dims)> == 0)
				return predicate(footprint(view));
			else
			{
				if (std::ranges::find(dims, 0) != dims.end())
					return false;
				const auto strides = steps(view);
				const auto axis = static_cast<std::size_t>(std::ranges::max_element(dims) - dims.begin());
				const auto count = dims.at(axis);
				const auto bytes = sizeof(typename V::element_type);
				const auto step = count > 1 ? strides.at(axis) * bytes : 0;
				dims.at(axis) = 1;
				decltype(dims) index{};
				for (;;)
				{
					if (predicate(Region{address(std::addressof(view.at(index))), step, bytes, count}))
						return true;
					std::size_t i = 0;
					while (i < dims.size() && ++index.at(i) == dims.at(i))
						index.at(i++) = 0;
					if (i == dims.size())
						return false;
				}
			}
		}

		template <class V>
		auto touches(V view, const Region& region) noexcept -> bool
		{
			if (!intersects(footprint(view), region))
				return false;
			return any_row(view,
			               [&](const Region& row)
			               {
							   return intersects(row, region);
						   });
		}
	} // namespace detail

	/// Validate same-shape operations before the first write. Unused workspace bytes are not borrowed.
	template <class In, class Out>
	requires(!std::is_const_v<typename Out::element_type>)
	[[nodiscard]] auto validate_buffers(In input, Out output, Placement placement, Workspace required = {},
	                                    std::span<std::byte> scratch = {}) noexcept -> std::expected<void, BufferError>
	{
		const auto shape = input.extents();
		if (shape != output.extents())
			return std::unexpected(BufferError::size_mismatch);
		if (std::ranges::find(shape, 0) != shape.end())
			return {};
		if (scratch.size() < required.bytes)
			return std::unexpected(BufferError::insufficient_workspace);
		if (!std::has_single_bit(required.alignment))
			return std::unexpected(BufferError::invalid_alignment);
		if (required.bytes)
		{
			const auto first = detail::address(scratch.data());
			if (first % required.alignment)
				return std::unexpected(BufferError::invalid_alignment);
			const detail::Region work{first, 0, required.bytes, 1};
			if (detail::touches(input, work) || detail::touches(output, work))
				return std::unexpected(BufferError::overlap);
		}
		const auto src = detail::footprint(input);
		const auto dst = detail::footprint(output);
		if (!detail::intersects(src, dst))
			return {};
		if (src.address == dst.address && placement == Placement::allow_exact &&
		    std::is_same_v<std::remove_const_t<typename In::element_type>, typename Out::element_type>)
		{
			const auto a = detail::steps(input);
			const auto b = detail::steps(output);
			for (std::size_t i = 0; i < shape.size(); ++i)
				if (shape.at(i) > 1 && a.at(i) != b.at(i))
					return std::unexpected(BufferError::overlap);
			return {};
		}
		if (detail::any_row(input,
		                    [&](const detail::Region& row)
		                    {
								return detail::touches(output, row);
							}))
			return std::unexpected(BufferError::overlap);
		return {};
	}
} // namespace almond::math::storage
