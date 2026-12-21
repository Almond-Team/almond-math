#pragma once

#include <cstddef>
#include <expected>
#include <functional>
#include <limits>
#include <memory>
#include <memory_resource>
#include <new>
#include <span>

#include "almond/math/storage/strided_span.hpp"

namespace almond::math::numeric
{
	/// Budgets cover invocations and the output object array. External limb storage is provider-owned.
	struct RangeBudget
	{
		std::size_t calls = std::numeric_limits<std::size_t>::max();
		std::size_t object_bytes = std::numeric_limits<std::size_t>::max();
	};
	enum class RangeError
	{
		budget,
		allocation
	};

	/// Storage for a materialized range. Avoid allocations in noexcept container constructors
	/// (including MSVC's Debug iterator proxy). The memory resource must outlive the result.
	template <class T>
	class RangeValues
	{
		struct Release
		{
			std::pmr::memory_resource* resource;
			std::size_t capacity, constructed;
			void operator()(T* data) const noexcept
			{
				std::destroy_n(data, constructed);
				std::pmr::polymorphic_allocator<T>{resource}.deallocate(data, capacity);
			}
		};
		std::unique_ptr<T[], Release> data_;

	public:
		template <class U, class F>
		RangeValues(StridedSpan<const U> input, F&& operation, std::pmr::memory_resource& memory)
			: data_(input.empty() ? nullptr : std::pmr::polymorphic_allocator<T>{&memory}.allocate(input.size()),
			        Release{&memory, input.size(), 0})
		{
			for (std::size_t i = 0; i < input.size(); ++i)
			{
				std::construct_at(data_.get() + i, std::invoke(operation, input[i]));
				++data_.get_deleter().constructed;
			}
		}
		[[nodiscard]] auto view() const& noexcept -> std::span<const T>
		{
			return {data_.get(), data_ ? data_.get_deleter().constructed : 0};
		}
		auto view() const&& -> std::span<const T> = delete;
	};

	/// Construct each output while the input and operation still live. The resource must outlive the result.
	template <class Out, class T, class F>
	requires std::constructible_from<Out, std::invoke_result_t<F&, const T&>>
	[[nodiscard]] auto try_transform_values(StridedSpan<const T> input, F&& operation, RangeBudget budget = {},
	                                        std::pmr::memory_resource& memory = *std::pmr::get_default_resource())
		-> std::expected<RangeValues<Out>, RangeError>
	{
		if (input.size() > budget.calls || input.size() > budget.object_bytes / sizeof(Out) ||
		    input.size() > static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max()) / sizeof(Out))
			return std::unexpected(RangeError::budget);
		try
		{
			return std::expected<RangeValues<Out>, RangeError>{std::in_place, input, operation, memory};
		}
		catch (const std::bad_alloc&)
		{
			return std::unexpected(RangeError::allocation);
		}
	}
} // namespace almond::math::numeric
