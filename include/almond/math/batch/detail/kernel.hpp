#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>

#include "almond/math/core/coefficient_traits.hpp"
#include "almond/math/core/numeric_error.hpp"

namespace almond::math::batch
{
	enum class BatchErrorKind
	{
		size_mismatch,
		overlap,
		numeric
	};

	struct BatchError
	{
		BatchErrorKind kind;
		std::optional<NumericError> numeric{};
	};
} // namespace almond::math::batch

namespace almond::math::batch::detail
{
	struct MemoryRegion
	{
		std::uintptr_t address{};
		std::size_t step{};
		std::size_t bytes{};
		std::size_t count{};
		auto operator==(const MemoryRegion&) const noexcept -> bool = default;
	};

	[[nodiscard]] auto overlaps(const MemoryRegion& lhs, const MemoryRegion& rhs) noexcept -> bool;

	template <typename T>
	struct ReadBuffer
	{
		std::array<const T*, 3> channels{};
		std::array<std::size_t, 3> strides{};
		std::array<MemoryRegion, 3> memory{};
		std::size_t size{};
		const void* context{};
		std::array<T, 3> (*read_object)(const void*, std::size_t) noexcept {};
	};

	template <typename T>
	struct WriteBuffer
	{
		std::array<T*, 3> channels{};
		std::array<std::size_t, 3> strides{};
		std::array<MemoryRegion, 3> memory{};
		std::size_t size{};
		const void* context{};
		void (*write_object)(const void*, std::size_t, const std::array<T, 3>&) noexcept {};
	};

	template <typename T>
	struct AffineCoefficients
	{
		std::array<T, 9> linear;
		std::array<T, 3> translation;
	};

	template <almond::math::detail::SupportedCoefficient T>
	[[nodiscard]] auto execute(const ReadBuffer<T>& input, const WriteBuffer<T>& output,
	                           const AffineCoefficients<T>& transform, bool exact_in_place) noexcept
		-> std::expected<void, BatchError>;
} // namespace almond::math::batch::detail
