#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <vector>

namespace almond::math::gpu
{
	enum class CompactStorage
	{
		packed_word,
		binary16,
		bfloat16
	};
	enum class CompactArithmetic
	{
		fp32,
		fp16,
		bf16
	};
	struct CompactFeatures
	{
		bool storage16{}, arithmetic16{}, bfloat16{};
	};
	/// Storage-buffer member in bytes. Native entries describe one scalar, packed entries one uint32.
	struct CompactMember
	{
		CompactStorage storage;
		std::size_t offset, alignment, stride;
		constexpr auto operator==(const CompactMember&) const -> bool = default;
	};
	enum class CompactError
	{
		storage,
		arithmetic,
		layout
	};
	[[nodiscard]] constexpr auto check_compact(CompactMember requested, CompactMember reflected,
	                                           CompactArithmetic arithmetic, CompactFeatures enabled) noexcept
		-> std::expected<void, CompactError>
	{
		if ((requested.storage != CompactStorage::packed_word && !enabled.storage16) ||
		    (requested.storage == CompactStorage::bfloat16 && !enabled.bfloat16))
			return std::unexpected(CompactError::storage);
		if ((arithmetic == CompactArithmetic::fp16 && !enabled.arithmetic16) ||
		    (arithmetic == CompactArithmetic::bf16 && !enabled.bfloat16))
			return std::unexpected(CompactError::arithmetic);
		const auto size = requested.storage == CompactStorage::packed_word ? 4u : 2u;
		if (requested != reflected || requested.alignment < size || (requested.alignment & (requested.alignment - 1)) ||
		    requested.offset % requested.alignment || requested.stride < size || requested.stride % requested.alignment)
			return std::unexpected(CompactError::layout);
		return {};
	}

	enum class Layout
	{
		std140,
		std430
	};
	enum class Resource
	{
		uniform,
		storage
	};
	enum class Major
	{
		column,
		row
	};
	enum class Scalar
	{
		structure,
		fp,
		sint,
		uint
	};
	enum class Length
	{
		single,
		fixed,
		runtime,
		specialized
	};

	/// Byte measures. Offset is relative to the containing record. Size includes matrix and array padding.
	struct Field
	{
		Scalar scalar = Scalar::structure;
		unsigned bits = 0, rows = 1, columns = 1;
		std::size_t offset = 0, size = 0, alignment = 1;
		Length length = Length::single;
		std::optional<std::size_t> count, array_stride, matrix_stride;
		std::optional<Major> major;
		std::vector<Field> members;
	};

	struct Block
	{
		Resource resource;
		Layout layout;
		Field record;
	};

	struct Format
	{
		Layout layout = Layout::std430;
		unsigned rows = 1, columns = 1;
		Major major = Major::column;
		[[nodiscard]] constexpr auto valid() const -> bool
		{
			return rows >= 1 && rows <= 4 && columns >= 1 && columns <= 4 && (columns == 1 || rows >= 2);
		}
		[[nodiscard]] constexpr auto lanes() const -> unsigned
		{
			return columns == 1 || major == Major::column ? rows : columns;
		}
		[[nodiscard]] constexpr auto array_alignment() const -> std::size_t
		{
			return layout == Layout::std140 || lanes() >= 3 ? 16 : 4 * lanes();
		}
		[[nodiscard]] constexpr auto stride() const -> std::size_t
		{
			return array_alignment() * (columns == 1 ? 1 : major == Major::column ? columns : rows);
		}
		[[nodiscard]] constexpr auto address(unsigned row, unsigned column) const -> std::size_t
		{
			return columns == 1 || major == Major::column ? column * array_alignment() + sizeof(float) * row :
			                                                row * array_alignment() + sizeof(float) * column;
		}
		[[nodiscard]] auto field(Scalar scalar = Scalar::fp) const -> Field
		{
			Field result;
			result.scalar = scalar;
			result.rows = rows;
			result.columns = columns;
			result.bits = 32;
			result.size = columns == 1 ? rows * sizeof(float) : stride();
			result.alignment = columns == 1 ? (lanes() == 3 ? 16 : 4 * lanes()) : array_alignment();
			if (columns > 1)
			{
				result.matrix_stride = array_alignment();
				result.major = major;
			}
			return result;
		}
	};

	inline auto array(Field element, Layout layout, std::optional<std::size_t> count = {}) -> Field
	{
		if (layout == Layout::std140)
			element.alignment = std::max<std::size_t>(element.alignment, 16);
		const auto stride = (element.size + element.alignment - 1) / element.alignment * element.alignment;
		element.array_stride = stride;
		element.count = count;
		element.length = count ? Length::fixed : Length::runtime;
		element.size = count.value_or(0) * stride;
		return element;
	}

	inline auto record(Layout layout, std::vector<Field> members) -> Field
	{
		Field result;
		result.alignment = layout == Layout::std140 ? 16 : 1;
		std::size_t previous_record_alignment = 1;
		for (auto& child : members)
		{
			result.alignment = std::max(result.alignment, child.alignment);
			// A scalar may follow a vec3 at byte 12, but never inside the tail padding of a nested struct.
			const auto boundary = std::max(previous_record_alignment, child.alignment);
			child.offset = (result.size + boundary - 1) / boundary * boundary;
			result.size = child.offset + child.size;
			previous_record_alignment = child.scalar == Scalar::structure ? child.alignment : 1;
		}
		result.members = std::move(members);
		return result;
	}

	using Float2 = std::array<float, 2>;
	using Float4 = std::array<float, 4>;
	struct alignas(16) AffineRows
	{
		Float4 x{}, y{}, z{};
	};
	struct alignas(16) Mat3Columns
	{
		std::array<Float4, 3> columns{};
	};
	struct alignas(16) Camera
	{
		std::array<std::array<Float4, 4>, 6> matrices{};
		Float2 viewport{}, inverse_viewport{}, jitter{}, previous_jitter{};
	};
	struct alignas(16) FlaggedPosition
	{
		std::array<float, 3> xyz{};
		float radius{};
		std::uint32_t enabled{};
		std::array<std::uint32_t, 3> reserved{};
	};
	struct alignas(16) Instances
	{
		std::array<FlaggedPosition, 2> records{};
	};
	static_assert(sizeof(float) == 4 && sizeof(AffineRows) == 48 && alignof(AffineRows) == 16);
	static_assert(offsetof(AffineRows, x) == 0 && offsetof(AffineRows, y) == 16 && offsetof(AffineRows, z) == 32);
	static_assert(sizeof(Mat3Columns) == 48 && alignof(Mat3Columns) == 16);
	static_assert(sizeof(Camera) == 416 && alignof(Camera) == 16 && offsetof(Camera, viewport) == 384 &&
	              offsetof(Camera, inverse_viewport) == 392 && offsetof(Camera, jitter) == 400 &&
	              offsetof(Camera, previous_jitter) == 408);
	static_assert(sizeof(Instances) == 64 && sizeof(FlaggedPosition) == 32 && offsetof(FlaggedPosition, radius) == 12 &&
	              offsetof(FlaggedPosition, enabled) == 16);
} // namespace almond::math::gpu
