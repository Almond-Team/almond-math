#pragma once

#include <cstring>
#include <limits>
#include <span>
#include <type_traits>

#include "almond/math/geometry/affine.hpp"
#include "almond/math/gpu/layout.hpp"
#include "almond/math/interop/coefficients.hpp"
#include "almond/math/storage/tensor_view.hpp"

namespace almond::math::gpu
{
	enum class ExchangeError
	{
		shape,
		overlap,
		overflow,
		insufficient,
		incompatible,
		misaligned
	};
	using Transfer = std::expected<void, ExchangeError>;

	struct Region
	{
		Format format;
		std::size_t offset = 0;
		std::optional<std::size_t> stride;
	};

	namespace exchange_detail
	{
		inline auto check(Region region, std::size_t count, std::size_t size) -> Transfer
		{
			if (!region.format.valid())
				return std::unexpected(ExchangeError::shape);
			if (!count)
				return {};
			const auto width = region.format.stride();
			const auto stride = region.stride.value_or(width);
			if (stride < width)
				return std::unexpected(ExchangeError::overlap);
			constexpr auto limit = std::numeric_limits<std::size_t>::max();
			if (region.offset > limit - width || count - 1 > (limit - region.offset - width) / stride)
				return std::unexpected(ExchangeError::overflow);
			if (region.offset + width + (count - 1) * stride > size)
				return std::unexpected(ExchangeError::insufficient);
			return {};
		}

		template <typename Byte, typename Access>
		auto transfer(std::span<Byte> bytes, Region region, std::size_t count, Access access) -> Transfer
		{
			auto valid = check(region, count, bytes.size());
			if (!valid || !count)
				return valid;
			const auto f = region.format;
			const auto stride = region.stride.value_or(f.stride());
			auto first = reinterpret_cast<std::uintptr_t>(bytes.data());
			for (std::size_t i = 0; i < count; ++i)
				for (unsigned c = 0; c < f.columns; ++c)
					for (unsigned r = 0; r < f.rows; ++r)
					{
						const auto p = reinterpret_cast<std::uintptr_t>(&access(i, r, c));
						if (p >= first ? p - first < bytes.size() : first - p < sizeof(float))
							return std::unexpected(ExchangeError::overlap);
					}
			for (std::size_t i = 0; i < count; ++i)
				for (unsigned c = 0; c < f.columns; ++c)
					for (unsigned r = 0; r < f.rows; ++r)
					{
						auto* address = bytes.subspan(region.offset + i * stride + f.address(r, c), 4).data();
						auto& value = access(i, r, c);
						static_assert(std::same_as<std::remove_cvref_t<decltype(value)>, float>);
						if constexpr (std::is_const_v<Byte>)
							std::memcpy(&value, address, 4);
						else
							std::memcpy(address, &value, 4);
					}
			return {};
		}

		template <typename Byte, typename T, std::size_t Rank>
		auto view(std::span<Byte> bytes, Region target, TensorView<T, Rank> values) -> Transfer
		{
			static_assert(Rank <= 3);
			const auto dimensions = values.extents();
			std::array<std::size_t, 3> shape{1, 1, 1};
			std::ranges::copy(dimensions, shape.begin());
			if (target.format.rows != shape[0] || target.format.columns != shape[1])
				return std::unexpected(ExchangeError::shape);
			for (auto s : values.strides())
				if (s > std::numeric_limits<std::size_t>::max() / 4)
					return std::unexpected(ExchangeError::overflow);
			return transfer(bytes, target, shape[2],
			                [&](std::size_t i, unsigned r, unsigned c) -> T&
			                {
								Index<Rank> index{};
								std::ranges::copy_n(std::array<std::size_t, 3>{r, c, i}.begin(), Rank, index.begin());
								return values.at(index);
							});
		}

		template <typename Byte, typename T>
		auto view(std::span<Byte> bytes, Region target, MatrixView<T> values) -> Transfer
		{
			if (values.rows() != target.format.rows || values.columns() != target.format.columns)
				return std::unexpected(ExchangeError::shape);
			constexpr auto max_stride = std::numeric_limits<std::size_t>::max() / 4;
			if (values.row_stride() > max_stride || values.column_stride() > max_stride)
				return std::unexpected(ExchangeError::overflow);
			return transfer(bytes, target, 1,
			                [&](std::size_t, unsigned r, unsigned c) -> T&
			                {
								return values(r, c);
							});
		}

		template <typename Byte, typename T>
		auto view(std::span<Byte> bytes, Region target, StridedSpan<T> values) -> Transfer
		{
			if (target.format.columns != 1 || (target.format.rows != 1 && values.size() != target.format.rows))
				return std::unexpected(ExchangeError::shape);
			if (values.stride() > std::numeric_limits<std::size_t>::max() / 4)
				return std::unexpected(ExchangeError::overflow);
			return transfer(bytes, target, target.format.rows == 1 ? values.size() : 1,
			                [&](std::size_t i, unsigned r, unsigned) -> T&
			                {
								return values.at({i + r});
							});
		}

		template <typename Byte, typename Owner, std::size_t N>
		auto view(std::span<Byte> bytes, Region target, std::span<Owner, N> values) -> Transfer
		{
			using Shape = typename Owner::shape_type;
			static_assert(Shape::rank <= 2);
			std::array<std::size_t, 2> dims{1, 1};
			std::ranges::copy(Shape::extents, dims.begin());
			if (dims[0] != target.format.rows || dims[1] != target.format.columns)
				return std::unexpected(ExchangeError::shape);
			return transfer(bytes, target, values.size(),
			                [&](std::size_t i, unsigned r, unsigned c) -> decltype(auto)
			                {
								Index<Shape::rank> index{};
								std::ranges::copy_n(std::array<std::size_t, 2>{r, c}.begin(), Shape::rank,
								                    index.begin());
								return values[i].at(index);
							});
		}
	} // namespace exchange_detail
	template <typename View>
	[[nodiscard]] auto pack(std::span<std::byte> destination, Region region, View source) -> Transfer
	{
		return exchange_detail::view(destination, region, source);
	}
	template <typename View>
	[[nodiscard]] auto unpack(View destination, Region region, std::span<const std::byte> source) -> Transfer
	{
		return exchange_detail::view(source, region, destination);
	}

	/// Direct access is restricted to live float objects with compatible strides.
	inline auto direct(MatrixView<float> source, Format f) -> std::expected<std::span<float>, ExchangeError>
	{
		if (!f.valid() || source.rows() != f.rows || source.columns() != f.columns ||
		    f.stride() != sizeof(float) * f.rows * f.columns ||
		    (f.rows > 1 && source.row_stride() != f.address(1, 0) / 4) ||
		    (f.columns > 1 && source.column_stride() != f.address(0, 1) / 4))
			return std::unexpected(ExchangeError::incompatible);
		if (reinterpret_cast<std::uintptr_t>(source.data()) % f.array_alignment() != 0)
			return std::unexpected(ExchangeError::misaligned);
		return std::span<float>{source.data(), std::size_t{f.rows} * f.columns};
	}

	template <typename From, typename To>
	auto affine_rows(const geometry::Affine<float, From, To>& map) -> AffineRows
	{
		auto row = [&](unsigned i) -> Float4
		{
			return {map.linear(i, 0), map.linear(i, 1), map.linear(i, 2), map.translation.coordinates().at({i})};
		};
		return {row(0), row(1), row(2)};
	}

	inline auto quaternion(const linalg::Quat<float>& value, interop::QuaternionOrder order) -> Float4
	{
		Float4 result{};
		(void)interop::export_quaternion(*StridedSpan<float>::make(std::span{result}, 4), value, order);
		return result;
	}
	template <typename From = void, typename To = From>
	auto rotation(const Float4& lanes, interop::QuaternionOrder order)
	{
		return interop::import_rotation<From, To>(*StridedSpan<const float>::make(std::span{lanes}, 4), order);
	}
} // namespace almond::math::gpu
