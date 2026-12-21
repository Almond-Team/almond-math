#pragma once
#include <algorithm>
#include <cstdint>

#include "almond/math/fields/field.hpp"

namespace almond::math::geometry
{
	struct AttributeOrder
	{
		std::size_t count;
		std::uint64_t version;
		bool operator==(const AttributeOrder&) const = default;
	};
	using CornerOrder = std::array<std::size_t, 3>;
	template <fields::Site S, class T>
	class AttributeView
	{
		StridedSpan<T> data_;
		AttributeOrder order_;
		AttributeView(StridedSpan<T> data, AttributeOrder order) : data_(data), order_(order) {}

	public:
		static auto make(StridedSpan<T> data, AttributeOrder order) -> std::expected<AttributeView, ViewError>
		{
			if (data.size() != order.count)
				return std::unexpected(ViewError::mismatched_extents);
			return AttributeView{data, order};
		}
		auto read(fields::SampleId<S> id, AttributeOrder order) const
			-> std::expected<std::remove_const_t<T>, ViewError>
		{
			if (order != order_ || id.index >= order.count)
				return std::unexpected(ViewError::invalid_index);
			return data_[id.index];
		}
		auto write(fields::SampleId<S> id, AttributeOrder order, const T& value) const -> std::expected<void, ViewError>
		requires(!std::is_const_v<T>)
		{
			if (order != order_ || id.index >= order.count)
				return std::unexpected(ViewError::invalid_index);
			data_[id.index] = value;
			return {};
		}
		auto permute(std::span<const CornerOrder> changes, AttributeOrder source, AttributeOrder target)
			-> std::expected<void, ViewError>
		requires(!std::is_const_v<T> && S == fields::Site::corner)
		{
			if (source != order_ || source.count != target.count || source.count % 3 ||
			    changes.size() != source.count / 3)
				return std::unexpected(ViewError::mismatched_extents);
			for (auto& p : changes)
				if (!std::ranges::is_permutation(p, CornerOrder{0, 1, 2}))
					return std::unexpected(ViewError::invalid_index);
			for (std::size_t i = 0; i < changes.size(); ++i)
			{
				auto base = i * 3;
				std::array<T, 3> old{data_[base], data_[base + 1], data_[base + 2]};
				for (std::size_t j = 0; j < 3; ++j)
					data_[base + j] = old[changes[i][j]];
			}
			order_ = target;
			return {};
		}
	};
} // namespace almond::math::geometry
