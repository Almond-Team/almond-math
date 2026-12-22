#pragma once
#include <numeric>
#include <vector>

#include "almond/math/gs/views.hpp"

namespace almond::math::gs
{
	enum class Crop
	{
		center,
		intersects,
		contained
	};

	// Classify an entire k-sigma ellipsoid against n dot x <= offset.
	template <class T, class F>
	auto in_halfspace(const Geometry<T, F>& g, geometry::Normal<T, F> n, T offset, T k, Crop rule)
		-> std::expected<bool, NumericError>
	{
		auto v = n.coordinates();
		if (!detail::finite(v) || !std::isfinite(offset) || !std::isfinite(k) || k < 0 || linalg::length(v) == 0)
			return std::unexpected(NumericError::invalid_argument);
		auto x = linalg::dot(g.center.coordinates(), v) - offset;
		auto r = k * linalg::length(linalg::apply(linalg::transpose(g.factor), v));
		if (!std::isfinite(x) || !std::isfinite(r))
			return std::unexpected(NumericError::non_finite);
		switch (rule)
		{
			case Crop::center:
				return x <= 0;
			case Crop::intersects:
				return x <= r;
			case Crop::contained:
				return x <= -r;
		}
		return std::unexpected(NumericError::invalid_argument);
	}

	template <class T, class F>
	[[nodiscard]] auto deform(const Geometry<T, F>& g, geometry::Point<T, F> image,
	                          const typename Geometry<T, F>::Factor& jacobian)
		-> std::expected<Geometry<T, F>, NumericError>
	{
		auto b = linalg::compose(jacobian, g.factor);
		if (!detail::finite(image.coordinates()) || !detail::finite(b))
			return std::unexpected(NumericError::non_finite);
		return Geometry<T, F>{image, b};
	}

	template <class T, class F>
	[[nodiscard]] auto transform_about(const Geometry<T, F>& g, const typename Geometry<T, F>::Factor& a,
	                                   geometry::Point<T, F> pivot = {}, geometry::Displacement<T, F> translation = {})
		-> std::expected<Geometry<T, F>, NumericError>
	{
		return deform(
			g, pivot + geometry::Displacement<T, F>{linalg::apply(a, (g.center - pivot).coordinates())} + translation,
			a);
	}

	struct Selection
	{
		Order order;
		std::vector<size_t> rows;
		[[nodiscard]] bool valid(Order now, bool unique = true) const
		{
			if (order != now)
				return false;
			std::vector<bool> used(unique ? order.count : 0);
			for (auto i : rows)
			{
				if (i >= order.count)
					return false;
				if (unique)
				{
					if (used[i])
						return false;
					used[i] = true;
				}
			}
			return true;
		}
	};
	inline auto select_mask(const Channel<const std::uint8_t>& mask, Order current)
		-> std::expected<Selection, NumericError>
	{
		if (!mask.matches(current))
			return std::unexpected(NumericError::invalid_argument);
		Selection s{current, {}};
		for (size_t i = 0; i < current.count; i++)
			if (mask.data[i])
				s.rows.push_back(i);
		return s;
	}
	inline auto soft_delete(const Selection& s, Channel<std::uint8_t> live) -> std::expected<void, NumericError>
	{
		if (!live.matches(s.order) || !s.valid(live.order))
			return std::unexpected(NumericError::invalid_argument);
		for (auto i : s.rows)
			live.data[i] = 0;
		return {};
	}

	struct Remap
	{
		Order source, target;
		std::vector<size_t> to_source, to_target;
		static constexpr size_t removed = std::numeric_limits<size_t>::max();
		template <class V>
		[[nodiscard]] auto gather(Channel<const V> channel) const -> std::expected<std::vector<V>, NumericError>
		{
			if (!channel.matches(source) || to_source.size() != target.count)
				return std::unexpected(NumericError::invalid_argument);
			std::vector<V> out;
			out.reserve(to_source.size());
			for (auto i : to_source)
			{
				if (i >= source.count)
					return std::unexpected(NumericError::out_of_range);
				out.push_back(channel.data[i]);
			}
			return out;
		}
	};

	inline auto compact(const Selection& selection, Order now, bool partition = false)
		-> std::expected<Remap, NumericError>
	{
		if (!selection.valid(now) || now.version == UINT64_MAX)
			return std::unexpected(NumericError::invalid_argument);
		Remap r{now,
		        {selection.rows.size(), now.version + 1},
		        selection.rows,
		        std::vector<size_t>(now.count, Remap::removed)};
		for (size_t j = 0; j < selection.rows.size(); ++j)
			r.to_target[selection.rows[j]] = j;
		if (partition)
		{
			for (size_t i = 0; i < now.count; ++i)
				if (r.to_target[i] == Remap::removed)
				{
					r.to_target[i] = r.to_source.size();
					r.to_source.push_back(i);
				}
			r.target.count = now.count;
		}
		return r;
	}

	template <class T, class F>
	auto scatter(std::span<Splat<T, F>> data, Order order, const Selection& selection,
	             std::span<const Splat<T, F>> values) -> std::expected<void, NumericError>
	{
		if (order.count != data.size() || values.size() != selection.rows.size() || !selection.valid(order))
			return std::unexpected(NumericError::invalid_argument);
		auto intersects = storage::detail::intersects(
			storage::detail::address_region(*StridedSpan<Splat<T, F>>::make(data, data.size())),
			storage::detail::address_region(*StridedSpan<const Splat<T, F>>::make(values, values.size())));
		if (intersects)
			return std::unexpected(NumericError::invalid_argument);
		for (size_t i = 0; i < values.size(); ++i)
		{
			const auto& v = values[i];
			if (data[selection.rows[i]].id != v.id || !detail::finite(v.geometry.center.coordinates()) ||
			    !detail::finite(v.geometry.factor) || !(v.alpha >= 0 && v.alpha <= 1) ||
			    !std::ranges::all_of(v.rgb,
			                         [](T x)
			                         {
										 return std::isfinite(x);
									 }))
				return std::unexpected(NumericError::invalid_argument);
		}
		for (size_t i = 0; i < values.size(); ++i)
			data[selection.rows[i]] = values[i];
		return {};
	}

	// Work on private copies. A late numerical failure leaves all selected rows untouched.
	template <class T, class F, class Op>
	auto edit(std::span<Splat<T, F>> data, Order order, const Selection& selection, Op op)
		-> std::expected<void, NumericError>
	{
		if (data.size() != order.count || !selection.valid(order))
			return std::unexpected(NumericError::invalid_argument);
		std::vector<Splat<T, F>> changed;
		changed.reserve(selection.rows.size());
		for (auto i : selection.rows)
		{
			auto& copy = changed.emplace_back(data[i]);
			auto result = op(copy);
			if (!result)
				return std::unexpected(result.error());
		}
		return scatter(data, order, selection, std::span<const Splat<T, F>>{changed});
	}
} // namespace almond::math::gs
