#pragma once
#include <optional>

#include "almond/math/geometry/attribute_view.hpp"
#include "almond/math/geometry/point_set_view.hpp"
#include "almond/math/gs/parameters.hpp"
#include "almond/math/numbers/compact.hpp"
#include "almond/math/storage/detail/memory_region.hpp"

namespace almond::math::gs
{
	using Order = geometry::AttributeOrder;
	using SourceId = std::uint64_t;
	enum class Defaults
	{
		strict,
		points
	};
	enum class HarmonicOrder
	{
		mode_rgb,
		channel_modes
	};

	template <class T>
	struct Channel
	{
		StridedSpan<T> data;
		Order order;
		[[nodiscard]] bool matches(Order expected) const
		{
			return order == expected && data.size() == expected.count;
		}
	};

	// A borrowed row can store DC separately. A short active range never inspects the tail.
	template <class T>
	requires(std::floating_point<std::remove_const_t<T>> || std::same_as<std::remove_const_t<T>, numbers::F16>)
	struct HarmonicRow
	{
		StridedSpan<T> values;
		unsigned stored_degree, active_degree;
		HarmonicOrder order;
		std::optional<StridedSpan<T>> dc{};
		[[nodiscard]] bool valid() const
		{
			return stored_degree <= 3 && active_degree <= stored_degree && (!dc || dc->size() == 3) &&
			       (order == HarmonicOrder::mode_rgb || order == HarmonicOrder::channel_modes) &&
			       values.size() == 3 * ((stored_degree + 1) * (stored_degree + 1) - unsigned(dc.has_value()));
		}
		[[nodiscard]] auto read(std::size_t mode) const -> std::expected<
			std::array<std::conditional_t<std::same_as<std::remove_const_t<T>, double>, double, float>, 3>,
			NumericError>
		{
			using Real = std::conditional_t<std::same_as<std::remove_const_t<T>, double>, double, float>;
			if (!valid() || mode >= (active_degree + 1) * (active_degree + 1))
				return std::unexpected(NumericError::invalid_argument);
			std::array<Real, 3> result{};
			for (size_t c = 0; c < 3; c++)
			{
				const auto offset = mode - size_t(dc.has_value() && mode != 0);
				const auto i = order == HarmonicOrder::mode_rgb ? offset * 3 + c : c * (values.size() / 3) + offset;
				result[c] = static_cast<Real>(dc && mode == 0 ? (*dc)[c] : values[i]);
				if (!std::isfinite(result[c]))
					return std::unexpected(NumericError::non_finite);
			}
			return result;
		}
	};

	template <class T = float, class F = void>
	struct Splat
	{
		SourceId id{};
		Geometry<T, F> geometry{};
		T alpha{1};
		std::array<T, 3> rgb{1, 1, 1};
	};

	template <class T, class F = void>
	struct SplatView
	{
		using Real = std::remove_const_t<T>;
		template <class U>
		using C = std::conditional_t<std::is_const_v<T>, const U, U>;
		using Factor = typename Geometry<Real, F>::Factor;
		using RGB = std::array<Real, 3>;
		geometry::PointSetView<T, F> positions;
		Order order;
		std::optional<Channel<const SourceId>> ids{};
		std::optional<Channel<C<Factor>>> factors{};
		std::optional<Channel<T>> opacity{};
		std::optional<Channel<C<RGB>>> colors{};
		std::optional<Channel<const std::uint8_t>> mask{};

		[[nodiscard]] bool valid(Order current, Defaults profile = Defaults::strict) const
		{
			if (current != order || positions.size() != order.count || (profile == Defaults::strict && !factors) ||
			    (profile != Defaults::strict && profile != Defaults::points))
				return false;
			auto good = [&](auto& v)
			{
				return !v || v->matches(order);
			};
			if (!(good(ids) && good(factors) && good(opacity) && good(colors) && good(mask)))
				return false;
			if constexpr (!std::is_const_v<T>)
			{
				std::array<storage::detail::Region, 8> regions{};
				size_t n = 0;
				auto add = [&](auto v)
				{
					regions[n++] = storage::detail::address_region(v);
				};
				if (auto p = positions.aos())
					add(*p);
				else
					for (auto& c : *positions.soa())
						add(c);
				if (factors)
					add(factors->data);
				if (opacity)
					add(opacity->data);
				if (colors)
					add(colors->data);
				if (ids)
					add(ids->data);
				if (mask)
					add(mask->data);
				for (size_t i = 0; i < n; ++i)
					for (size_t j = 0; j < i; ++j)
						if (storage::detail::intersects(regions[i], regions[j]))
							return false;
			}
			return true;
		}
		[[nodiscard]] auto read(size_t i, Order current, Defaults profile = Defaults::strict) const
			-> std::expected<Splat<Real, F>, NumericError>
		{
			if (!valid(current, profile) || i >= order.count)
				return std::unexpected(NumericError::invalid_argument);
			Splat<Real, F> result;
			result.id = ids ? ids->data[i] : i;
			result.geometry.center = positions.read(i);
			if (factors)
				result.geometry.factor = factors->data[i];
			if (colors)
				result.rgb = colors->data[i];
			if (opacity)
				result.alpha = opacity->data[i];
			if (!detail::finite(result.geometry.center.coordinates()) || !detail::finite(result.geometry.factor) ||
			    !std::isfinite(result.alpha) ||
			    !std::ranges::all_of(result.rgb,
			                         [](Real v)
			                         {
										 return std::isfinite(v);
									 }))
				return std::unexpected(NumericError::non_finite);
			if (result.alpha < 0 || result.alpha > 1)
				return std::unexpected(NumericError::out_of_range);
			return result;
		}
		auto write(size_t i, Order current, const Splat<Real, F>& value) const -> std::expected<void, NumericError>
		requires(!std::is_const_v<T>)
		{
			if (!valid(current) || !colors || !opacity || i >= order.count || value.id != (ids ? ids->data[i] : i))
				return std::unexpected(NumericError::invalid_argument);
			if (!detail::finite(value.geometry.center.coordinates()) || !detail::finite(value.geometry.factor) ||
			    !(value.alpha >= 0 && value.alpha <= 1) ||
			    !std::ranges::all_of(value.rgb,
			                         [](Real v)
			                         {
										 return std::isfinite(v);
									 }))
				return std::unexpected(NumericError::invalid_argument);
			positions.write(i, value.geometry.center);
			factors->data[i] = value.geometry.factor;
			colors->data[i] = value.rgb;
			opacity->data[i] = value.alpha;
			return {};
		}
	};
} // namespace almond::math::gs
