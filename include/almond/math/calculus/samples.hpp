#pragma once

#include <tuple>

#include "almond/math/calculus/difference.hpp"
#include "almond/math/storage/strided_span.hpp"
#include "almond/math/storage/tensor_view.hpp"

namespace almond::math::calculus
{
	enum class Boundary
	{
		interior,
		one_sided,
		periodic
	};
	template <typename View>
	using SampleIndex = decltype(std::declval<const View&>().extents());
	template <typename View>
	using Sample = std::remove_const_t<typename View::element_type>;

	/// Returns a single sample. Endpoints in interior mode are outside the result.
	template <typename View>
	requires std::floating_point<Sample<View>>
	[[nodiscard]] auto sample_difference(const View& data, SampleIndex<View> index, std::size_t axis,
	                                     Sample<View> spacing, Boundary boundary = Boundary::interior,
	                                     Stencil mode = Stencil::central) -> std::expected<Sample<View>, ProbeError>
	{
		using T = Sample<View>;
		const auto dims = data.extents();
		if (axis >= dims.size())
			return std::unexpected(ProbeError{DifferenceError::axis});
		if (!(spacing > 0) || !std::isfinite(spacing))
			return std::unexpected(ProbeError{DifferenceError::invalid_step});
		for (std::size_t i = 0; i < dims.size(); ++i)
			if (index.at(i) >= dims.at(i))
				return std::unexpected(ProbeError{DifferenceError::insufficient_samples});
		const auto n = dims.at(axis);
		auto& pos = index.at(axis);
		const auto center = pos;
		const auto get = [&](std::size_t at)
		{
			pos = at;
			return data.at(index);
		};
		if (n < 3 || (mode != Stencil::central && mode != Stencil::second))
			return std::unexpected(ProbeError{DifferenceError::insufficient_samples});
		const bool end = center == 0 || center == n - 1;
		if (end && boundary == Boundary::interior)
			return std::unexpected(ProbeError{DifferenceError::insufficient_samples});
		const auto x = get(center);
		if (end && boundary == Boundary::one_sided)
		{
			const auto neighbor = [&](std::size_t i)
			{
				return get(center == 0 ? i : n - 1 - i);
			};
			const auto a = neighbor(1), b = neighbor(2);
			if (mode == Stencil::second)
			{
				if (n < 4)
					return std::unexpected(ProbeError{DifferenceError::insufficient_samples});
				return fd::checked(((2 * x - 5 * a + 4 * b - neighbor(3)) / spacing) / spacing);
			}
			return fd::checked(((-3 * x + 4 * a - b) / 2) / (center == 0 ? spacing : -spacing));
		}
		const auto left = get(center == 0 ? n - 1 : center - 1), right = get(center == n - 1 ? 0 : center + 1);
		if (mode == Stencil::second)
			return fd::checked(((left - x) + (right - x)) / spacing / spacing);
		return fd::checked(((right - left) / 2) / spacing);
	}
} // namespace almond::math::calculus

namespace almond::math::calculus
{
	template <typename View>
	requires std::floating_point<Sample<View>>
	auto grid_laplacian(const View& data, SampleIndex<View> index,
	                    const std::array<Sample<View>, std::tuple_size_v<SampleIndex<View>>>& spacing,
	                    Boundary boundary = Boundary::interior) -> std::expected<Sample<View>, ProbeError>
	{
		Sample<View> result{};
		for (std::size_t axis = 0; axis < spacing.size(); ++axis)
		{
			auto d = sample_difference(data, index, axis, spacing[axis], boundary, Stencil::second);
			if (!d)
				return std::unexpected(d.error());
			result += *d;
		}
		return fd::checked(result);
	}
} // namespace almond::math::calculus
