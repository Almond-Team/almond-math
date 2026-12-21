#pragma once
#include "almond/math/exterior/duality.hpp"
#include "almond/math/tensor/symbols.hpp"

namespace almond::math::exterior
{
	template <CoordinateSpace V, detail::SupportedCoefficient T>
	struct Volume
	{
		static constexpr auto n = space_traits<V>::dimension;
		Form<V, n, T> form;
		KVector<V, n, T> multivector;
		[[nodiscard]] auto component(const Index<n>& indices) const -> std::expected<T, NumericError>
		{
			auto sign = tensor::levi_civita(indices);
			if (!sign)
				return std::unexpected(sign.error());
			return static_cast<T>(*sign) * form[0];
		}
	};
	template <CoordinateSpace V, detail::SupportedCoefficient T>
	auto volume(const linalg::Metric<V, T>& metric, Orientation orientation = Orientation::positive)
		-> std::expected<Volume<V, T>, NumericError>
	{
		if (!metric.positive_definite())
			return std::unexpected(NumericError::degenerate);
		auto density = metric.volume_density();
		if (!density)
			return std::unexpected(density.error());
		Volume<V, T> v;
		v.form[0] = orientation == Orientation::positive ? *density : -*density;
		v.multivector[0] = 1 / v.form[0];
		if (!std::isfinite(v.multivector[0]))
			return std::unexpected(NumericError::out_of_range);
		return v;
	}
} // namespace almond::math::exterior
