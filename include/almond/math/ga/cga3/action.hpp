#pragma once
#include "almond/math/ga/cga3/objects.hpp"

namespace almond::math::ga::cga3
{
	/// Applies the normalized exterior action in the orthogonal basis to either representation.
	template <typename T, typename From, typename To, std::size_t First, std::size_t... M>
	requires(((std::popcount(First) == std::popcount(M)) && ...))
	[[nodiscard]] auto transform_blade(const ConformalMap<T, From, To>& map,
	                                   const SparseMV<Cga3<From>, T, First, M...>& value) noexcept
		-> std::expected<Homogeneous<Cga3<To>, std::popcount(First), T>, NumericError>
	{
		constexpr std::size_t k = std::popcount(First);
		const auto input = exterior_part<k>(value);
		exterior::KVector<VectorSpace<5, From>, k, double> wide;
		std::ranges::copy(std::span{input.coefficients().data(), exterior::PowerSpace<VectorSpace<5, From>, k>::size},
		                  wide.coefficients().data());
		const auto raw = exterior::pushforward(map.orthogonal_matrix(), wide);
		Homogeneous<Cga3<To>, k, T> result;
		for (std::size_t i = 0; i < result.support.size(); ++i)
		{
			const auto v = exterior::basis::component(raw, i);
			if (!conformal_detail::representable<T>(v))
				return std::unexpected(NumericError::out_of_range);
			result.coefficients().at(i) = static_cast<T>(v);
		}
		return result;
	}
	template <typename T, typename From, typename To>
	[[nodiscard]] auto apply(const ConformalMap<T, From, To>& map, const geometry::Line<T, From>& line) noexcept
		-> std::expected<CircleImage<T, To>, NumericError>
	{
		auto result = encode_ipns(line)
		                  .and_then(
							  [&](auto x)
							  {
								  return transform_blade(map, x);
							  })
		                  .and_then(
							  [](auto y)
							  {
								  return decode_ipns(y);
							  });
		if (!result)
			return std::unexpected(result.error());
		if (auto* c = std::get_if<Circle<T, To>>(&*result))
			return *c;
		if (auto* l = std::get_if<geometry::Line<T, To>>(&*result))
			return *l;
		return std::unexpected(NumericError::invalid_argument);
	}
} // namespace almond::math::ga::cga3
