#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <span>
#include <type_traits>

#include "almond/math/core/coordinates.hpp"
#include "almond/math/spaces/dual.hpp"

namespace almond::math::exterior
{
	template <CoordinateSpace V, std::size_t K>
	requires(K <= space_traits<V>::dimension && checked_binomial(space_traits<V>::dimension, K).has_value())
	struct PowerSpace
	{
		using base_space = V;
		static constexpr auto degree = K;
		static constexpr auto n = space_traits<V>::dimension;
		static constexpr auto size = *checked_binomial(n, K);
	};

	/// A zero-dimensional result, distinct from the scalar space at degree zero.
	template <CoordinateSpace V, std::size_t K, typename T>
	struct Zero
	{
		using base_space = V;
		using coefficient_type = T;
		static constexpr auto degree = K;
		static constexpr std::size_t size = 0;
	};
} // namespace almond::math::exterior

namespace almond::math
{
	template <typename V, std::size_t K>
	struct space_traits<exterior::PowerSpace<V, K>>
	{
		static constexpr auto dimension = exterior::PowerSpace<V, K>::size;
		using shape_type = std::conditional_t<K == 0, Shape<>, Shape<dimension>>;
	};
	template <typename V, std::size_t K>
	inline constexpr bool enable_coordinates<exterior::PowerSpace<V, K>> = true;
	template <typename V, std::size_t K>
	struct dual_space<exterior::PowerSpace<V, K>> : std::type_identity<exterior::PowerSpace<dual_t<V>, K>> {};
} // namespace almond::math

namespace almond::math::exterior
{
	template <CoordinateSpace V, std::size_t K, CommutativeCoefficient T = float>
	using KVector = Element<PowerSpace<V, K>, T>;
	template <CoordinateSpace V, std::size_t K, CommutativeCoefficient T = float>
	using Form = KVector<dual_t<V>, K, T>;

	template <typename T>
	concept ExteriorCoefficient = CommutativeCoefficient<T> && LinearCoefficient<T> && NegatableCoefficient<T>;

	/// Colexicographic order equals increasing numeric mask order. No machine-word mask is needed.
	template <CoordinateSpace V, std::size_t K>
	[[nodiscard]] constexpr auto axes(std::size_t index) noexcept -> std::optional<Index<K>>
	{
		if (index >= PowerSpace<V, K>::size)
			return std::nullopt;
		Index<K> result{};
		auto limit = space_traits<V>::dimension;
		for (std::size_t k = K; k > 0; --k)
		{
			std::size_t low = k - 1, high = limit;
			while (high - low > 1)
			{
				auto mid = low + (high - low) / 2;
				auto binomial = checked_binomial(mid, k);
				if (binomial && *binomial <= index)
					low = mid;
				else
					high = mid;
			}
			result.at(k - 1) = low;
			index -= *checked_binomial(low, k);
			limit = low;
		}
		return result;
	}

	namespace basis
	{
		template <typename KValue>
		[[nodiscard]] constexpr auto component(KValue& value, std::size_t index) noexcept -> decltype(auto)
		{
			if constexpr (KValue::shape_type::rank == 0)
				return value.at({});
			else
				return value.at({index});
		}

		template <typename V, std::size_t K, ZeroCoefficient T>
		[[nodiscard]] constexpr auto zero() noexcept
		{
			KVector<V, K, T> result;
			std::ranges::fill(std::span{result.coefficients().data(), PowerSpace<V, K>::size},
			                  coefficient_traits<T>::zero());
			return result;
		}

		struct Term
		{
			std::size_t slot;
			int sign;
		};
		/// Merge two ordered tuples and count inversions. A repeated axis annihilates the term.
		template <std::size_t P, std::size_t Q>
		[[nodiscard]] constexpr auto merge(Index<P> a, Index<Q> b) noexcept -> Term
		{
			std::size_t i = 0, j = 0, slot = 0;
			int sign = 1;
			while (i < P || j < Q)
			{
				if (i < P && j < Q && a.at(i) == b.at(j))
					return {0, 0};
				std::size_t axis{};
				if (j == Q || (i < P && a.at(i) < b.at(j)))
					axis = a.at(i++);
				else
				{
					if ((P - i) % 2 != 0)
						sign = -sign;
					axis = b.at(j++);
				}
				slot += *checked_binomial(axis, i + j);
			}
			return {slot, sign};
		}

		/// Bound static storage to small exterior powers. Larger spaces compute indices on demand.
		template <typename V, std::size_t P, std::size_t Q>
		constexpr auto product_term(std::size_t i, std::size_t j) noexcept -> Term
		{
			if constexpr (space_traits<V>::dimension <= 5)
			{
				static constexpr auto terms = []
				{
					std::array<std::array<Term, PowerSpace<V, Q>::size>, PowerSpace<V, P>::size> result{};
					for (std::size_t a = 0; a < result.size(); ++a)
						for (std::size_t b = 0; b < result.at(a).size(); ++b)
							result.at(a).at(b) = merge(*axes<V, P>(a), *axes<V, Q>(b));
					return result;
				}();
				return terms.at(i).at(j);
			}
			else
				return merge(*axes<V, P>(i), *axes<V, Q>(j));
		}
	} // namespace basis

	template <typename V, std::size_t K, ExteriorCoefficient T>
	requires UnitCoefficient<T>
	[[nodiscard]] constexpr auto basis_element(std::size_t slot) noexcept -> std::optional<KVector<V, K, T>>
	{
		if (slot >= PowerSpace<V, K>::size)
			return std::nullopt;
		auto result = basis::zero<V, K, T>();
		basis::component(result, slot) = coefficient_traits<T>::one();
		return result;
	}

	template <CoordinateSpace V, ExteriorCoefficient T>
	[[nodiscard]] constexpr auto vector(const Element<V, T>& source) noexcept -> KVector<V, 1, T>
	{
		KVector<V, 1, T> result;
		for (std::size_t i = 0; i < space_traits<V>::dimension; ++i)
			result.at({i}) = source.at(*logical_index<typename space_traits<V>::shape_type>(i));
		return result;
	}

	template <typename V, std::size_t P, std::size_t Q, ExteriorCoefficient T>
	requires(detail::size_sum(P, Q).has_value())
	[[nodiscard]] constexpr auto wedge(const KVector<V, P, T>& a, const KVector<V, Q, T>& b) noexcept
	{
		if constexpr (P + Q > space_traits<V>::dimension)
			return Zero<V, P + Q, T>{};
		else
		{
			auto result = basis::zero<V, P + Q, T>();
			for (std::size_t i = 0; i < PowerSpace<V, P>::size; ++i)
			{
				for (std::size_t j = 0; j < PowerSpace<V, Q>::size; ++j)
				{
					const auto term = basis::product_term<V, P, Q>(i, j);
					if (term.sign == 0)
						continue;
					auto& slot = basis::component(result, term.slot);
					const auto value = basis::component(a, i) * basis::component(b, j);
					slot = slot + (term.sign > 0 ? value : -value);
				}
			}
			return result;
		}
	}
} // namespace almond::math::exterior
