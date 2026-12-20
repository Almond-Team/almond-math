#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <span>
#include <utility>

#include "almond/math/ga/products.hpp"

namespace almond::math::ga::detail
{
	template <CliffordAlgebra Algebra, std::size_t N>
	consteval auto valid_support(const std::array<std::size_t, N>& masks) -> bool
	{
		for (std::size_t index = 0; index < N; ++index)
		{
			if (masks.at(index) >= algebra_traits<Algebra>::blade_count ||
			    (index > 0 && masks.at(index - 1) >= masks.at(index)))
			{
				return false;
			}
		}
		return true;
	}
} // namespace almond::math::ga::detail

namespace almond::math::ga
{
	/// Owns the coefficients of the listed blades in increasing mask order. Unlisted blades read as zero.
	template <detail::CliffordAlgebra Algebra, almond::math::detail::SupportedCoefficient T, std::size_t... Blades>
	requires(detail::valid_support<Algebra>(std::array<std::size_t, sizeof...(Blades)>{Blades...}))
	class SparseMV
	{
	public:
		using algebra_type = Algebra;
		using coefficient_type = T;
		static constexpr std::array<std::size_t, sizeof...(Blades)> support{Blades...};

		constexpr SparseMV() noexcept = default;
		explicit constexpr SparseMV(std::array<T, sizeof...(Blades)> values) noexcept : coefficients_{values} {}

		[[nodiscard]] constexpr auto coefficients() & noexcept -> std::array<T, sizeof...(Blades)>&
		{
			return coefficients_;
		}

		[[nodiscard]] constexpr auto coefficients() const& noexcept -> const std::array<T, sizeof...(Blades)>&
		{
			return coefficients_;
		}

		/// The mask must belong to the algebra's basis.
		[[nodiscard]] constexpr auto coefficient(std::size_t mask) const noexcept -> T
		{
			assert(mask < algebra_traits<Algebra>::blade_count);
			for (std::size_t index = 0; index < support.size(); ++index)
			{
				if (support.at(index) == mask)
				{
					return coefficients_.at(index);
				}
			}
			return T{};
		}

	private:
		std::array<T, sizeof...(Blades)> coefficients_{};
	};
} // namespace almond::math::ga

namespace almond::math::ga::detail
{
	template <std::size_t Capacity>
	struct SupportPlan
	{
		std::array<std::size_t, Capacity> masks{};
		std::size_t size{};
		constexpr auto insert(std::size_t mask) noexcept -> void
		{
			std::size_t i{};
			while (i < size && masks.at(i) < mask)
				++i;
			if (i < size && masks.at(i) == mask)
				return;
			for (auto j = size; j > i; --j)
				masks.at(j) = masks.at(j - 1);
			masks.at(i) = mask;
			++size;
		}
	};

	template <CliffordAlgebra Algebra>
	consteval auto support_if(auto predicate)
	{
		constexpr auto capacity = algebra_traits<Algebra>::blade_count;
		SupportPlan<capacity> result;
		for (std::size_t mask = 0; mask < capacity; ++mask)
		{
			if (predicate(mask))
			{
				result.masks.at(result.size++) = mask;
			}
		}
		return result;
	}

	template <typename Algebra, typename T, auto Plan>
	struct ResultFor
	{
		static constexpr auto masks = Plan.masks;

		template <std::size_t Index>
		static constexpr std::size_t blade = std::get<Index>(masks);

		template <std::size_t... Index>
		static auto type_for(std::index_sequence<Index...>) -> SparseMV<Algebra, T, blade<Index>...>;

		using type = decltype(type_for(std::make_index_sequence<Plan.size>{}));
	};

	struct Contribution
	{
		std::size_t left, right, output;
		int weight;
	};

	template <Product Operation, typename Left, typename Right>
	consteval auto sparse_product_plan()
	{
		using Algebra = Left::algebra_type;
		constexpr auto capacity =
			std::min(algebra_traits<Algebra>::blade_count, Left::support.size() * Right::support.size());
		struct Plan
		{
			SupportPlan<capacity> support;
			std::array<Contribution, Left::support.size() * Right::support.size()> terms{};
			std::size_t size{};
		};
		Plan result;

		for (std::size_t left = 0; left < Left::support.size(); ++left)
		{
			for (std::size_t right = 0; right < Right::support.size(); ++right)
			{
				const auto term = blade_product<Algebra, Operation>(Left::support.at(left), Right::support.at(right));
				if (term.weight != 0)
				{
					result.support.insert(term.mask);
					result.terms.at(result.size++) = {left, right, term.mask, term.weight};
				}
			}
		}
		for (std::size_t i = 0; i < result.size; ++i)
		{
			auto& output = result.terms.at(i).output;
			std::size_t slot = 0;
			while (result.support.masks.at(slot) != output)
				++slot;
			output = slot;
		}
		return result;
	}

	template <Product Operation, CliffordAlgebra Algebra, almond::math::detail::SupportedCoefficient T,
	          std::size_t... Left, std::size_t... Right>
	[[nodiscard]] constexpr auto sparse_product(const SparseMV<Algebra, T, Left...>& lhs,
	                                            const SparseMV<Algebra, T, Right...>& rhs) noexcept
	{
		constexpr auto plan =
			sparse_product_plan<Operation, SparseMV<Algebra, T, Left...>, SparseMV<Algebra, T, Right...>>();
		typename ResultFor<Algebra, T, plan.support>::type result;
		for (const auto& term : std::span{plan.terms}.first(plan.size))
		{
			result.coefficients().at(term.output) +=
				static_cast<T>(term.weight) * (lhs.coefficients().at(term.left) * rhs.coefficients().at(term.right));
		}
		return result;
	}
} // namespace almond::math::ga::detail

namespace almond::math::ga
{
	template <detail::CliffordAlgebra Algebra, almond::math::detail::SupportedCoefficient T, std::size_t... Blades>
	[[nodiscard]] constexpr auto to_dense(const SparseMV<Algebra, T, Blades...>& value) noexcept -> DenseMV<Algebra, T>
	{
		DenseMV<Algebra, T> result;
		for (std::size_t index = 0; index < value.support.size(); ++index)
		{
			// NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
			result[value.support.at(index)] = value.coefficients().at(index);
		}
		return result;
	}

	/// Selects only the requested blades, explicitly discarding any other coefficients.
	template <std::size_t... Masks, detail::CliffordAlgebra Algebra, almond::math::detail::SupportedCoefficient T>
	[[nodiscard]] constexpr auto project(const DenseMV<Algebra, T>& value) noexcept -> SparseMV<Algebra, T, Masks...>
	{
		// NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
		return SparseMV<Algebra, T, Masks...>{std::array<T, sizeof...(Masks)>{value[Masks]...}};
	}

	template <std::size_t... Masks, detail::CliffordAlgebra Algebra, almond::math::detail::SupportedCoefficient T,
	          std::size_t... Blades>
	[[nodiscard]] constexpr auto project(const SparseMV<Algebra, T, Blades...>& value) noexcept
		-> SparseMV<Algebra, T, Masks...>
	{
		return SparseMV<Algebra, T, Masks...>{std::array<T, sizeof...(Masks)>{value.coefficient(Masks)...}};
	}

	template <detail::CliffordAlgebra Algebra, almond::math::detail::SupportedCoefficient T, std::size_t... Left,
	          std::size_t... Right>
	[[nodiscard]] constexpr auto operator+(const SparseMV<Algebra, T, Left...>& lhs,
	                                       const SparseMV<Algebra, T, Right...>& rhs) noexcept
	{
		constexpr auto support = []
		{
			detail::SupportPlan<sizeof...(Left) + sizeof...(Right)> plan;
			(plan.insert(Left), ...);
			(plan.insert(Right), ...);
			return plan;
		}();
		using Result = typename detail::ResultFor<Algebra, T, support>::type;
		Result result;
		for (std::size_t index = 0; index < Result::support.size(); ++index)
		{
			const auto mask = Result::support.at(index);
			result.coefficients().at(index) = lhs.coefficient(mask) + rhs.coefficient(mask);
		}
		return result;
	}

	template <std::size_t K, detail::CliffordAlgebra Algebra, almond::math::detail::SupportedCoefficient T,
	          std::size_t... Blades>
	requires(K <= algebra_traits<Algebra>::vector_dimension)
	[[nodiscard]] constexpr auto grade(const SparseMV<Algebra, T, Blades...>& value) noexcept
	{
		constexpr auto support = []
		{
			detail::SupportPlan<sizeof...(Blades)> plan;
			for (auto mask : SparseMV<Algebra, T, Blades...>::support)
				if (algebra_traits<Algebra>::blade_grade(mask) == K)
					plan.masks.at(plan.size++) = mask;
			return plan;
		}();
		using Result = typename detail::ResultFor<Algebra, T, support>::type;
		Result result;
		for (std::size_t index = 0; index < Result::support.size(); ++index)
		{
			result.coefficients().at(index) = value.coefficient(Result::support.at(index));
		}
		return result;
	}

	template <detail::CliffordAlgebra Algebra, almond::math::detail::SupportedCoefficient T, std::size_t... Left,
	          std::size_t... Right>
	[[nodiscard]] constexpr auto geometric_product(const SparseMV<Algebra, T, Left...>& lhs,
	                                               const SparseMV<Algebra, T, Right...>& rhs) noexcept
	{
		return detail::sparse_product<detail::Product::geometric>(lhs, rhs);
	}

	template <detail::CliffordAlgebra Algebra, almond::math::detail::SupportedCoefficient T, std::size_t... Left,
	          std::size_t... Right>
	[[nodiscard]] constexpr auto wedge(const SparseMV<Algebra, T, Left...>& lhs,
	                                   const SparseMV<Algebra, T, Right...>& rhs) noexcept
	{
		return detail::sparse_product<detail::Product::exterior>(lhs, rhs);
	}

	template <detail::CliffordAlgebra Algebra, almond::math::detail::SupportedCoefficient T, std::size_t... Left,
	          std::size_t... Right>
	[[nodiscard]] constexpr auto left_contract(const SparseMV<Algebra, T, Left...>& lhs,
	                                           const SparseMV<Algebra, T, Right...>& rhs) noexcept
	{
		return detail::sparse_product<detail::Product::left>(lhs, rhs);
	}

	template <detail::CliffordAlgebra Algebra, almond::math::detail::SupportedCoefficient T, std::size_t... Left,
	          std::size_t... Right>
	[[nodiscard]] constexpr auto right_contract(const SparseMV<Algebra, T, Left...>& lhs,
	                                            const SparseMV<Algebra, T, Right...>& rhs) noexcept
	{
		return detail::sparse_product<detail::Product::right>(lhs, rhs);
	}

	template <detail::CliffordAlgebra Algebra, almond::math::detail::SupportedCoefficient T, std::size_t... Blades>
	[[nodiscard]] constexpr auto reverse(SparseMV<Algebra, T, Blades...> value) noexcept
		-> SparseMV<Algebra, T, Blades...>
	{
		for (std::size_t index = 0; index < value.support.size(); ++index)
		{
			if (detail::reverse_sign(algebra_traits<Algebra>::blade_grade(value.support.at(index))) < 0)
			{
				value.coefficients().at(index) = -value.coefficients().at(index);
			}
		}
		return value;
	}
} // namespace almond::math::ga
