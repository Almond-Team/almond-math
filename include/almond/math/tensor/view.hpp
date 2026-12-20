#pragma once

#include <cstddef>
#include <expected>
#include <span>
#include <tuple>
#include <utility>

#include "almond/math/core/coordinates.hpp"
#include "almond/math/spaces/dual.hpp"
#include "almond/math/storage/tensor_view.hpp"

namespace almond::math::tensor
{
	/// Factor types follow the axes. Like a span, this never owns the referenced storage.
	template <typename T, CoordinateSpace... Factors>
	class View
	{
	public:
		using element_type = T;
		using factors = std::tuple<Factors...>;
		using shape_type = Shape<space_traits<Factors>::dimension...>;
		static constexpr std::size_t rank = sizeof...(Factors);
		using mapping_type = TensorView<T, rank>;
		template <std::size_t I>
		using factor = std::tuple_element_t<I, factors>;

		[[nodiscard]] static constexpr auto from(mapping_type mapping) noexcept -> std::expected<View, ViewError>
		{
			if (mapping.extents() != shape_type::extents)
				return std::unexpected(ViewError::mismatched_extents);
			return View{mapping};
		}

		template <std::size_t Extent>
		[[nodiscard]] static constexpr auto make(std::span<T, Extent> buffer,
		                                         Index<rank> strides = packed_strides<shape_type>()) noexcept
			-> std::expected<View, ViewError>
		{
			auto mapping = mapping_type::make(buffer, shape_type::extents, strides);
			if (!mapping)
				return std::unexpected(mapping.error());
			return View{*mapping};
		}
		[[nodiscard]] constexpr auto at(const Index<rank>& index) const noexcept -> T&
		{
			return mapping_.at(index);
		}
		[[nodiscard]] constexpr auto strides() const noexcept -> Index<rank>
		{
			return mapping_.strides();
		}

		template <std::size_t... Axes>
		requires(detail::permutation<rank, Axes...>())
		[[nodiscard]] constexpr auto permute() const noexcept
		{
			return View<T, factor<Axes>...>{mapping_.template permute<Axes...>()};
		}
		[[nodiscard]] constexpr auto transpose() const noexcept
		requires(rank == 2)
		{
			return permute<1, 0>();
		}

		template <std::size_t I, std::size_t J>
		requires(I < rank && J < rank)
		[[nodiscard]] constexpr auto swap_axes() const noexcept
		{
			return [&]<std::size_t... A>(std::index_sequence<A...>)
			{
				return permute<(A == I ? J : A == J ? I : A)...>();
			}(std::make_index_sequence<rank>{});
		}

		template <std::size_t Axis>
		requires(Axis < rank)
		[[nodiscard]] constexpr auto fix(std::size_t position) const noexcept
		{
			return [&]<std::size_t... I>(std::index_sequence<I...>)
			{
				using Result = View<T, factor<(I < Axis ? I : I + 1)>...>;
				return mapping_.template fix<Axis>(position).transform(
					[](auto mapping)
					{
						return Result{mapping};
					});
			}(std::make_index_sequence<rank - 1>{});
		}

	private:
		template <typename, CoordinateSpace...>
		friend class View;
		explicit constexpr View(mapping_type mapping) noexcept : mapping_(mapping) {}
		mapping_type mapping_;
	};

	template <typename Space>
	inline constexpr bool shape_only = false;
	template <typename S, typename Tag>
	inline constexpr bool shape_only<TensorSpace<S, Tag>> = true;

	/// Attaches factors to shape-only data. Only an lvalue owner can supply the lifetime.
	template <CoordinateSpace... Factors, typename Owner>
	requires detail::is_element<std::remove_const_t<Owner>> && shape_only<typename Owner::space_type> &&
	         std::same_as<typename Owner::shape_type, Shape<space_traits<Factors>::dimension...>>
	[[nodiscard]] constexpr auto borrow(Owner& owner) noexcept
	{
		auto values = std::span{owner.coefficients().data(), Owner::shape_type::size};
		using T = typename decltype(values)::element_type;
		return *View<T, Factors...>::make(values);
	}
} // namespace almond::math::tensor
