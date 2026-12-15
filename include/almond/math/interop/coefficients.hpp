#pragma once

#include <concepts>
#include <expected>
#include <type_traits>
#include <variant>

#include "almond/math/core/detail/logical_indices.hpp"
#include "almond/math/linalg/quaternion.hpp"
#include "almond/math/storage/matrix_view.hpp"
#include "almond/math/storage/strided_span.hpp"

namespace almond::math::interop
{
	namespace coefficient_detail
	{
		template <typename View, typename Value>
		concept MatchingView =
			almond::math::detail::is_element<Value> &&
			std::same_as<std::remove_const_t<typename View::element_type>, typename Value::coefficient_type> &&
			requires(View view, const Index<Value::shape_type::rank>& index) {
				{
					view.extents()
				} -> std::same_as<Index<Value::shape_type::rank>>;
				view.at(index);
			};
	} // namespace coefficient_detail

	template <typename Target, typename View>
	requires coefficient_detail::MatchingView<View, Target>
	[[nodiscard]] constexpr auto import_coefficients(const View& source) noexcept -> std::expected<Target, ViewError>
	{
		using Shape = typename Target::shape_type;
		if (source.extents() != Shape::extents)
		{
			return std::unexpected(ViewError::mismatched_extents);
		}
		Target output;
		almond::math::detail::visit_indices(Shape::extents,
		                                    [&](const auto& index)
		                                    {
												output.at(index) = source.at(index);
												return true;
											});
		return output;
	}

	template <typename View, typename Value>
	requires coefficient_detail::MatchingView<View, Value> && (!std::is_const_v<typename View::element_type>)
	[[nodiscard]] constexpr auto export_coefficients(View destination, Value source) noexcept
		-> std::expected<void, ViewError>
	{
		using Shape = typename Value::shape_type;
		if (destination.extents() != Shape::extents)
		{
			return std::unexpected(ViewError::mismatched_extents);
		}
		almond::math::detail::visit_indices(Shape::extents,
		                                    [&](const auto& index)
		                                    {
												destination.at(index) = source.at(index);
												return true;
											});
		return {};
	}

	enum class QuaternionOrder
	{
		wxyz,
		xyzw,
	};

	template <typename T>
	requires almond::math::detail::SupportedCoefficient<std::remove_const_t<T>>
	[[nodiscard]] constexpr auto import_quaternion(StridedSpan<T> source, QuaternionOrder order) noexcept
		-> std::expected<linalg::Quat<std::remove_const_t<T>>, ViewError>
	{
		if (source.size() != 4)
		{
			return std::unexpected(ViewError::mismatched_extents);
		}
		if (order == QuaternionOrder::xyzw)
		{
			return linalg::Quat<std::remove_const_t<T>>{source.at({3}), source.at({0}), source.at({1}), source.at({2})};
		}
		return linalg::Quat<std::remove_const_t<T>>{source.at({0}), source.at({1}), source.at({2}), source.at({3})};
	}

	template <almond::math::detail::SupportedCoefficient T>
	[[nodiscard]] constexpr auto export_quaternion(StridedSpan<T> destination, const linalg::Quat<T>& value,
	                                               QuaternionOrder order) noexcept -> std::expected<void, ViewError>
	{
		if (destination.size() != 4)
		{
			return std::unexpected(ViewError::mismatched_extents);
		}
		const auto coefficients = value.coefficients();
		for (std::size_t channel = 0; channel < 4; ++channel)
		{
			const auto component = order == QuaternionOrder::xyzw ? (channel + 1) % 4 : channel;
			destination.at({channel}) = coefficients.at({component});
		}
		return {};
	}

	using RotationImportError = std::variant<ViewError, NumericError>;

	template <typename From, typename To = From, typename T>
	requires almond::math::detail::SupportedCoefficient<std::remove_const_t<T>>
	[[nodiscard]] auto import_rotation(StridedSpan<T> source, QuaternionOrder order) noexcept
		-> std::expected<linalg::UnitQuat<std::remove_const_t<T>, From, To>, RotationImportError>
	{
		const auto raw = import_quaternion(source, order);
		if (!raw)
		{
			return std::unexpected(RotationImportError{raw.error()});
		}
		auto rotation = linalg::UnitQuat<std::remove_const_t<T>, From, To>::from_quat(*raw);
		if (!rotation)
		{
			return std::unexpected(RotationImportError{rotation.error()});
		}
		return *rotation;
	}
} // namespace almond::math::interop
