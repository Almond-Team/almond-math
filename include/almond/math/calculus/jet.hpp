#pragma once

#include <array>
#include <stdexcept>
#include <type_traits>

#include "almond/math/numbers/extension.hpp"

namespace almond::math::numbers
{
	template <detail::ValueCoefficient T, std::size_t N>
	requires(N > 1)
	struct MultiJet
	{
		T real{};
		std::array<T, N> tangent{};
		constexpr MultiJet() noexcept = default;
		explicit constexpr MultiJet(T value) noexcept : real(value) {}
		friend constexpr auto operator+(const MultiJet& a, const MultiJet& b) noexcept -> MultiJet
		{
			MultiJet out{a.real + b.real};
			for (std::size_t i = 0; i < N; ++i)
				out.tangent[i] = a.tangent[i] + b.tangent[i];
			return out;
		}
		friend constexpr auto operator-(const MultiJet& a) noexcept -> MultiJet
		{
			MultiJet out{-a.real};
			for (std::size_t i = 0; i < N; ++i)
				out.tangent[i] = -a.tangent[i];
			return out;
		}
		friend constexpr auto operator-(const MultiJet& a, const MultiJet& b) noexcept -> MultiJet
		{
			MultiJet result{a.real - b.real};
			for (std::size_t i = 0; i < N; ++i)
				result.tangent[i] = a.tangent[i] - b.tangent[i];
			return result;
		}
		friend constexpr auto operator*(const MultiJet& a, const MultiJet& b) noexcept -> MultiJet
		{
			MultiJet out{a.real * b.real};
			for (std::size_t i = 0; i < N; ++i)
				out.tangent[i] = a.real * b.tangent[i] + a.tangent[i] * b.real;
			return out;
		}
		friend constexpr auto operator*(const MultiJet& a, T b) noexcept -> MultiJet
		{
			MultiJet result{a.real * b};
			for (std::size_t i = 0; i < N; ++i)
				result.tangent[i] = a.tangent[i] * b;
			return result;
		}
		friend constexpr auto operator*(T a, const MultiJet& b) noexcept -> MultiJet
		{
			MultiJet result{a * b.real};
			for (std::size_t i = 0; i < N; ++i)
				result.tangent[i] = a * b.tangent[i];
			return result;
		}
		constexpr auto operator==(const MultiJet&) const -> bool = default;
	};
	template <typename T>
	struct jet_traits;
	template <typename T>
	requires(detail::SupportedCoefficient<T> || requires { requires coefficient_traits<T>::smooth; })
	struct jet_traits<Extension<T, 0>>
	{
		using scalar = T;
		static constexpr std::size_t width = 1;
	};
	template <typename T, std::size_t N>
	struct jet_traits<MultiJet<T, N>>
	{
		using scalar = T;
		static constexpr std::size_t width = N;
	};
	template <typename J>
	concept FirstOrder = requires { typename jet_traits<J>::scalar; };
	template <typename J>
	requires FirstOrder<std::remove_cvref_t<J>>
	constexpr auto tangent(J&& jet, std::size_t lane = 0) -> decltype(auto)
	{
		if constexpr (jet_traits<std::remove_cvref_t<J>>::width == 1)
		{
			if (lane != 0)
				throw std::out_of_range("Dual lane");
			if constexpr (std::is_lvalue_reference_v<J>)
				return (jet.imaginary);
			else
				return jet.imaginary;
		}
		else if constexpr (std::is_lvalue_reference_v<J>)
			return (jet.tangent.at(lane));
		else
			return auto(jet.tangent.at(lane));
	}
	template <FirstOrder J>
	constexpr auto operator/(const J& a, const J& b) noexcept -> J
	{
		J result{a.real / b.real};
		for (std::size_t i = 0; i < jet_traits<J>::width; ++i)
			tangent(result, i) = (tangent(a, i) - result.real * tangent(b, i)) / b.real;
		return result;
	}
	template <FirstOrder J>
	constexpr auto operator/(const J& a, typename jet_traits<J>::scalar b) noexcept -> J
	{
		J result{a.real / b};
		for (std::size_t i = 0; i < jet_traits<J>::width; ++i)
			tangent(result, i) = tangent(a, i) / b;
		return result;
	}
	template <FirstOrder J>
	constexpr auto operator/(typename jet_traits<J>::scalar a, const J& b) noexcept -> J
	{
		return J{a} / b;
	}
	template <FirstOrder J>
	constexpr auto operator+(const J& a, typename jet_traits<J>::scalar b) noexcept -> J
	{
		auto result = a;
		result.real = a.real + b;
		return result;
	}
	template <FirstOrder J>
	constexpr auto operator+(typename jet_traits<J>::scalar a, const J& b) noexcept -> J
	{
		auto result = b;
		result.real = a + b.real;
		return result;
	}
	template <FirstOrder J>
	constexpr auto operator-(const J& a, typename jet_traits<J>::scalar b) noexcept -> J
	{
		auto result = a;
		result.real = a.real - b;
		return result;
	}
	template <FirstOrder J>
	constexpr auto operator-(typename jet_traits<J>::scalar a, const J& b) noexcept -> J
	{
		return J{a} - b;
	}
} // namespace almond::math::numbers
namespace almond::math
{
	template <typename T, std::size_t N>
	struct coefficient_traits<numbers::MultiJet<T, N>>
	{
		using storage_type = numbers::MultiJet<T, N>;
		static constexpr bool smooth = true;
		static constexpr auto zero() noexcept -> storage_type
		{
			return {};
		}
		static constexpr auto one() noexcept -> storage_type
		{
			return storage_type{coefficient_traits<T>::one()};
		}
	};
	namespace calculus
	{
		namespace ad
		{
			template <typename T, std::size_t N>
			struct JetType
			{
				using type = numbers::MultiJet<T, N>;
			};
			template <typename T>
			struct JetType<T, 1>
			{
				using type = numbers::Dual<T>;
			};
		} // namespace ad
		template <typename T, std::size_t N = 1>
		using Jet = typename ad::JetType<T, N>::type;
		using numbers::tangent;
		template <numbers::FirstOrder J>
		constexpr auto stop_gradient(const J& value) noexcept -> J
		{
			return J{value.real};
		}
	} // namespace calculus
} // namespace almond::math
