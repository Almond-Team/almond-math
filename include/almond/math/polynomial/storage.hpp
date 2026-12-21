#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <vector>

#include "almond/math/core/element.hpp"
#include "almond/math/core/numeric_error.hpp"
#include "almond/math/storage/strided_span.hpp"

namespace almond::math::polynomial
{
	enum class Basis
	{
		power,
		chebyshev,
		bernstein
	};
	struct Domain
	{
		double lower = 0, upper = 1;
		[[nodiscard]] auto valid() const noexcept -> bool
		{
			return std::isfinite(lower) && std::isfinite(upper) && lower < upper;
		}
		auto operator==(const Domain&) const -> bool = default;
	};

	template <typename T, Basis B = Basis::power>
	class PolynomialView
	{
		StridedSpan<const T> data_;
		constexpr PolynomialView(StridedSpan<const T> data, Domain interval) noexcept : data_(data), domain(interval) {}

	public:
		using value_type = T;
		static constexpr Basis basis = B;
		Domain domain;
		[[nodiscard]] static constexpr auto make(std::span<const T> data, std::size_t count, std::size_t stride = 1,
		                                         Domain domain = {}) noexcept
			-> std::expected<PolynomialView, ViewError>
		{
			auto view = StridedSpan<const T>::make(data, count, stride);
			if (!view)
				return std::unexpected(view.error());
			return PolynomialView{*view, domain};
		}
		[[nodiscard]] constexpr auto operator[](std::size_t i) const noexcept -> const T&
		{
			return data_[i];
		}
		[[nodiscard]] constexpr auto size() const noexcept -> std::size_t
		{
			return data_.size();
		}
		[[nodiscard]] constexpr auto stride() const noexcept -> std::size_t
		{
			return data_.stride();
		}
	};

	namespace storage
	{
		template <typename T, std::size_t N, Basis B>
		struct Buffer
		{
			std::array<T, N> data{};
		};
		template <detail::StorageCoefficient T, std::size_t N, Basis B>
		struct Buffer<T, N, B>
		{
			struct Axis {};
			using space_type = VectorSpace<N, Axis>;
			Coefficients<T, typename space_traits<space_type>::shape_type> data{};
		};
	} // namespace storage

	template <typename T, std::size_t Degree, Basis B = Basis::power>
	requires(Degree < std::numeric_limits<std::size_t>::max())
	struct Polynomial : storage::Buffer<T, Degree + 1, B>
	{
		using value_type = T;
		static constexpr Basis basis = B;
		static constexpr std::size_t max_degree = Degree;
		Domain domain{};
		constexpr Polynomial() = default;
		constexpr explicit Polynomial(const std::array<T, Degree + 1>& values, Domain d = {}) : domain(d)
		{
			for (std::size_t i = 0; i < size(); ++i)
				this->data[i] = values[i];
		}
		[[nodiscard]] static constexpr auto size() noexcept -> std::size_t
		{
			return Degree + 1;
		}
		[[nodiscard]] constexpr auto operator[](this auto& self, std::size_t i) noexcept -> decltype(auto)
		{
			return self.data[i];
		}
		[[nodiscard]] constexpr auto view() const& noexcept
		{
			return *PolynomialView<T, B>::make({this->data.data(), size()}, size(), 1, domain);
		}
		auto view() const&& = delete;
	};

	template <typename T, Basis B = Basis::power>
	struct DynamicPolynomial
	{
		using value_type = T;
		static constexpr Basis basis = B;
		std::vector<T> coefficients;
		Domain domain{};
		[[nodiscard]] auto size() const noexcept -> std::size_t
		{
			return coefficients.size();
		}
		[[nodiscard]] auto operator[](this auto& self, std::size_t i) noexcept -> decltype(auto)
		{
			return self.coefficients[i];
		}
		[[nodiscard]] auto view() const& noexcept
		{
			return *PolynomialView<T, B>::make(coefficients, size(), 1, domain);
		}
		auto view() const&& = delete;
	};

	template <typename P>
	concept Univariate = requires(const P& p, std::size_t i) {
		typename P::value_type;
		{
			P::basis
		} -> std::convertible_to<Basis>;
		{
			p.domain
		} -> std::convertible_to<Domain>;
		{
			p.size()
		} -> std::same_as<std::size_t>;
		{
			p[i]
		} -> std::same_as<const typename P::value_type&>;
	};
	template <typename P>
	concept Power = Univariate<P> && P::basis == Basis::power;

	template <Power P>
	[[nodiscard]] constexpr auto degree(const P& p) -> std::optional<std::size_t>
	{
		for (auto n = p.size(); n > 0; --n)
			if (p[n - 1] != typename P::value_type{})
				return n - 1;
		return {};
	}
	struct Reduction
	{
		std::optional<std::size_t> before, after;
		double dropped_max;
	};
	template <Power P>
	requires detail::SupportedCoefficient<typename P::value_type>
	[[nodiscard]] auto reduced_degree(const P& p, double absolute) -> std::expected<Reduction, NumericError>
	{
		if (absolute < 0 || !std::isfinite(absolute))
			return std::unexpected(NumericError::invalid_argument);
		Reduction r{degree(p), {}, 0};
		for (auto n = p.size(); n > 0; --n)
		{
			double a = std::abs(p[n - 1]);
			if (!std::isfinite(a))
				return std::unexpected(NumericError::non_finite);
			if (a > absolute)
			{
				r.after = n - 1;
				break;
			}
			r.dropped_max = std::max(r.dropped_max, a);
		}
		return r;
	}
} // namespace almond::math::polynomial
