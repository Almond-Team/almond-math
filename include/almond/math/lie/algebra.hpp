#pragma once
#include "almond/math/lie/linear.hpp"
#include "almond/math/lie/orthogonal.hpp"
#include "almond/math/lie/similarity.hpp"

namespace almond::math::lie
{
	namespace algebra_detail
	{
		template <typename F>
		struct Basis
		{
			static constexpr auto n = F::n;
			static constexpr auto planes = n * (n - 1) / 2;
			static constexpr bool similarity = std::same_as<F, Similarity<n>>;
			static constexpr auto dimension = planes + (F::affine ? n : 0) + (similarity ? 1 : 0);
			template <typename Visitor>
			static constexpr void visit(Visitor f)
			{
				std::size_t k{};
				auto plane = [&](auto i, auto j)
				{
					f(k, j, i, 1);
					f(k, i, j, -1);
					++k;
				};
				if constexpr (n == 3)
				{
					plane(1u, 2u);
					plane(2u, 0u);
					plane(0u, 1u);
				}
				else
					for (std::size_t i = 0; i < n; ++i)
						for (std::size_t j = i + 1; j < n; ++j)
							plane(i, j);
				if constexpr (F::affine)
					for (std::size_t i = 0; i < n; ++i)
						f(k++, i, n, 1);
				if constexpr (similarity)
					for (std::size_t i = 0; i < n; ++i)
						f(k, i, i, 1);
			}
		};
		template <>
		struct Basis<Cover<4>>
		{
			static constexpr std::size_t dimension = 6;
			template <typename Visitor>
			static constexpr void visit(Visitor f)
			{
				auto plane = [&](std::size_t k, std::size_t i, std::size_t j, int sign)
				{
					f(k, j, i, sign);
					f(k, i, j, -sign);
				};
				for (std::size_t i = 0; i < 3; ++i)
				{
					plane(i, 0, i + 1, 1);
					plane(i + 3, 0, i + 1, -1);
					plane(i, 1 + (i + 1) % 3, 1 + (i + 2) % 3, 1);
					plane(i + 3, 1 + (i + 1) % 3, 1 + (i + 2) % 3, 1);
				}
			}
		};
		template <std::size_t P, std::size_t Q, bool S>
		struct Basis<Orthogonal<P, Q, S>>
		{
			static constexpr auto n = P + Q;
			static constexpr auto dimension = n * (n - 1) / 2;
			template <typename Visitor>
			static constexpr void visit(Visitor f)
			{
				std::size_t k{};
				for (std::size_t i = 0; i < n; ++i)
					for (std::size_t j = i + 1; j < n; ++j)
					{
						f(k, j, i, 1);
						f(k, i, j, (i < P) == (j < P) ? -1 : 1);
						++k;
					}
			}
		};
		template <std::size_t N, bool S>
		struct Basis<Linear<N, S>>
		{
			static constexpr auto dimension = N * N - (S ? 1 : 0);
			template <typename Visitor>
			static constexpr void visit(Visitor f)
			{
				std::size_t k{};
				for (std::size_t i = 0; i < N; ++i)
					for (std::size_t j = 0; j < N; ++j)
						if (!S || i != j)
							f(k++, i, j, 1);
				if constexpr (S)
					for (std::size_t i = 0; i + 1 < N; ++i)
					{
						f(k, i, i, 1);
						f(k, N - 1, N - 1, -1);
						++k;
					}
			}
		};
	} // namespace algebra_detail
	template <typename F>
	inline constexpr auto dimension = algebra_detail::Basis<F>::dimension;
	template <typename F, typename Frame>
	struct TangentTag {};
	template <typename F, typename Frame = void>
	using Coordinates = VectorSpace<dimension<F>, TangentTag<F, Frame>>;
	namespace algebra_detail
	{
		template <typename F, typename T, typename Frame, bool Dual>
		struct Storage
		{
			using V = Coordinates<F, Frame>;
			using type = std::conditional_t<Dual, linalg::Covector<V, T>, Element<V, T>>;
		};
		template <typename F, typename T, typename Frame, bool Dual>
		requires(dimension<F> == 0)
		struct Storage<F, T, Frame, Dual>
		{
			using type = std::array<T, 0>;
		};
	} // namespace algebra_detail
	template <typename F, typename T, typename Frame, bool Dual>
	struct Local
	{
		using family = F;
		using scalar = T;
		using frame = Frame;
		static constexpr auto size = dimension<F>;
		typename algebra_detail::Storage<F, T, Frame, Dual>::type data{};
		[[nodiscard]] constexpr auto operator[](this auto&& self, std::size_t i) noexcept -> decltype(auto)
		{
			return self.data[i];
		}
		friend constexpr auto operator+(Local a, const Local& b) noexcept -> Local
		{
			for (std::size_t i = 0; i < size; ++i)
				a[i] += b[i];
			return a;
		}
		friend constexpr auto operator-(Local a, const Local& b) noexcept -> Local
		{
			for (std::size_t i = 0; i < size; ++i)
				a[i] -= b[i];
			return a;
		}
		friend constexpr auto operator*(Local a, T t) noexcept -> Local
		{
			for (std::size_t i = 0; i < size; ++i)
				a[i] *= t;
			return a;
		}
		friend constexpr auto operator-(Local a) noexcept -> Local
		{
			return a * T{-1};
		}
		[[nodiscard]] static constexpr auto basis(std::size_t i) noexcept -> std::optional<Local>
		{
			if (i >= size)
				return std::nullopt;
			Local result;
			result[i] = 1;
			return result;
		}
	};
	template <typename F, typename T = float, typename Frame = void>
	using Tangent = Local<F, T, Frame, false>;
	template <typename F, typename T = float, typename Frame = void>
	using Cotangent = Local<F, T, Frame, true>;
	template <typename F, typename T, typename Frame>
	[[nodiscard]] constexpr auto pair(const Cotangent<F, T, Frame>& a, const Tangent<F, T, Frame>& b) noexcept -> T
	{
		T value{};
		for (std::size_t i = 0; i < dimension<F>; ++i)
			value += a[i] * b[i];
		return value;
	}
	template <typename F, typename T, typename Frame>
	[[nodiscard]] constexpr auto hat(const Tangent<F, T, Frame>& x) noexcept
	{
		typename Group<F, T, Frame>::Matrix m;
		algebra_detail::Basis<F>::visit(
			[&](auto k, auto i, auto j, int sign)
			{
				m(i, j) += sign > 0 ? x[k] : -x[k];
			});
		return m;
	}
	namespace algebra_detail
	{
		/// Invert the Frobenius Gram of the ordered generators. The SL diagonal block is I + 11^T.
		template <typename F, typename T, typename Frame, bool Dual>
		constexpr auto inverse_gram(Local<F, T, Frame, Dual> x) noexcept
		{
			constexpr auto n = F::n;
			if constexpr (std::same_as<F, Linear<n, true>>)
			{
				T sum{};
				for (auto i = n * (n - 1); i < x.size; ++i)
					sum += x[i];
				for (auto i = n * (n - 1); i < x.size; ++i)
					x[i] -= sum / static_cast<T>(n);
			}
			else if constexpr (!std::same_as<F, Linear<n>>)
			{
				for (std::size_t i = 0; i < n * (n - 1) / 2; ++i)
					x[i] /= std::same_as<F, Cover<4>> ? 4 : 2;
				if constexpr (std::same_as<F, Similarity<n>>)
					x[x.size - 1] /= static_cast<T>(n);
			}
			return x;
		}
		template <typename F, typename T, typename Frame, bool Dual>
		constexpr auto collect(const typename Group<F, T, Frame>::Matrix& m) noexcept
		{
			Local<F, T, Frame, Dual> result;
			Basis<F>::visit(
				[&](auto k, auto i, auto j, int sign)
				{
					result[k] += sign > 0 ? m(i, j) : -m(i, j);
				});
			return result;
		}
	} // namespace algebra_detail
	template <typename F, typename T, typename Frame, std::size_t N>
	requires(N == F::size)
	[[nodiscard]] auto vee(const linalg::LinearMap<VectorSpace<N, Frame>, VectorSpace<N, Frame>, T>& m,
	                       T tolerance = group_detail::tolerance<T>) noexcept
		-> std::expected<Tangent<F, T, Frame>, NumericError>
	{
		if (!detail::finite(m))
			return std::unexpected(NumericError::non_finite);
		auto x = algebra_detail::inverse_gram(algebra_detail::collect<F, T, Frame, false>(m));
		const auto residual = linalg::frobenius_norm(m - hat(x));
		if (!std::isfinite(residual) || !std::isfinite(tolerance) ||
		    !(residual <= tolerance * std::max(T{1}, linalg::frobenius_norm(m))))
			return std::unexpected(NumericError::invalid_argument);
		return x;
	}
} // namespace almond::math::lie
