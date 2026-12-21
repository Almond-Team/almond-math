#pragma once
#include <optional>

#include "almond/math/calculus/difference.hpp"
#include "almond/math/calculus/higher.hpp"
#include "almond/math/numbers/multicomplex_functions.hpp"

namespace almond::math::calculus
{
	enum class Continuation
	{
		analytic,
		unavailable
	};
	template <class Y, typename T, std::size_t K>
	struct MulticomplexEstimate
	{
		std::array<T, K> steps;
		std::size_t evaluations;
		std::expected<Y, DifferenceError> estimate;
	};

	namespace fd
	{
		template <typename V>
		struct unwrapped
		{
			using type = V;
			static auto value(const V& v) -> const V&
			{
				return v;
			}
		};
		template <typename V>
		struct unwrapped<std::expected<V, NumericError>>
		{
			using type = V;
			static auto value(const std::expected<V, NumericError>& v) -> const V&
			{
				return *v;
			}
		};

		template <std::size_t J = 0, typename Z, typename T, std::size_t K, class Entry>
		void seed(Z& z, const std::array<T, K>& h, Entry& entry, std::size_t i, std::optional<DifferenceError>& error)
		{
			if (error)
				return;
			const auto direction = entry(J, i);
			auto& component = numbers::mc::component<(std::size_t{1} << J)>(z);
			component = h[J] * direction;
			if (!std::isfinite(component))
				error = DifferenceError::non_finite;
			else if (direction != 0 && component == 0)
				error = DifferenceError::collapsed;
			if constexpr (J + 1 < K)
				seed<J + 1>(z, h, entry, i, error);
		}
		template <class F, typename... X, detail::SupportedCoefficient T, std::size_t K, class Entry>
		requires(K > 0 && (std::same_as<detail::coefficient_type_t<X>, T> && ...))
		auto probe(F&& f, const Arguments<X...>& p, const std::array<T, K>& h, Continuation continuation, Entry entry)
		{
			using Z = numbers::Multicomplex<T, K>;
			constexpr auto full = numbers::mc::count<Z> - 1;
			T divisor = 1;
			std::optional<DifferenceError> error;
			if (continuation != Continuation::analytic)
				error = DifferenceError::domain;
			for (T v : h)
			{
				if (!(v > 0) || !std::isfinite(v))
				{
					error = DifferenceError::invalid_step;
					break;
				}
				divisor *= v;
				if (divisor == 0 || !std::isfinite(divisor))
				{
					error = DifferenceError::collapsed;
					break;
				}
			}
			auto lift = [&](auto x, std::size_t i)
			{
				auto z = numbers::mc::embed<K>(x);
				if (!std::isfinite(x))
					error = DifferenceError::non_finite;
				seed(z, h, entry, i, error);
				return z;
			};
			auto args = ad::lift_each(p, lift);
			using Raw = std::remove_cvref_t<decltype(std::apply(f, args))>;
			using Active = typename unwrapped<Raw>::type;
			auto extract = [&](const Active& result)
			{
				return ad::map(result,
				               [&](const Z& v, std::size_t)
				               {
								   const T d = numbers::mc::component<full>(v) / divisor;
								   if (!numbers::is_finite(v) || !std::isfinite(d))
									   error = DifferenceError::non_finite;
								   return d;
							   });
			};
			using Report = MulticomplexEstimate<decltype(extract(std::declval<Active>())), T, K>;
			if (error)
				return Report{h, 0, std::unexpected(*error)};
			const auto raw = std::apply(f, args);
			if constexpr (!std::same_as<Raw, Active>)
			{
				if (!raw)
					return Report{h, 1,
					              std::unexpected(raw.error() == NumericError::non_finite ||
					                                      raw.error() == NumericError::out_of_range ?
					                                  DifferenceError::non_finite :
					                                  DifferenceError::domain)};
			}
			auto estimate = extract(unwrapped<Raw>::value(raw));
			if (error)
				return Report{h, 1, std::unexpected(*error)};
			return Report{h, 1, estimate};
		}
	} // namespace fd

	/// The caller certifies analytic continuation of the active expression, including its branch choices.
	template <class F, typename... X, detail::SupportedCoefficient T, std::size_t K>
	[[nodiscard]] auto multicomplex_step(F&& f, const Arguments<X...>& p,
	                                     const std::array<Direction<X...>, K>& directions,
	                                     const std::array<T, K>& steps, Continuation continuation)
	{
		std::array<std::array<T, (ad::width<X>() + ...)>, K> flattened{};
		for (std::size_t i = 0; i < K; ++i)
			flattened[i] = ad::flatten(directions[i]);
		return fd::probe(f, p, steps, continuation,
		                 [&](auto j, auto i)
		                 {
							 return flattened[j][i];
						 });
	}

	template <std::size_t... Variables, class F, typename... X, detail::SupportedCoefficient T>
	requires(sizeof...(Variables) > 0 && ((Variables < (ad::width<X>() + ...)) && ...))
	[[nodiscard]] auto multicomplex_partial(F&& f, const Arguments<X...>& p,
	                                        const std::array<T, sizeof...(Variables)>& steps, Continuation continuation)
	{
		constexpr std::array sequence{Variables...};
		return fd::probe(f, p, steps, continuation,
		                 [&](auto j, auto i)
		                 {
							 return T(sequence[j] == i);
						 });
	}
} // namespace almond::math::calculus
