#pragma once
#include "almond/math/exterior/blade.hpp"
#include "almond/math/exterior/duality.hpp"
#include "almond/math/geometry/projective.hpp"
#include "almond/math/linalg/inverse.hpp"
namespace almond::math::projective
{
	template <typename T, typename F, std::size_t N>
	[[nodiscard]] auto incident(const Point<T, F, N>& p, const Hyperplane<T, F, N>& plane,
	                            T tolerance = Point<T, F, N>::epsilon) noexcept -> bool
	{
		return std::abs(linalg::pair(plane.canonical(), p.canonical())) <= tolerance;
	}
	template <typename T, typename F, std::size_t N>
	[[nodiscard]] auto join(const Point<T, F, N>& p, const Point<T, F, N>& q) noexcept
	{
		return exterior::Blade<Space<N, F>, 2, T>::make(
			exterior::wedge(exterior::vector(p.canonical()), exterior::vector(q.canonical())),
			{Point<T, F, N>::epsilon});
	}
	template <typename T, typename F, std::size_t N>
	[[nodiscard]] auto meet(const Hyperplane<T, F, N>& p, const Hyperplane<T, F, N>& q) noexcept
	{
		auto forms = exterior::wedge(exterior::vector(p.canonical()), exterior::vector(q.canonical()));
		return exterior::Blade<Space<N, F>, N - 1, T>::make(exterior::inverse_complement(forms),
		                                                    {Point<T, F, N>::epsilon});
	}
	template <typename T, typename F, std::size_t N>
	[[nodiscard]] auto meet(const exterior::Blade<Space<N, F>, 2, T>& line, const Hyperplane<T, F, N>& plane) noexcept
	{
		const auto x = exterior::left_contract(exterior::vector(plane.canonical()), line.expand());
		typename Point<T, F, N>::Value result;
		for (std::size_t i = 0; i <= N; ++i)
			result.at({i}) = x.at({i});
		return Point<T, F, N>::make(result);
	}
	template <typename T, typename F, std::size_t N, typename To, std::size_t Rows, typename Source>
	requires(Rows >= 2 && std::same_as<Source, Space<N, F>>)
	[[nodiscard]] auto project(const linalg::LinearMap<Source, VectorSpace<Rows, WeightFirst<To>>, T>& map,
	                           const Point<T, F, N>& p) noexcept
	{
		return Point<T, To, Rows - 1>::make(linalg::apply(map, p.canonical()));
	}
	template <typename T, typename From = void, typename To = From, std::size_t N = 3>
	class Collineation
	{
	public:
		using V = Space<N, From>;
		using W = Space<N, To>;
		using Matrix = linalg::LinearMap<V, W, T>;
		[[nodiscard]] static auto make(const Matrix& h) noexcept -> std::expected<Collineation, NumericError>
		{
			const auto inverse = linalg::try_inverse(h);
			if (!inverse)
				return std::unexpected(inverse.error());
			return Collineation{h, linalg::dual_map(*inverse)};
		}
		[[nodiscard]] auto apply(const Point<T, From, N>& x) const noexcept
		{
			return project(map_, x);
		}
		[[nodiscard]] auto apply(const Hyperplane<T, From, N>& x) const noexcept
		{
			return Hyperplane<T, To, N>::make(linalg::apply(dual_, x.canonical()));
		}
		template <std::size_t K>
		[[nodiscard]] auto apply(const exterior::Blade<V, K, T>& x) const noexcept
		{
			return exterior::Blade<W, K, T>::make(exterior::pushforward(map_, x.expand()));
		}
		template <std::size_t K>
		[[nodiscard]] auto apply_dual(const exterior::Form<V, K, T>& x) const noexcept
		{
			return exterior::pushforward(dual_, x);
		}

	private:
		using Dual = linalg::LinearMap<dual_t<V>, dual_t<W>, T>;
		Collineation(Matrix h, Dual d) noexcept : map_(h), dual_(d) {}
		Matrix map_;
		Dual dual_;
	};
} // namespace almond::math::projective
