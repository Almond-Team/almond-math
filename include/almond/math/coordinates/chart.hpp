#pragma once
#include <utility>

#include "almond/math/calculus/forward.hpp"
#include "almond/math/calculus/smooth.hpp"
#include "almond/math/coordinates/axis.hpp"
#include "almond/math/geometry/roles.hpp"
#include "almond/math/linalg/least_squares.hpp"

namespace almond::math::coordinates
{
	namespace charts
	{
		template <typename B, typename T>
		constexpr auto constant(T x) -> B
		{
			if constexpr (std::constructible_from<B, T>)
				return B(x);
			else
				return B{constant<decltype(B{}.real)>(x)};
		}
		struct Everywhere
		{
			constexpr bool operator()(const auto&) const
			{
				return true;
			}
		};
	} // namespace charts
	/// Parameterization into a tagged ambient Euclidean space.
	template <class D, std::size_t N, class Frame, class T, class F, class Inverse, class Region>
	requires(N >= D::dimension)
	struct Chart
	{
		using DomainType = D;
		using Local = typename D::Space;
		using World = VectorSpace<N, Frame>;
		using Scalar = T;
		using Position = geometry::Point<T, Frame, N>;
		using Arguments = Coordinates<D, T>;
		using Differential = linalg::LinearMap<Local, World, T>;
		F formula;
		Inverse inverse_formula;
		Region contains;
		[[nodiscard]] auto evaluate(const Arguments& p) const -> std::expected<Position, NumericError>
		{
			if (!contains(p.components()))
				return std::unexpected(NumericError::out_of_range);
			auto x = formula(p.components());
			if (!linalg::factorization::finite(x))
				return std::unexpected(NumericError::non_finite);
			return Position{x};
		}
		[[nodiscard]] auto inverse(const Position& x) const -> std::expected<Arguments, NumericError>
		{
			if (!linalg::factorization::finite(x.coordinates()))
				return std::unexpected(NumericError::non_finite);
			if constexpr (std::same_as<Inverse, std::nullptr_t>)
				return std::unexpected(NumericError::unavailable);
			else
			{
				auto p = inverse_formula(x.coordinates());
				if (!p)
					return std::unexpected(p.error());
				auto q = Arguments::from_components(*p);
				if (!q)
					return std::unexpected(q.error());
				auto back = evaluate(*q);
				if (!back)
					return std::unexpected(back.error());
				T scale = 1, err = 0;
				for (std::size_t i = 0; i < N; ++i)
				{
					scale = std::max(scale, std::abs(x.coordinates()[i]));
					err = std::max(err, std::abs(back->coordinates()[i] - x.coordinates()[i]));
				}
				if (err > 128 * std::numeric_limits<T>::epsilon() * scale)
					return std::unexpected(NumericError::out_of_range);
				return q;
			}
		}
		[[nodiscard]] auto differential(const Arguments& p) const -> std::expected<Differential, NumericError>
		{
			auto x = evaluate(p);
			if (!x)
				return std::unexpected(x.error());
			Differential j;
			for (std::size_t i = 0; i < D::dimension; ++i)
			{
				Element<Local, T> dir;
				dir[i] = 1;
				linalg::set_column(
					j, i, calculus::jvp(formula, calculus::at(p.components()), calculus::along(dir)).derivative);
			}
			if (!linalg::factorization::finite(j))
				return std::unexpected(NumericError::non_finite);
			return j;
		}
	};
	template <class D, std::size_t N, class Frame = void, class T = double, class F, class Inverse = std::nullptr_t,
	          class Region = charts::Everywhere>
	auto chart(F f, Inverse inverse = nullptr, Region region = {})
	{
		return Chart<D, N, Frame, T, F, Inverse, Region>{std::move(f), std::move(inverse), std::move(region)};
	}
	template <std::size_t N, class T = double, class Frame = void, class Tag = void>
	auto cartesian()
	{
		using D = Cartesian<N, Tag>;
		return chart<D, N, Frame, T>(
			[]<class S, class B>(const Element<S, B>& u)
			{
				linalg::Vec<B, N, Frame> x;
				x.coefficients() = u.coefficients();
				return x;
			},
			[](const linalg::Vec<T, N, Frame>& x) -> std::expected<Element<typename D::Space, T>, NumericError>
			{
				Element<typename D::Space, T> u;
				u.coefficients() = x.coefficients();
				return u;
			});
	}
	template <class D, std::size_t N, class Frame, class T>
	auto affine(geometry::Point<T, Frame, N> origin,
	            linalg::LinearMap<typename D::Space, VectorSpace<N, Frame>, T> basis)
	{
		return chart<D, N, Frame, T>(
			[=]<class S, class B>(const Element<S, B>& u)
			{
				linalg::Vec<B, N, Frame> x;
				for (std::size_t i = 0; i < N; ++i)
				{
					x[i] = charts::constant<B>(origin.coordinates()[i]);
					for (std::size_t j = 0; j < D::dimension; ++j)
						x[i] = x[i] + charts::constant<B>(basis(i, j)) * u[j];
				}
				return x;
			},
			[=](const auto& x) -> std::expected<Element<typename D::Space, T>, NumericError>
			{
				auto f = linalg::qr(basis);
				if (!f)
					return std::unexpected(f.error());
				return linalg::least_squares(*f, x - origin.coordinates());
			});
	}
	namespace charts
	{
		template <class D, std::size_t N, class Frame, class T, bool Cylinder>
		auto radial()
		{
			constexpr auto dim = Cylinder ? 2 : N;
			return chart<D, N, Frame, T>(
				[]<class S, class B>(const Element<S, B>& u)
				{
					using std::cos;
					using std::sin;
					linalg::Vec<B, N, Frame> x;
					auto r = u[0];
					for (std::size_t i = 0; i + 1 < dim; ++i)
					{
						constexpr bool standard = std::same_as<typename D::tag, SphereTag>;
						const auto slot = standard ? (i == 0 ? 2u : 0u) : i;
						x[slot] = r * cos(u[i + 1]);
						r = r * sin(u[i + 1]);
					}
					if constexpr (Cylinder)
						x[2] = u[2];
					if constexpr (std::same_as<typename D::tag, SphereTag>)
						x[1] = r;
					else
						x[dim - 1] = r;
					return x;
				},
				[](const auto& x) -> std::expected<Element<typename D::Space, T>, NumericError>
				{
					Element<typename D::Space, T> u;
					auto component = [&](std::size_t i)
					{
						if constexpr (std::same_as<typename D::tag, SphereTag>)
							return x[(i + 2) % 3];
						else
							return x[i];
					};
					auto a = component(dim - 2), b = component(dim - 1);
					T tail = std::hypot(a, b);
					if (tail == 0)
						return std::unexpected(NumericError::singular);
					u[dim - 1] = std::atan2(b, a);
					for (std::size_t i = dim - 2; i > 0; --i)
					{
						u[i] = std::atan2(tail, component(i - 1));
						tail = std::hypot(tail, component(i - 1));
					}
					u[0] = tail;
					if constexpr (Cylinder)
						u[2] = x[2];
					return u;
				});
		}
	} // namespace charts
	template <class T = double, class Frame = void, class Az = Azimuth>
	auto polar()
	{
		return charts::radial<Polar<Az>, 2, Frame, T, false>();
	}
	template <class T = double, class Frame = void, class Az = Azimuth>
	auto cylindrical()
	{
		return charts::radial<Cylindrical<Az>, 3, Frame, T, true>();
	}
	template <class T = double, class Frame = void, class Az = Azimuth>
	auto spherical()
	{
		return charts::radial<Spherical<Az>, 3, Frame, T, false>();
	}
	template <std::size_t N, class T = double, class Frame = void, class Az = Azimuth>
	auto hyperspherical()
	{
		return charts::radial<Hyperspherical<N, Az>, N, Frame, T, false>();
	}
} // namespace almond::math::coordinates
