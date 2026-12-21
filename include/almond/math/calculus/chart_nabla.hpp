#pragma once
#include "almond/math/calculus/nabla.hpp"
#include "almond/math/coordinates/differential.hpp"
#include "almond/math/exterior/map.hpp"

namespace almond::math::calculus
{
	namespace local
	{
		struct Failure
		{
			NumericError reason;
		};
		template <class B>
		auto scalar(const B& b)
		{
			if constexpr (numbers::FirstOrder<B>)
				return scalar(b.real);
			else
				return b;
		}

		template <class V, class B>
		struct Geometry
		{
			linalg::LinearMap<V, dual_t<V>, B> flat;
			linalg::LinearMap<dual_t<V>, V, B> sharp;
			B density;
		};

		/// Differentiate a fixed SPD branch, including the inverse and the volume.
		template <class V, class B>
		auto factor(linalg::LinearMap<V, V, B> g)
		{
			constexpr auto n = space_traits<V>::dimension;
			using std::sqrt;
			using T = decltype(scalar(B{}));
			const auto one = coefficient_traits<B>::one();
			Geometry<V, B> r{};
			r.density = one;
			T scale{};
			for (std::size_t i = 0; i < n; ++i)
			{
				scale = std::max(scale, std::abs(scalar(g(i, i))));
				r.sharp(i, i) = one;
				for (std::size_t j = 0; j < n; ++j)
				{
					if (!std::isfinite(scalar(g(i, j))))
						throw Failure{NumericError::non_finite};
					if (scalar(g(i, j)) != scalar(g(j, i)))
						throw Failure{NumericError::invalid_argument};
					r.flat(i, j) = g(i, j);
				}
			}
			const auto threshold = 32 * std::numeric_limits<T>::epsilon();
			for (std::size_t i = 0; i < n; ++i)
			{
				const B pivot = g(i, i);
				if (!(scalar(pivot) > scale * threshold * threshold))
					throw Failure{NumericError::singular};
				r.density = r.density * sqrt(pivot);
				for (std::size_t k = 0; k < n; ++k)
				{
					g(i, k) = g(i, k) / pivot;
					r.sharp(i, k) = r.sharp(i, k) / pivot;
				}
				for (std::size_t j = 0; j < n; ++j)
					if (i != j)
					{
						const B multiplier = g(j, i);
						for (std::size_t k = 0; k < n; ++k)
						{
							g(j, k) = g(j, k) - multiplier * g(i, k);
							r.sharp(j, k) = r.sharp(j, k) - multiplier * r.sharp(i, k);
						}
					}
			}
			if (!(scalar(r.density) > 0) || !std::isfinite(scalar(r.density)))
				throw Failure{NumericError::out_of_range};
			return r;
		}

		template <class B, class V>
		auto direction(std::size_t i)
		{
			Element<V, B> v;
			v[i] = coefficient_traits<B>::one();
			return v;
		}
	} // namespace local
	/// Field expressions take chart parameters. evaluate() checks the chart and propagates probe failures.
	template <class C, Method M = Method::forward_ad, class G = std::nullptr_t>
	class ChartNabla
	{
	public:
		using T = typename C::Scalar;
		using V = typename C::Local;
		using Point = typename C::Arguments;
		static constexpr auto n = C::DomainType::dimension;
		ChartNabla(C map, G metric = {}, T step = T{1} / T{128}, Orientation o = Orientation::positive,
		           Stencil stencil = Stencil::central)
			: chart_(std::move(map)), metric_(std::move(metric)), step_(step), orientation_(o), stencil_(stencil)
		{}
		auto orientation() const noexcept
		{
			return orientation_;
		}
		auto chart() const noexcept -> const C&
		{
			return chart_;
		}

		template <class F, class B>
		auto partial(const F& f, const Element<V, B>& x, std::size_t i) const
		{
			if (i >= n)
				throw local::Failure{NumericError::out_of_range};
			const auto v = local::direction<B, V>(i);
			if constexpr (M == Method::forward_ad)
				return calculus::jvp(f, at(x), along(v)).derivative;
			else
			{
				if (stencil_ == Stencil::second)
					throw local::Failure{NumericError::invalid_argument};
				auto r = directional_difference(f, x, v, step_, stencil_, coordinates::stencil_domain(chart_));
				if (!r)
					throw local::Failure{r.error().reason == DifferenceError::domain ? NumericError::out_of_range :
					                     r.error().reason == DifferenceError::non_finite ?
					                                                                   NumericError::non_finite :
					                                                                   NumericError::invalid_argument};
				return *r;
			}
		}
		template <class B>
		auto gram(const Element<V, B>& x) const
		{
			if constexpr (!std::same_as<G, std::nullptr_t>)
				return metric_(x);
			else
			{
				linalg::LinearMap<V, typename C::World, B> j;
				for (std::size_t k = 0; k < n; ++k)
				{
					const auto col = partial(chart_.formula, x, k);
					for (std::size_t i = 0; i < space_traits<typename C::World>::dimension; ++i)
						j(i, k) = col[i];
				}
				return linalg::compose(linalg::transpose(j), j);
			}
		}
		template <class B>
		auto geometry(const Element<V, B>& x) const
		{
			return local::factor(gram(x));
		}

		template <class F>
		auto evaluate(const F& f, const Point& p) const
			-> std::expected<std::remove_cvref_t<std::invoke_result_t<const F&, const Element<V, T>&>>, NumericError>
		{
			if (!chart_.contains(p.components()))
				return std::unexpected(NumericError::out_of_range);
			try
			{
				auto y = f(p.components());
				if constexpr (requires { typename decltype(y)::space_type; } || std::floating_point<decltype(y)>)
					if (!fd::finite(y))
						return std::unexpected(NumericError::non_finite);
				return y;
			}
			catch (const local::Failure& error)
			{
				return std::unexpected(error.reason);
			}
		}

		template <class F>
		auto df(F f) const
		{
			return [op = *this, f]<class B>(const Element<V, B>& x)
			{
				linalg::Covector<V, B> a;
				for (std::size_t i = 0; i < n; ++i)
					a[i] = op.partial(f, x, i);
				return a;
			};
		}
		template <class F>
		auto gradient(F f) const
		{
			return [op = *this, derivative = df(f)](const auto& x)
			{
				return linalg::apply(op.geometry(x).sharp, derivative(x));
			};
		}
		template <class F>
		auto flat(F f) const
		{
			return [op = *this, f](const auto& x)
			{
				return linalg::apply(op.geometry(x).flat, f(x));
			};
		}
		template <class F>
		auto divergence(F f) const
		{
			return [op = *this, f]<class B>(const Element<V, B>& x)
			{
				const auto rho = op.geometry(x).density;
				auto flux = [&](const auto& y)
				{
					using R = std::remove_cvref_t<decltype(y)>;
					static_assert(std::same_as<std::remove_cvref_t<decltype(f(y))>, R>);
					return f(y) * op.geometry(y).density;
				};
				B sum{};
				for (std::size_t i = 0; i < n; ++i)
					sum = sum + op.partial(flux, x, i)[i];
				return sum / rho;
			};
		}
		template <class F>
		auto laplacian(F f) const
		{
			return divergence(gradient(f));
		}
		template <class F>
		auto df(F f, const Point& p) const
		{
			return evaluate(df(f), p);
		}
		template <class F>
		auto gradient(F f, const Point& p) const
		{
			return evaluate(gradient(f), p);
		}
		template <class F>
		auto divergence(F f, const Point& p) const
		{
			return evaluate(divergence(f), p);
		}
		template <class F>
		auto laplacian(F f, const Point& p) const
		{
			return evaluate(laplacian(f), p);
		}

		template <std::size_t K, class F>
		requires(K <= n)
		auto d(F f) const
		{
			return [op = *this, f]<class B>(const Element<V, B>& x)
			{
				using L = dual_t<V>;
				if constexpr (K == n)
					return exterior::Zero<L, n + 1, B>{};
				else
				{
					exterior::Form<V, K + 1, B> result;
					for (std::size_t i = 0; i < n; ++i)
					{
						const auto e = *exterior::basis_element<L, 1, B>(i);
						const auto a = op.partial(f, x, i);
						if constexpr (K == 0 && std::same_as<std::remove_cv_t<decltype(a)>, B>)
							result += e * a;
						else if constexpr (K == 1 && std::same_as<std::remove_cv_t<decltype(a)>, Element<L, B>>)
							result += exterior::wedge(e, exterior::vector(a));
						else
							result += exterior::wedge(e, a);
					}
					return result;
				}
			};
		}
		template <std::size_t K, class F>
		auto d(F f, const Point& p) const
		{
			return evaluate(d<K>(f), p);
		}
		template <class F>
		requires(n >= 2)
		auto vorticity(F f) const
		{
			return d<1>(flat(f));
		}
		template <class F>
		requires(n == 2 || n == 3)
		auto curl(F f) const
		{
			return [op = *this, b = vorticity(f)]<class B>(const Element<V, B>& x)
			{
				auto w = b(x);
				auto mu = op.geometry(x).density;
				if (op.orientation() == Orientation::negative)
					mu = -mu;
				if constexpr (n == 2)
					return w[0] / mu;
				else
					return linalg::make_vec<B, typename C::DomainType>(w[2] / mu, -w[1] / mu, w[0] / mu);
			};
		}
		template <class F>
		requires(n == 2 || n == 3)
		auto curl(F f, const Point& p) const
		{
			return evaluate(curl(f), p);
		}

	private:
		C chart_;
		G metric_;
		T step_;
		Orientation orientation_;
		Stencil stencil_;
	};

	template <Method M = Method::forward_ad, class C>
	auto on_chart(C chart, typename C::Scalar h = typename C::Scalar{1} / 128, Orientation o = Orientation::positive,
	              Stencil s = Stencil::central)
	{
		return ChartNabla<C, M>{std::move(chart), nullptr, h, o, s};
	}
	template <Method M = Method::forward_ad, class C, class G>
	auto with_metric_field(C domain, G g, typename C::Scalar h = typename C::Scalar{1} / 128,
	                       Orientation o = Orientation::positive, Stencil s = Stencil::central)
	{
		return ChartNabla<C, M, G>{std::move(domain), std::move(g), h, o, s};
	}
} // namespace almond::math::calculus
