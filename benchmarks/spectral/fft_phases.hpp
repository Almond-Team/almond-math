#pragma once
#include <numbers>
#include <stdexcept>

#include "almond/math/spectral/fft/chebyshev.hpp"
#include "almond/math/spectral/fft/dft.hpp"
#include "almond/math/spectral/fft/product.hpp"
#include "control.hpp"
namespace fft_controls
{
	using namespace almond::math;
	using namespace almond::math::spectral;
	using namespace almond::math::polynomial;
	using C = numbers::Complex<double>;
	enum class Kind
	{
		c2c,
		r2c,
		c2r,
		i,
		ii,
		iii,
		roots,
		lobatto,
		fit_roots,
		fit_lobatto,
		linear,
		cyclic,
		correlation
	};
	inline constexpr std::array names{"c2c",     "r2c",       "c2r",         "dct1",   "dct2",   "dct3",       "roots",
	                                  "lobatto", "fit-roots", "fit-lobatto", "linear", "cyclic", "correlation"};
	inline auto sample(double x)
	{
		return 1. / (1. + 4 * x * x);
	}
	struct Prepared
	{
		std::optional<Plan<double>> fft;
		std::optional<CosinePlan<double>> dct;
		std::optional<ProductPlan<double>> product;
		std::pmr::vector<C> work;
		explicit Prepared(std::pmr::memory_resource& memory) : work(&memory) {}
	};
	struct Fixture
	{
		Kind kind;
		std::size_t n;
		Nodes nodes;
		std::vector<double> x, theta, y;
		std::vector<C> a, b, z;
		Fixture(Kind k, std::size_t size)
			: kind(k), n(size), nodes(k == Kind::lobatto || k == Kind::fit_lobatto ? Nodes::lobatto : Nodes::roots),
			  x(n), theta(n), y(n), a(n), b(n), z(k == Kind::linear || k == Kind::correlation ? 2 * n - 1 : n)
		{
			for (std::size_t j = 0; j < n; j++)
			{
				double t = double(j);
				theta[j] = std::numbers::pi * (nodes == Nodes::roots ? (t + .5) / double(n) : t / double(n - 1));
				x[j] = sample(std::cos(theta[j]));
				a[j] = {std::sin(.23 * t), std::cos(.701 * t)};
				b[j] = {std::cos(.51 * t), std::sin(.33 * t)};
			}
			if (k == Kind::c2r)
			{
				a.front().imaginary = 0;
				if (n % 2 == 0)
					a[n / 2].imaginary = 0;
				for (auto i = n / 2 + 1; i < n; i++)
					a[i] = numbers::conjugate(a[n - i]);
			}
			if (k == Kind::r2c)
				for (std::size_t j = 0; j < n; j++)
					a[j] = C{x[j]};
		}
		auto fitting() const
		{
			return kind == Kind::fit_roots || kind == Kind::fit_lobatto;
		}
		auto prepare(std::pmr::memory_resource& memory) const
		{
			Prepared p{memory};
			if (kind <= Kind::c2r)
			{
				auto type = kind == Kind::c2c ? Transform::c2c : kind == Kind::r2c ? Transform::r2c : Transform::c2r;

				p.fft.emplace(Plan<double>::make(n, {type, kind == Kind::c2r ? Direction::inverse : Direction::forward},
				                                 SIZE_MAX, memory)
				                  .value());
				p.work.resize(p.fft->scratch_size());
			}
			else if (kind <= Kind::lobatto)
			{
				auto type = kind == Kind::i || kind == Kind::lobatto ? Cosine::type_i :
				            kind == Kind::iii                        ? Cosine::type_iii :
				                                                       Cosine::type_ii;
				p.dct.emplace(CosinePlan<double>::make(n, type, memory).value());
				p.work.resize(p.dct->scratch_size());
			}
			else if (!fitting())
			{
				p.product.emplace(ProductPlan<double>::make(
									  n, n, kind == Kind::correlation ? Product::correlation : Product::convolution,
									  kind == Kind::cyclic ? n : 0, Normalization::backward, memory)
				                      .value());
				p.work.resize(p.product->scratch_size());
			}
			return p;
		}
		void fit(bool fast, std::pmr::memory_resource& memory)
		{
			const FitOptions opts{nodes, n - 1, 2 * n, {}};
			const auto result = fast ? fit_chebyshev(sample, {-1, 1}, opts, DctCoefficients{memory}) :
			                           fit_chebyshev(sample, {-1, 1}, opts);
			if (!result || result->evaluations != 2 * n - 1 || result->stop != FitStop::fixed_degree)
				throw std::runtime_error("fit");
			std::ranges::copy(result->series->coefficients, y.begin());
		}
		void direct()
		{
			if (kind <= Kind::c2r)
			{
				dft<double>(a, z, kind == Kind::c2r ? Direction::inverse : Direction::forward).value();
				if (kind == Kind::c2r)
					for (std::size_t j = 0; j < n; j++)
						y[j] = z[j].real;
			}
			else if (kind <= Kind::iii)
			{
				for (std::size_t k = 0; k < n; k++)
				{
					double sum = 0;
					for (std::size_t j = 0; j < n; j++)
					{
						const auto weight =
							(kind == Kind::i && (j == 0 || j == n - 1)) || (kind == Kind::iii && j == 0) ? 1. : 2.;
						const auto t = kind == Kind::i  ? double(j * k) / double(n - 1) :
						               kind == Kind::ii ? (double(j) + .5) * double(k) / double(n) :
						                                  double(j) * (double(k) + .5) / double(n);
						sum += weight * x[j] * std::cos(std::numbers::pi * t);
					}
					y[k] = sum;
				}
			}
			else if (kind <= Kind::lobatto)
				DirectCoefficients{}.operator()<double>(nodes, x, theta, y).value();
			else if (fitting())
				fit(false, *std::pmr::get_default_resource());
			else
			{
				std::ranges::fill(z, C{});
				for (std::size_t i = 0; i < n; i++)
					for (std::size_t j = 0; j < n; j++)
					{
						auto k = kind == Kind::correlation ? j + n - 1 - i : kind == Kind::cyclic ? (i + j) % n : i + j;
						z[k] = z[k] + (kind == Kind::correlation ? numbers::conjugate(a[i]) : a[i]) * b[j];
					}
			}
		}
		void run(Prepared& p)
		{
			if (p.fft)
			{
				const auto bins = n / 2 + 1;
				if (kind == Kind::c2c)
					p.fft->execute(a, z, p.work).value();
				if (kind == Kind::r2c)
					p.fft
						->execute(*TensorView<const double, 1>::make(std::span<const double>{x}, {n}, {1}),
						          *TensorView<C, 1>::make(std::span{z}, {bins}, {1}), p.work)
						.value();
				if (kind == Kind::c2r)
					p.fft
						->execute(*TensorView<const C, 1>::make(std::span<const C>{a}, {bins}, {1}),
						          *TensorView<double, 1>::make(std::span{y}, {n}, {1}), p.work)
						.value();
			}
			else if (p.dct)
			{
				p.dct->execute(x, y, p.work).value();
				if (kind == Kind::roots || kind == Kind::lobatto)
				{
					for (double& v : y)
						v /= double(kind == Kind::roots ? n : n - 1);
					y.front() /= 2;
					if (kind == Kind::lobatto)
						y.back() /= 2;
				}
			}
			else if (p.product)
				p.product->execute(a, b, z, p.work).value();
			else
				fit(true, *p.work.get_allocator().resource());
		}
		auto check(Prepared& p)
		{
			direct();
			const auto gold = z;
			const auto expected = y;
			std::ranges::fill(z, C{NAN, NAN});
			std::ranges::fill(y, double(NAN));
			run(p);
			double worst = 0;
			const bool complex = kind < Kind::c2r || kind >= Kind::linear;
			for (std::size_t k = 0; k < (kind == Kind::r2c ? n / 2 + 1 : complex ? z.size() : n); k++)
			{
				const double error = complex ?
				                         std::hypot(z[k].real - gold[k].real, z[k].imaginary - gold[k].imaginary) :
				                         std::abs(y[k] - expected[k]);
				if (!std::isfinite(error))
					return std::numeric_limits<double>::infinity();
				worst = std::max(worst, error);
			}
			return worst;
		}
	};
} // namespace fft_controls
