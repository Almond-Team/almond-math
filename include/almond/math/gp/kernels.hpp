#pragma once
#include <numbers>
#include <numeric>

#include "almond/math/spectral/sh/basis.hpp"
#include "almond/math/spectral/surface.hpp"
namespace almond::math::gp
{
	using Vector = std::vector<double>;
	using Input = std::span<const double>;
	template <class T>
	using Result = std::expected<T, NumericError>;
	enum class Kind
	{
		constant,
		white,
		linear,
		rbf,
		periodic,
		rational_quadratic,
		matern12,
		matern32,
		matern52
	};
	struct Value
	{
		double covariance{}, variance_gradient{}, length_gradient{}, shape_gradient{};
	};
	struct Kernel
	{
		Kind kind;
		double variance = 1, length = 1, shape = 1;
		auto operator()(Input x, Input y) const -> Result<Value>
		{
			if (!std::isfinite(variance + length + shape) || variance < 0 || length <= 0 || shape <= 0 ||
			    kind > Kind::matern52 || x.empty() || x.size() != y.size())
				return std::unexpected(NumericError::invalid_argument);
			double q = 0, dot = 0, s = 0, ds = 0;
			for (std::size_t i = 0; i < x.size(); i++)
			{
				if (!std::isfinite(x[i]) || !std::isfinite(y[i]))
					return std::unexpected(NumericError::non_finite);
				double d = (x[i] - y[i]) / length;
				q += d * d;
				dot += x[i] * y[i];
				if (kind == Kind::periodic)
				{
					auto t = std::numbers::pi * (x[i] - y[i]) / shape;
					s += std::sin(t) * std::sin(t);
					ds += t * std::sin(2 * t);
				}
			}
			double v = 1, dl = 0, da = 0;
			switch (kind)
			{
				case Kind::constant:
					break;
				case Kind::white:
					v = std::ranges::equal(x, y) ? 1. : 0.;
					break;
				case Kind::linear:
					v = dot;
					break;
				case Kind::rbf:
					v = std::exp(-.5 * q);
					dl = q * v / length;
					break;
				case Kind::periodic:
					v = std::exp(-2 * s / (length * length));
					dl = 4 * s * v / (length * length * length);
					da = 2 * ds * v / (length * length * shape);
					break;
				case Kind::rational_quadratic:
					{
						auto h = .5 * q / shape;
						v = std::exp(-shape * std::log1p(h));
						dl = q * v / ((1 + h) * length);
						da = v * (h / (1 + h) - std::log1p(h));
						break;
					}
				case Kind::matern12:
					{
						auto r = std::sqrt(q);
						v = std::exp(-r);
						dl = r * v / length;
						break;
					}
				case Kind::matern32:
					{
						auto r = std::sqrt(3 * q);
						v = (1 + r) * std::exp(-r);
						dl = r * r * std::exp(-r) / length;
						break;
					}
				case Kind::matern52:
					{
						auto r = std::sqrt(5 * q);
						v = (1 + r + r * r / 3) * std::exp(-r);
						dl = r * r * (1 + r) * std::exp(-r) / (3 * length);
						break;
					}
			}
			if (!std::isfinite(v) || !std::isfinite(variance * v) || !std::isfinite(variance * dl) ||
			    !std::isfinite(variance * da))
				return std::unexpected(NumericError::out_of_range);
			return Value{variance * v, v, variance * dl, variance * da};
		}
	};
	template <class L, class R, bool Product>
	struct Combination
	{
		L left;
		R right;
		auto operator()(Input x, Input y) const -> Result<Value>
		{
			auto a = left(x, y), b = right(x, y);
			if (!a || !b)
				return std::unexpected(!a ? a.error() : b.error());
			auto diff = [&](double u, double v)
			{
				return Product ? u * b->covariance + v * a->covariance : u + v;
			};
			auto value = Product ? a->covariance * b->covariance : a->covariance + b->covariance;
			if (!std::isfinite(value))
				return std::unexpected(NumericError::out_of_range);
			return Value{value, diff(a->variance_gradient, b->variance_gradient),
			             diff(a->length_gradient, b->length_gradient), diff(a->shape_gradient, b->shape_gradient)};
		}
	};
	template <class L, class R>
	auto sum(L x, R y)
	{
		return Combination<L, R, false>{x, y};
	}
	template <class L, class R>
	auto product(L x, R y)
	{
		return Combination<L, R, true>{x, y};
	}
	/// Rows of B times the square roots of the spectral weights.
	class Features
	{
		Vector rows_;
		std::size_t cols_;
		std::uint64_t revision_;
		Features(Vector data, std::size_t n, std::uint64_t revision)
			: rows_(std::move(data)), cols_(n), revision_(revision)
		{}

	public:
		static auto make(Vector basis, Input weights, std::uint64_t version) -> Result<Features>
		{
			if (weights.empty() || basis.empty() || basis.size() % weights.size())
				return std::unexpected(NumericError::invalid_argument);
			for (double v : weights)
				if (!(v >= 0 && std::isfinite(v)))
					return std::unexpected(NumericError::invalid_argument);
			for (std::size_t j = 0; j < basis.size(); j++)
			{
				basis[j] *= std::sqrt(weights[j % weights.size()]);
				if (!std::isfinite(basis[j]))
					return std::unexpected(NumericError::non_finite);
			}
			return Features{std::move(basis), weights.size(), version};
		}
		static auto spherical(std::span<const geometry::Direction<double>> points, Input bands, std::uint64_t version)
			-> Result<Features>
		{
			if (bands.empty())
				return std::unexpected(NumericError::zero_length);
			auto n = sh::size(bands.size() - 1);
			if (!n || points.empty() || *n > Vector{}.max_size() / points.size())
				return std::unexpected(NumericError::out_of_range);
			Vector data(*n * points.size()), weights;
			for (std::size_t j = 0; j < bands.size(); j++)
				weights.insert(weights.end(), 2 * j + 1, bands[j]);
			for (std::size_t i = 0; i < points.size(); i++)
			{
				auto status = sh::basis(bands.size() - 1, points[i], std::span(data).subspan(i * (*n), *n));
				if (!status)
					return std::unexpected(status.error());
			}
			return make(std::move(data), weights, version);
		}
		static auto surface(const linalg::sparse::Spectrum& s, surface_spectrum::Band band, Input cluster_weights,
		                    std::uint64_t version) -> Result<Features>
		{
			if (!band.count || s.mass.rows() > Vector{}.max_size() / band.count)
				return std::unexpected(NumericError::out_of_range);
			std::size_t index = 0;
			auto filter = surface_spectrum::Filter::make(s, band,
			                                             [&](double)
			                                             {
															 return index < cluster_weights.size() ?
															            cluster_weights[index++] :
															            NAN;
														 });
			if (!filter || index != cluster_weights.size())
				return std::unexpected(NumericError::invalid_argument);
			Vector data(s.mass.rows() * band.count);
			for (std::size_t i = 0; i < s.mass.rows(); i++)
				for (std::size_t j = 0; j < band.count; j++)
					data[i * band.count + j] = s.modes[j][i];
			return make(std::move(data), filter->weights(), version);
		}
		auto size() const noexcept
		{
			return rows_.size() / cols_;
		}
		[[nodiscard]] auto revision() const noexcept -> std::uint64_t
		{
			return revision_;
		}
		auto modes() const noexcept
		{
			return cols_;
		}
		auto row(std::size_t i) const& -> Input
		{
			return i < size() ? Input(rows_).subspan(i * cols_, cols_) : Input{};
		}
		auto row(std::size_t) const&& = delete;
		auto covariance(std::size_t i, std::size_t j) const -> Result<double>
		{
			if (i >= size() || j >= size())
				return std::unexpected(NumericError::out_of_range);
			auto value = std::inner_product(row(i).begin(), row(i).end(), row(j).begin(), 0.);
			if (!std::isfinite(value))
				return std::unexpected(NumericError::out_of_range);
			return value;
		}
		auto synthesize(Input z, std::uint64_t version) const -> Result<Vector>
		{
			if (version != revision_ || z.size() != cols_)
				return std::unexpected(NumericError::invalid_argument);
			Vector out(size());
			for (std::size_t i = 0; i < size(); i++)
			{
				out[i] = std::inner_product(z.begin(), z.end(), row(i).begin(), 0.);
				if (!std::isfinite(out[i]))
					return std::unexpected(NumericError::non_finite);
			}
			return out;
		}
	};
} // namespace almond::math::gp
