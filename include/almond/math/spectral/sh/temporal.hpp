#pragma once
#include "almond/math/interpolation/bspline.hpp"
#include "almond/math/spectral/sh/differential.hpp"

namespace almond::math::sh
{
	enum class TimeBasis
	{
		constant,
		cosine,
		fourier,
		chebyshev,
		spline
	};
	struct TimeMode
	{
		double value{}, rate{};
	};
	struct TimeDomain
	{
		TimeBasis basis = TimeBasis::constant;
		double origin{}, duration{1};
		size_t degree{1};
		std::span<const double> knots{};
		// Physical units for origin, time and duration. Spline knots are normalized.
		[[nodiscard]] auto weights(double time, size_t modes,
		                           interpolation::Side side = interpolation::Side::unique) const
			-> std::expected<std::vector<TimeMode>, NumericError>
		{
			if (!modes || !std::isfinite(origin) || !std::isfinite(time) || !std::isfinite(duration) || duration <= 0)
				return std::unexpected(NumericError::invalid_argument);
			if (basis == TimeBasis::constant && modes != 1)
				return std::unexpected(NumericError::invalid_argument);
			if (basis == TimeBasis::fourier && modes % 2 == 0)
				return std::unexpected(NumericError::invalid_argument);
			if (basis == TimeBasis::constant)
				return std::vector<TimeMode>{{1, 0}};
			double x = (time - origin) / duration;
			if (!std::isfinite(x))
				return std::unexpected(NumericError::out_of_range);
			std::vector<TimeMode> w(modes);
			w[0] = {1, 0};
			switch (basis)
			{
				case TimeBasis::cosine:
				case TimeBasis::fourier:
					for (size_t i = 1; i < modes; i++)
					{
						auto f = 2 * std::numbers::pi * double(basis == TimeBasis::cosine ? i : i / 2 + i % 2);
						auto a = std::remainder(x, 1.) * f;
						w[i] = basis == TimeBasis::fourier && i % 2 == 0 ?
						           TimeMode{std::sin(a), f * std::cos(a) / duration} :
						           TimeMode{std::cos(a), -f * std::sin(a) / duration};
					}
					break;
				case TimeBasis::chebyshev:
					if (x < 0 || x > 1)
						return std::unexpected(NumericError::out_of_range);
					if (modes > 1)
						w[1] = {2 * x - 1, 2 / duration};
					for (size_t i = 2; i < modes; i++)
					{
						const auto a = w[i - 1], b = w[i - 2];
						w[i] = {2 * w[1].value * a.value - b.value,
						        2 * (w[1].value * a.rate + w[1].rate * a.value) - b.rate};
					}
					break;
				case TimeBasis::spline:
					{
						using Curve = interpolation::BSpline<double, 1>;
						std::vector<Curve::Vector> unit(modes);
						for (size_t k = 0; k < modes; k++)
						{
							unit[k][0] = 1;
							auto curve = Curve::make(degree, knots, unit);
							if (!curve)
								return std::unexpected(curve.error());
							auto v = curve->evaluate(x, 0, side), d = curve->evaluate(x, 1, side);
							if (!v || !d)
								return std::unexpected(!v ? v.error() : d.error());
							w[k] = {(*v)[0], (*d)[0] / duration};
							unit[k][0] = 0;
						}
						break;
					}
				default:
					return std::unexpected(NumericError::invalid_argument);
			}
			for (auto m : w)
				if (!std::isfinite(m.value) || !std::isfinite(m.rate))
					return std::unexpected(NumericError::out_of_range);
			return w;
		}
	};

	struct SpatialSignal
	{
		size_t degree;
		std::vector<double> value, rate;
	};
	/// One spectral channel, mode-major with spatial index l(l+1)+m. Weights can be shared across channels.
	struct TemporalSignal
	{
		size_t degree;
		std::span<const double> coefficients;
		std::span<const TimeMode> modes;
		[[nodiscard]] auto valid() const -> bool
		{
			auto n = sh::size(degree);
			return n && !modes.empty() && coefficients.size() % *n == 0 && coefficients.size() / *n == modes.size();
		}
		[[nodiscard]] auto fold() const -> std::expected<SpatialSignal, NumericError>
		{
			if (!valid())
				return std::unexpected(NumericError::invalid_argument);
			auto n = *sh::size(degree);
			SpatialSignal out{degree, std::vector<double>(n), std::vector<double>(n)};
			for (size_t k = 0; k < modes.size(); ++k)
				for (size_t i = 0; i < n; ++i)
				{
					auto c = coefficients[k * n + i];
					out.value[i] += c * modes[k].value;
					out.rate[i] += c * modes[k].rate;
					if (!std::isfinite(out.value[i]) || !std::isfinite(out.rate[i]))
						return std::unexpected(NumericError::non_finite);
				}
			return out;
		}
		template <class F>
		auto evaluate(geometry::Direction<double, F> d) const -> std::expected<TimeMode, NumericError>
		{
			if (!valid())
				return std::unexpected(NumericError::invalid_argument);
			size_t n = *sh::size(degree);
			std::vector<double> y(n);
			if (auto ok = basis(degree, d, y); !ok)
				return std::unexpected(ok.error());
			TimeMode r{};
			for (size_t k = 0; k < modes.size(); ++k)
			{
				double a{};
				for (size_t i = 0; i < n; i++)
					a += coefficients[k * n + i] * y[i];
				r.value += modes[k].value * a;
				r.rate += modes[k].rate * a;
			}
			if (!std::isfinite(r.value) || !std::isfinite(r.rate))
				return std::unexpected(NumericError::non_finite);
			return r;
		}
		template <class F>
		auto jvp(geometry::Direction<double, F> d, linalg::Vec3<double, F> dd, double dt,
		         std::span<const double> dc) const -> std::expected<double, NumericError>
		{
			auto f = fold();
			if (!f)
				return std::unexpected(f.error());
			auto delta = TemporalSignal{degree, dc, modes}.fold();
			if (!delta)
				return std::unexpected(delta.error());
			for (size_t i = 0; i < f->rate.size(); i++)
				delta->value[i] += dt * f->rate[i];
			auto a = Differential<F>::make(degree, d, f->value);
			if (!a)
				return std::unexpected(a.error());
			return a->jvp(dd, delta->value);
		}
		template <class F>
		auto vjp(geometry::Direction<double, F> d, double seed, std::span<double> dc) const
			-> std::expected<std::pair<linalg::Vec3<double, F>, double>, NumericError>
		{
			if (dc.size() != coefficients.size())
				return std::unexpected(NumericError::invalid_argument);
			auto f = fold();
			if (!f)
				return std::unexpected(f.error());
			auto a = Differential<F>::make(degree, d, f->value);
			if (!a)
				return std::unexpected(a.error());
			auto dd = a->vjp(seed, f->value);
			if (!dd)
				return std::unexpected(dd.error());
			size_t n = f->value.size();
			double dt{};
			for (size_t i = 0; i < n; i++)
			{
				dt += f->value[i] * f->rate[i];
				for (size_t k = 0; k < modes.size(); k++)
					if (!std::isfinite(f->value[i] * modes[k].value))
						return std::unexpected(NumericError::out_of_range);
			}
			if (!std::isfinite(dt))
				return std::unexpected(NumericError::out_of_range);
			for (size_t i = 0; i < n; i++)
				for (size_t k = 0; k < modes.size(); k++)
					dc[k * n + i] = f->value[i] * modes[k].value;
			return std::pair{*dd, dt};
		}
	};
} // namespace almond::math::sh
