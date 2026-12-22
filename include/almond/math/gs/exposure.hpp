#pragma once
#include "almond/math/calculus/quadrature/gauss.hpp"
#include "almond/math/geometry/camera.hpp"
#include "almond/math/gs/composition.hpp"
#include "almond/math/gs/conic.hpp"
#include "almond/math/gs/geometry.hpp"

namespace almond::math::gs
{
	template <class T>
	struct Exposure
	{
		struct Node
		{
			T seconds, weight;
		};
		std::array<Node, 5> samples{};
		size_t count{};
		[[nodiscard]] auto nodes() const
		{
			return std::span(samples).first(count);
		}
	};
	template <class T>
	struct Shutter
	{
		T start{}, duration{}, readout{};
		bool reverse{};
		unsigned order{3};
		auto row(size_t index, size_t height) const -> std::expected<Exposure<T>, NumericError>
		{
			if (index >= height || !(duration >= 0 && readout >= 0) || !std::isfinite(start + duration + readout) ||
			    !std::isfinite(start))
				return std::unexpected(NumericError::invalid_argument);
			T offset = height > 1 ? readout * (T(reverse ? height - index - 1 : index) / T(height - 1)) : 0;
			T middle = start + offset + duration / 2;
			Exposure<T> result{};
			auto add = [&](auto rule)
			{
				for (auto [x, w] : rule)
					result.samples[result.count++] = {middle + x * (duration / 2), w / 2};
			};
			using namespace calculus::quadrature;
			if (!duration || order == 1)
				result.samples[result.count++] = {middle, 1};
			else if (order == 2)
				add(rule2<T>);
			else if (order == 3)
				add(rule3<T>);
			else if (order == 5)
				add(rule5<T>);
			else
				return std::unexpected(NumericError::invalid_argument);
			for (auto n : result.nodes())
				if (!std::isfinite(n.seconds))
					return std::unexpected(NumericError::out_of_range);
			return result;
		}
	};
	template <class T>
	struct ExposedPixel
	{
		std::array<T, 3> color{};
		T transmittance{};
	};
	template <class T, class Sample>
	auto expose(const Shutter<T>& shutter, size_t row, size_t height, Sample&& sample)
		-> std::expected<ExposedPixel<T>, NumericError>
	{
		auto nodes = shutter.row(row, height);
		if (!nodes)
			return std::unexpected(nodes.error());
		ExposedPixel<T> out;
		for (auto [time, w] : nodes->nodes())
		{
			std::expected<Composition<T>, NumericError> c = sample(time);
			if (!c)
				return std::unexpected(c.error());
			if (!(c->transmittance >= 0 && c->transmittance <= 1))
				return std::unexpected(NumericError::invalid_argument);
			out.transmittance += c->transmittance * w;
			for (size_t i = 0; i < 3; i++)
			{
				out.color[i] += c->color[i] * w;
				if (!std::isfinite(out.color[i]))
					return std::unexpected(NumericError::non_finite);
			}
		}
		return out;
	}
	template <class T, class World = void, class Camera = World>
	struct CameraMotion
	{
		T seconds;
		geometry::Rigid<T, World, Camera> pose;
		geometry::CameraIntrinsics<T> calibration;
		linalg::Vec3<T, Camera> angular{}, translation_rate{};
		std::array<T, 4> calibration_rate{}; // fx fy cx cy per second
	};
	template <class T>
	struct ScreenMotion
	{
		std::array<T, 2> pixel{}, velocity{};
		ScreenCovariance<T> covariance{}, rate{};
	};
	/// +Z forward. Angular rate left-multiplies the world-to-camera rotation.
	template <class T, class W, class C>
	auto screen_motion(const CameraMotion<T, W, C>& camera, const Geometry<T, W>& object,
	                   geometry::Velocity<T, W> velocity, const typename Geometry<T, W>::Factor& factor_rate = {})
		-> std::expected<ScreenMotion<T>, NumericError>
	{
		const auto& k = camera.calibration;
		if (!std::isfinite(camera.seconds) || !(k.fx > 0 && k.fy > 0 && k.width > 0 && k.height > 0))
			return std::unexpected(NumericError::invalid_argument);
		auto rotate = [&](auto v)
		{
			return linalg::rotate(camera.pose.rotation, v);
		};
		auto r = rotate(object.center.coordinates());
		auto p = r + camera.pose.translation.coordinates();
		auto v = rotate(velocity.coordinates()) + linalg::cross(camera.angular, r) + camera.translation_rate;
		if (!detail::finite(p) || !detail::finite(v) || !(p[2] > 0))
			return std::unexpected(NumericError::out_of_range);
		T sy = k.vertical == geometry::ScreenY::up ? 1 : -1;
		T half = k.centers == geometry::PixelCenters::integer ? T(.5) : T(0);
		std::array<T, 2> a{k.fx / p[2], sy * k.fy / p[2]}, b{k.cx + half, k.cy + half}, da{}, u{}, du{};
		ScreenMotion<T> result{};
		for (size_t i = 0; i < 2; ++i)
		{
			u[i] = p[i] / p[2];
			du[i] = (v[i] - u[i] * v[2]) / p[2];
			da[i] = ((i ? sy : 1) * camera.calibration_rate[i] - a[i] * v[2]) / p[2];
			result.pixel[i] = a[i] * p[i] + b[i];
			result.velocity[i] = da[i] * p[i] + a[i] * v[i] + camera.calibration_rate[2 + i];
			if (!std::isfinite(result.pixel[i]) || !std::isfinite(result.velocity[i]))
				return std::unexpected(NumericError::non_finite);
		}
		for (size_t j = 0; j < 3; j++)
		{
			linalg::Vec3<T, W> col{}, dcol{};
			for (size_t i = 0; i < 3; i++)
			{
				col[i] = object.factor(i, j);
				dcol[i] = factor_rate(i, j);
			}
			auto c = rotate(col), dc = rotate(dcol) + linalg::cross(camera.angular, c);
			std::array<T, 2> q{}, dq{};
			for (size_t i = 0; i < 2; ++i)
			{
				T base = c[i] - u[i] * c[2];
				q[i] = a[i] * base;
				dq[i] = da[i] * base + a[i] * (dc[i] - du[i] * c[2] - u[i] * dc[2]);
			}
			auto& s = result.covariance;
			auto& ds = result.rate;
			s.xx += q[0] * q[0];
			s.xy += q[0] * q[1];
			s.yy += q[1] * q[1];
			ds.xx += 2 * q[0] * dq[0];
			ds.xy += q[0] * dq[1] + q[1] * dq[0];
			ds.yy += 2 * q[1] * dq[1];
			for (auto x : {s.xx, s.xy, s.yy, ds.xx, ds.xy, ds.yy})
				if (!std::isfinite(x))
					return std::unexpected(NumericError::out_of_range);
		}
		return result;
	}
} // namespace almond::math::gs
