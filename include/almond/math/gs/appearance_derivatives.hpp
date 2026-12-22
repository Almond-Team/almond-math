#pragma once

#include "almond/math/gs/appearance.hpp"
#include "almond/math/gs/composition.hpp"
#include "almond/math/numbers/extension.hpp"

namespace almond::math::gs
{
	template <class T, class F = void>
	struct AppearanceVariation
	{
		SHCoefficients<T> coefficients{};
		linalg::Vec3<T, F> direction{};
	};

	/// Fixed frame, sign, transfer and active bands. The input direction is
	/// normalized before changing frames. Inactive channels are never read.
	template <class T, class F = void>
	class AppearanceAD
	{
		using Color = std::array<T, 3>;
		using D = numbers::Dual<double>;
		using Vector = linalg::Vec3<T, F>;

		static auto directional_basis(const AppearanceFrame<T, F>& frame, const Vector& unit, const Vector& tangent)
			-> std::array<D, 16>
		{
			std::array<D, 3> v{};
			for (unsigned j = 0; j < 3; ++j)
				for (unsigned i = 0; i < 3; ++i)
					v[j] = v[j] + D{unit[i], tangent[i]} * double(frame.axes(i, j));
			if (!frame.solid_harmonics)
				return sh::basis_detail::polynomial(v[0], v[1], v[2]);

			// The homogeneous extension has only the l=1 differential at zero.
			double r = std::hypot(v[0].real, v[1].real, v[2].real);
			if (r == 0)
			{
				auto modes = sh::basis_detail::polynomial(v[0], v[1], v[2]);
				for (std::size_t k = 4; k < modes.size(); ++k)
					modes[k] = {};
				return modes;
			}
			double dr{};
			for (auto x : v)
				dr += (x.real / r) * x.imaginary;
			for (auto& x : v)
				x = D{x.real / r, (x.imaginary - dr * (x.real / r)) / r};
			auto modes = sh::basis_detail::polynomial(v[0], v[1], v[2]);
			const D radius{r, dr};
			for (std::size_t k = 1; k < modes.size(); ++k)
				modes[k] = modes[k] * (k < 4 ? radius : k < 9 ? radius * radius : radius * radius * radius);
			return modes;
		}

	public:
		using Input = AppearanceVariation<T, F>;
		[[nodiscard]] static auto prepare(const SHCoefficients<T>& coefficients, unsigned degree,
		                                  geometry::Direction<T, F> direction, Transfer transfer = Transfer::linear,
		                                  AppearanceFrame<T, F> frame = {}, ViewSign sign = ViewSign::camera_to_anchor,
		                                  graphics::ColorEncoding encoding = graphics::ColorEncoding::linear_rgb)
			-> std::expected<AppearanceAD, NumericError>
		{
			auto raw = evaluate_sh(coefficients, degree, direction, Transfer::linear, frame, sign);
			if (!raw)
				return std::unexpected(raw.error());
			auto response = color_response(*raw, transfer);
			if (!response)
				return std::unexpected(response.error());
			auto color = color_response(*raw, transfer, encoding);
			if (!color)
				return std::unexpected(color.error());
			const auto& d = direction.coordinates();
			const auto norm = std::hypot(d[0], d[1], d[2]);
			const T sense = sign == ViewSign::camera_to_anchor ? T{1} : T{-1};
			const auto unit = scale(d, sense / norm);
			if (!std::isfinite(norm) || !detail::finite(unit))
				return std::unexpected(NumericError::out_of_range);

			AppearanceAD op;
			op.value_ = *color;
			op.count_ = (degree + 1) * (degree + 1);
			for (unsigned j = 0; j < 3; ++j)
			{
				const T x = (*raw)[j], y = (*response)[j];
				T g = 1;
				switch (transfer)
				{
					case Transfer::linear:
						break;
					case Transfer::graphdeco:
					case Transfer::lichtfeld:
						if (x == T{-.5})
							return std::unexpected(NumericError::branch_cut);
						g = x > T{-.5} ? T{1} : T{};
						break;
					case Transfer::sigmoid_6dgs:
						g = y * (1 - y);
						break;
					case Transfer::saturate:
						if (x == 0 || x == 1)
							return std::unexpected(NumericError::branch_cut);
						g = x > 0 && x < 1 ? T{1} : T{};
						break;
				}
				if (encoding == graphics::ColorEncoding::srgb)
				{
					if (y == T(.04045))
						return std::unexpected(NumericError::branch_cut);
					g *= y < T(.04045) ? T(1 / 12.92) : T(2.4 / 1.055) * std::pow((y + T(.055)) / T(1.055), T(1.4));
				}
				op.gain_[j] = g;
			}
			for (unsigned axis = 0; axis < 3; ++axis)
			{
				Vector tangent{};
				tangent[axis] = 1;
				tangent = scale(tangent - scale(unit, unit[axis]), sense / norm);
				const auto basis = directional_basis(frame, unit, tangent);
				for (unsigned k = 0; k < op.count_; ++k)
				{
					op.basis_[k] = T(basis[k].real);
					for (unsigned j = 0; j < 3; ++j)
						op.direction_[j][axis] += coefficients[k][j] * T(basis[k].imaginary);
				}
			}
			for (auto& v : op.direction_)
				if (!detail::finite(v))
					return std::unexpected(NumericError::out_of_range);
			return op;
		}
		[[nodiscard]] auto value() const -> Color
		{
			return value_;
		}
		[[nodiscard]] auto jvp(const Input& delta) const -> std::expected<Color, NumericError>
		{
			Color out{};
			for (unsigned j = 0; j < 3; ++j)
			{
				out[j] = linalg::dot(direction_[j], delta.direction);
				for (unsigned k = 0; k < count_; ++k)
					out[j] += basis_[k] * delta.coefficients[k][j];
				out[j] *= gain_[j];
				if (!std::isfinite(out[j]))
					return std::unexpected(NumericError::non_finite);
			}
			return out;
		}
		[[nodiscard]] auto vjp(const Color& seed) const -> std::expected<Input, NumericError>
		{
			Input out{};
			for (unsigned j = 0; j < 3; ++j)
			{
				T g = seed[j] * gain_[j];
				out.direction = out.direction + scale(direction_[j], g);
				for (unsigned k = 0; k < count_; ++k)
				{
					out.coefficients[k][j] = g * basis_[k];
					if (!std::isfinite(out.coefficients[k][j]))
						return std::unexpected(NumericError::non_finite);
				}
			}
			if (!detail::finite(out.direction))
				return std::unexpected(NumericError::non_finite);
			return out;
		}

	private:
		unsigned count_{};
		Color value_{}, gain_{};
		std::array<T, 16> basis_{};
		std::array<Vector, 3> direction_{};
	};

	template <class T>
	struct CompositionVariation
	{
		std::array<T, 3> color{};
		T transmittance{}, accumulated_depth{}, accumulated_weight{};
		[[nodiscard]] auto expected_depth(const Composition<T>& primal) const -> std::expected<T, NumericError>
		{
			const auto mean = primal.expected_depth();
			if (!mean)
				return std::unexpected(NumericError::zero_weight);
			const auto result = (accumulated_depth - *mean * accumulated_weight) / primal.accumulated_weight;
			if (!std::isfinite(result))
				return std::unexpected(NumericError::non_finite);
			return result;
		}
	};

	/// One ordered step. Compose JVPs front-to-back and VJPs in reverse.
	/// No derivative is assigned to sorting or to median selection.
	template <class T>
	class CompositionAD
	{
	public:
		using Output = CompositionVariation<T>;
		struct Input
		{
			Output previous{};
			std::array<T, 3> rgb{};
			T alpha{}, camera_z{};
		};
		[[nodiscard]] static auto prepare(Composition<T> previous, std::array<T, 3> rgb, T alpha, T camera_z,
		                                  CompositionPolicy<T> policy = {})
			-> std::expected<CompositionAD, NumericError>
		{
			CompositionAD op;
			op.transmission_ = previous.transmittance;
			if (!(op.transmission_ >= 0 && op.transmission_ <= 1))
				return std::unexpected(NumericError::invalid_argument);
			auto submitted = accumulate(previous, rgb, alpha, camera_z, policy);
			if (!submitted)
				return std::unexpected(submitted.error());
			if (alpha == 0 || alpha == policy.minimum_alpha || alpha == policy.maximum_alpha ||
			    op.transmission_ == policy.stop_transmittance)
				return std::unexpected(NumericError::branch_cut);
			op.value_ = previous;
			op.active_ = *submitted;
			op.clipped_ = alpha > policy.maximum_alpha;
			op.rgb_ = rgb;
			op.alpha_ = std::min(alpha, policy.maximum_alpha);
			op.z_ = camera_z;
			return op;
		}
		[[nodiscard]] auto value() const -> const Composition<T>&
		{
			return value_;
		}
		[[nodiscard]] auto jvp(const Input& delta) const -> std::expected<Output, NumericError>
		{
			auto out = delta.previous;
			if (active_)
			{
				T w = transmission_ * alpha_;
				T dw = alpha_ * out.transmittance + (clipped_ ? T{} : transmission_ * delta.alpha);
				for (unsigned j = 0; j < 3; ++j)
					out.color[j] += dw * rgb_[j] + w * delta.rgb[j];
				out.transmittance -= dw;
				out.accumulated_depth += dw * z_ + w * delta.camera_z;
				out.accumulated_weight += dw;
			}
			if (!finite(out))
				return std::unexpected(NumericError::non_finite);
			return out;
		}
		[[nodiscard]] auto vjp(const Output& seed) const -> std::expected<Input, NumericError>
		{
			Input out{seed};
			if (active_)
			{
				T w = transmission_ * alpha_;
				T dw = seed.accumulated_weight - seed.transmittance + z_ * seed.accumulated_depth;
				for (unsigned j = 0; j < 3; ++j)
				{
					dw += rgb_[j] * seed.color[j];
					out.rgb[j] = w * seed.color[j];
				}
				out.previous.transmittance += dw * alpha_;
				out.camera_z = w * seed.accumulated_depth;
				if (!clipped_)
					out.alpha = transmission_ * dw;
			}
			if (!finite(out.previous) || !std::isfinite(out.alpha) || !std::isfinite(out.camera_z))
				return std::unexpected(NumericError::non_finite);
			return out;
		}

	private:
		static auto finite(const Output& value) -> bool
		{
			return std::isfinite(value.color[0]) && std::isfinite(value.color[1]) && std::isfinite(value.color[2]) &&
			       std::isfinite(value.transmittance) && std::isfinite(value.accumulated_depth) &&
			       std::isfinite(value.accumulated_weight);
		}
		Composition<T> value_{};
		std::array<T, 3> rgb_{};
		T transmission_{}, alpha_{}, z_{};
		bool active_{}, clipped_{};
	};
} // namespace almond::math::gs
