#pragma once
#include <numbers>

#include "almond/math/graphics/color.hpp"
#include "almond/math/gs/geometry.hpp"
#include "almond/math/gs/views.hpp"
#include "almond/math/linalg/spectral.hpp"
#include "almond/math/spectral/sh/basis.hpp"

namespace almond::math::gs
{
	enum class Transfer
	{
		linear,
		graphdeco,
		lichtfeld,
		sigmoid_6dgs,
		saturate
	};
	enum class Reflection
	{
		reject,
		nearest_rotation,
		preserve
	};
	enum class AppearanceTransport
	{
		rotation,
		polar,
		lichtfeld
	};

	/// Map from the independent appearance frame into the observation frame.
	template <typename T, typename Frame = void>
	struct AppearanceFrame
	{
		using Space = VectorSpace<3, Frame>;
		linalg::LinearMap<Space, Space, T> axes = linalg::identity<Space, T>();
		bool solid_harmonics{};
	};

	template <typename T, typename Frame>
	[[nodiscard]] auto appearance_frame(const linalg::LinearMap<VectorSpace<3, Frame>, VectorSpace<3, Frame>, T>& map,
	                                    AppearanceTransport mode, Reflection reflection = Reflection::reject,
	                                    linalg::SpectralProvider<T> provider = {})
		-> std::expected<AppearanceFrame<T, Frame>, NumericError>
	{
		if (!almond::math::detail::finite(map))
			return std::unexpected(NumericError::non_finite);
		const bool reflected = linalg::determinant(map) < 0;
		if (reflected && reflection == Reflection::reject)
			return std::unexpected(NumericError::wrong_component);
		if (mode == AppearanceTransport::polar)
		{
			const auto svd = linalg::svd(provider, map);
			if (!svd)
				return std::unexpected(svd.error());
			if (reflection == Reflection::nearest_rotation)
			{
				auto r = svd->nearest_rotation();
				if (!r)
					return std::unexpected(r.error());
				return AppearanceFrame<T, Frame>{*r, false};
			}
			auto polar = svd->right_polar(linalg::PolarPolicy::require_full_rank);
			if (!polar)
				return std::unexpected(polar.error());
			return AppearanceFrame<T, Frame>{polar->isometry, false};
		}
		if (reflected && reflection != Reflection::preserve)
			return std::unexpected(NumericError::wrong_component);
		if (mode == AppearanceTransport::lichtfeld)
		{
			auto normalized = map;
			for (std::size_t j = 0; j < 3; j++)
			{
				auto axis = linalg::try_normalize(linalg::column(map, j));
				if (!axis)
					return std::unexpected(axis.error());
				linalg::set_column(normalized, j, *axis);
			}
			return AppearanceFrame<T, Frame>{normalized, true};
		}
		if (mode != AppearanceTransport::rotation)
			return std::unexpected(NumericError::invalid_argument);
		const auto gram = linalg::compose(linalg::transpose(map), map);
		for (std::size_t i = 0; i < 3; i++)
			for (std::size_t j = 0; j < 3; j++)
				if (!(std::abs(gram(i, j) - static_cast<T>(i == j)) <= T{64} * std::numeric_limits<T>::epsilon()))
					return std::unexpected(NumericError::invalid_argument);
		return AppearanceFrame<T, Frame>{map, false};
	}

	template <typename T>
	[[nodiscard]] auto color_response(std::array<T, 3> value, Transfer transfer,
	                                  graphics::ColorEncoding encoding = graphics::ColorEncoding::linear_rgb)
		-> std::expected<std::array<T, 3>, NumericError>
	{
		for (T& v : value)
		{
			if (!std::isfinite(v))
				return std::unexpected(NumericError::non_finite);
			switch (transfer)
			{
				case Transfer::linear:
					break;
				case Transfer::graphdeco:
				case Transfer::lichtfeld:
					v = std::max(T{}, v + T{.5});
					break;
				case Transfer::sigmoid_6dgs:
					v = sigmoid(v);
					break;
				case Transfer::saturate:
					v = std::clamp(v, T{}, T{1});
					break;
				default:
					return std::unexpected(NumericError::invalid_argument);
			}
		}
		if (encoding == graphics::ColorEncoding::srgb)
		{
			auto srgb = graphics::Srgb<T>::make(linalg::make_vec(value[0], value[1], value[2]));
			if (!srgb)
				return std::unexpected(srgb.error());
			const auto linear = graphics::to_linear(*srgb).channels();
			return std::array<T, 3>{linear[0], linear[1], linear[2]};
		}
		if (encoding != graphics::ColorEncoding::linear_rgb)
			return std::unexpected(NumericError::invalid_argument);
		return value;
	}

	template <typename T, typename Frame>
	[[nodiscard]] auto surface_color(std::type_identity_t<std::array<T, 3>> front,
	                                 std::type_identity_t<std::array<T, 3>> back, geometry::Normal<T, Frame> normal,
	                                 geometry::Direction<T, Frame> view, ViewSign sign = ViewSign::camera_to_anchor,
	                                 graphics::ColorEncoding encoding = graphics::ColorEncoding::linear_rgb)
		-> std::expected<std::array<T, 3>, NumericError>
	{
		auto n = linalg::try_normalize(normal.coordinates());
		auto d = linalg::try_normalize(view.coordinates());
		if (!n || !d)
			return std::unexpected(!n ? n.error() : d.error());
		const T cosine = linalg::dot(*n, *d) * (sign == ViewSign::camera_to_anchor ? 1 : -1);
		return color_response(cosine <= 0 ? front : back, Transfer::linear, encoding);
	}

	namespace appearance_detail
	{
		/// Homogeneous extension of the existing orthonormal basis. The zero vector contributes DC only.
		template <typename T, typename Frame>
		[[nodiscard]] auto basis(const AppearanceFrame<T, Frame>& frame, double x, double y, double z)
			-> std::array<double, 16>
		{
			const auto& m = frame.axes;
			auto project = [&](std::size_t j)
			{
				return x * m(0, j) + y * m(1, j) + z * m(2, j);
			};
			const double a = project(0), b = project(1), c = project(2);
			if (!frame.solid_harmonics)
				return sh::basis_detail::polynomial(a, b, c);
			const double r = std::hypot(a, b, c);
			const double inv = r > 0 ? 1 / r : 0;
			auto values = sh::basis_detail::polynomial(a * inv, b * inv, c * inv);
			for (std::size_t i = 1; i < 16; ++i)
				values[i] *= i < 4 ? r : i < 9 ? r * r : r * r * r;
			return values;
		}
	} // namespace appearance_detail

	template <typename T>
	using SHCoefficients = std::array<std::array<T, 3>, 16>;

	/// Active modes only. The direction is measured before any view-dependent centre shift.
	template <typename T, typename Frame>
	[[nodiscard]] auto evaluate_sh(std::type_identity_t<std::span<const std::array<T, 3>>> coefficients,
	                               unsigned active_degree, geometry::Direction<T, Frame> direction,
	                               Transfer transfer = Transfer::linear, AppearanceFrame<T, Frame> frame = {},
	                               ViewSign sign = ViewSign::camera_to_anchor,
	                               graphics::ColorEncoding encoding = graphics::ColorEncoding::linear_rgb)
		-> std::expected<std::array<T, 3>, NumericError>
	{
		const auto count = (active_degree + 1) * (active_degree + 1);
		if (active_degree > 3 || coefficients.size() < count)
			return std::unexpected(NumericError::invalid_argument);
		const auto unit = linalg::try_normalize(direction.coordinates());
		if (!unit)
			return std::unexpected(unit.error());
		const double s = sign == ViewSign::camera_to_anchor ? 1 : -1;
		const auto basis = appearance_detail::basis(frame, s * (*unit)[0], s * (*unit)[1], s * (*unit)[2]);
		std::array<T, 3> result{};
		for (std::size_t i = 0; i < count; ++i)
			for (std::size_t j = 0; j < 3; ++j)
				result[j] += coefficients[i][j] * static_cast<T>(basis[i]);
		return color_response(result, transfer, encoding);
	}

	template <typename T, typename Frame, typename Stored>
	[[nodiscard]] auto evaluate_sh(const HarmonicRow<Stored>& row, geometry::Direction<T, Frame> direction,
	                               Transfer transfer = Transfer::linear, AppearanceFrame<T, Frame> frame = {},
	                               ViewSign sign = ViewSign::camera_to_anchor,
	                               graphics::ColorEncoding encoding = graphics::ColorEncoding::linear_rgb)
		-> std::expected<std::array<T, 3>, NumericError>
	{
		if (!row.valid())
			return std::unexpected(NumericError::invalid_argument);
		SHCoefficients<T> coefficients{};
		for (std::size_t i = 0; i < (row.active_degree + 1) * (row.active_degree + 1); ++i)
		{
			const auto value = row.read(i);
			if (!value)
				return std::unexpected(value.error());
			for (std::size_t c = 0; c < 3; c++)
				coefficients[i][c] = static_cast<T>((*value)[c]);
		}
		return evaluate_sh(coefficients, row.active_degree, direction, transfer, frame, sign, encoding);
	}

	/// Project the transformed field before applying the output transfer function.
	/// Products of two degree-three polynomials are integrated exactly by 4 x 8 quadrature.
	template <typename T, typename Frame>
	[[nodiscard]] auto bake_sh(std::type_identity_t<std::span<const std::array<T, 3>>> coefficients,
	                           unsigned active_degree, const AppearanceFrame<T, Frame>& frame)
		-> std::expected<SHCoefficients<T>, NumericError>
	{
		const auto n = (active_degree + 1) * (active_degree + 1);
		if (active_degree > 3 || coefficients.size() < n)
			return std::unexpected(NumericError::invalid_argument);
		constexpr std::array nodes{-.861136311594052575, -.339981043584856265, .339981043584856265,
		                           .861136311594052575};
		constexpr std::array weights{.347854845137453857, .652145154862546143, .652145154862546143,
		                             .347854845137453857};
		SHCoefficients<double> accum{};
		for (std::size_t j = 0; j < 4; ++j)
			for (int k = 0; k < 8; ++k)
			{
				const double z = nodes[j], r = std::sqrt(1 - z * z), phi = k * std::numbers::pi / 4;
				const double x = r * std::cos(phi), y = r * std::sin(phi);
				const auto basis = appearance_detail::basis(frame, x, y, z);
				const auto target = sh::basis_detail::polynomial(x, y, z);
				std::array<double, 3> rgb{};
				for (std::size_t i = 0; i < n; ++i)
					for (std::size_t c = 0; c < 3; ++c)
						rgb[c] += coefficients[i][c] * basis[i];
				for (std::size_t i = 0; i < n; ++i)
					for (std::size_t c = 0; c < 3; ++c)
						accum[i][c] += weights[j] * (std::numbers::pi / 4) * rgb[c] * target[i];
			}
		SHCoefficients<T> result{};
		for (std::size_t i = 0; i < n; ++i)
			for (std::size_t c = 0; c < 3; ++c)
			{
				result[i][c] = static_cast<T>(accum[i][c]);
				if (!std::isfinite(result[i][c]))
					return std::unexpected(NumericError::non_finite);
			}
		return result;
	}

	/// Six channels. Directional chroma is approximated by the DC chromaticity.
	template <typename T>
	struct CompactSH1
	{
		std::array<T, 3> dc_ycocg{}, l1_y{};
	};

	template <typename T>
	[[nodiscard]] auto compact_sh1(const SHCoefficients<T>& rgb) -> CompactSH1<T>
	{
		const auto y = [](const auto& c)
		{
			return (c[0] + 2 * c[1] + c[2]) / 4;
		};
		const auto& dc = rgb[0];
		return {{y(dc), (dc[0] - dc[2]) / 2, (2 * dc[1] - dc[0] - dc[2]) / 4}, {y(rgb[1]), y(rgb[2]), y(rgb[3])}};
	}

	template <typename T, typename Frame>
	[[nodiscard]] auto evaluate_compact(const CompactSH1<T>& c, geometry::Direction<T, Frame> direction)
		-> std::expected<std::array<T, 3>, NumericError>
	{
		const auto unit = linalg::try_normalize(direction.coordinates());
		if (!unit)
			return std::unexpected(unit.error());
		const auto basis = sh::basis_detail::polynomial<double>((*unit)[0], (*unit)[1], (*unit)[2]);
		const auto& dc = c.dc_ycocg;
		T y = dc[0] * static_cast<T>(basis[0]);
		for (std::size_t i = 0; i < 3; ++i)
			y += c.l1_y[i] * static_cast<T>(basis[i + 1]);
		const T gain = dc[0] == 0 ? static_cast<T>(basis[0]) : y / dc[0];
		const T co = gain * dc[1], cg = gain * dc[2];
		return color_response(std::array<T, 3>{y - cg + co, y + cg, y - cg - co}, Transfer::linear);
	}
} // namespace almond::math::gs
