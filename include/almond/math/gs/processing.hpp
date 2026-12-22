#pragma once

#include "almond/math/fields/gaussian_field.hpp"
#include "almond/math/geometry/simplex.hpp"
#include "almond/math/gs/appearance.hpp"
#include "almond/math/probability/gaussian_products.hpp"

namespace almond::math::gs
{
	enum class NormalOrientation
	{
		ambiguous_sign,
		reference,
		outward,
		interpolated
	};

	template <typename T, typename F>
	struct NormalEstimate
	{
		geometry::Normal<T, F> normal;
		NormalOrientation orientation;
	};

	/// The hint selects a hemisphere. A perpendicular hint does not determine the sign.
	template <typename T, typename F>
	[[nodiscard]] auto shortest_axis_normal(const Geometry<T, F>& g,
	                                        std::type_identity_t<std::optional<geometry::Direction<T, F>>> hint = {},
	                                        T relative_gap = T{64} * std::numeric_limits<T>::epsilon())
		-> std::expected<NormalEstimate<T, F>, NumericError>
	{
		if (!(relative_gap >= 0 && relative_gap < 1))
			return std::unexpected(NumericError::invalid_argument);
		auto axes = linalg::principal_axes(g.factor);
		if (!axes)
			return std::unexpected(axes.error());
		if (axes->lengths[1] - axes->lengths[2] <= relative_gap * axes->lengths[1])
			return std::unexpected(NumericError::degenerate);
		auto n = linalg::column(axes->orientation, 2);
		auto orientation = NormalOrientation::ambiguous_sign;
		if (hint)
		{
			const auto dir = linalg::try_normalize(hint->coordinates());
			if (!dir)
				return std::unexpected(dir.error());
			const T alignment = linalg::dot(*dir, n);
			if (std::abs(alignment) > T{16} * std::numeric_limits<T>::epsilon())
			{
				if (alignment < 0)
					n = scale(n, T{-1});
				orientation = NormalOrientation::reference;
			}
		}
		return NormalEstimate<T, F>{geometry::Normal<T, F>{n}, orientation};
	}

	template <typename T, typename F>
	[[nodiscard]] auto field_normal(const fields::GaussianSample<VectorSpace<3, F>, T>& sample, T minimum_norm = T{})
		-> std::expected<NormalEstimate<T, F>, NumericError>
	{
		if (!(minimum_norm >= 0) || !std::isfinite(minimum_norm))
			return std::unexpected(NumericError::invalid_argument);
		auto normalized = linalg::try_normalize(sample.gradient);
		if (!normalized)
			return std::unexpected(normalized.error());
		if (linalg::length(sample.gradient) <= minimum_norm)
			return std::unexpected(NumericError::zero_length);
		return NormalEstimate<T, F>{geometry::Normal<T, F>{scale(*normalized, T{-1})}, NormalOrientation::outward};
	}

	template <typename T, typename F>
	[[nodiscard]] auto transfer_normal(const std::array<geometry::Normal<T, F>, 3>& normals,
	                                   const std::array<T, 3>& barycentric)
		-> std::expected<NormalEstimate<T, F>, NumericError>
	{
		linalg::Vec3<T, F> blend{};
		T sum{};
		const T tol = 64 * std::numeric_limits<T>::epsilon();
		for (std::size_t i = 0; i < 3; i++)
		{
			const T w = barycentric[i];
			if (!std::isfinite(w) || w < -tol || w > 1 + tol)
				return std::unexpected(NumericError::invalid_argument);
			sum += w;
			blend = blend + scale(normals[i].coordinates(), w);
		}
		if (std::abs(sum - 1) > tol)
			return std::unexpected(NumericError::invalid_argument);
		const auto unit = linalg::try_normalize(blend);
		if (!unit)
			return std::unexpected(unit.error());
		return NormalEstimate<T, F>{geometry::Normal<T, F>{*unit}, NormalOrientation::interpolated};
	}

	template <typename T, typename F>
	[[nodiscard]] auto transfer_normal(const geometry::Simplex<2, T, F>& triangle, geometry::Point<T, F> point,
	                                   const std::array<geometry::Normal<T, F>, 3>& normals)
		-> std::expected<NormalEstimate<T, F>, NumericError>
	{
		auto weights = triangle.barycentric(point);
		if (!weights)
			return std::unexpected(weights.error());
		return transfer_normal(normals, *weights);
	}

	enum class EmptyNeighbours
	{
		preserve_center,
		reject
	};
	enum class DarkChannels
	{
		mask,
		regularize
	};

	template <typename T, typename F = void>
	struct LightSample
	{
		geometry::Point<T, F> position;
		std::array<T, 3> signal{}, guide{};
	};

	/// Spatial sigma is measured in scene units. Range sigma is measured in the client's guide space.
	template <typename T, typename F>
	[[nodiscard]] auto bilateral(const LightSample<T, F>& center,
	                             std::type_identity_t<std::span<const LightSample<T, F>>> neighbours, T spatial_sigma,
	                             T range_sigma, EmptyNeighbours empty) -> std::expected<std::array<T, 3>, NumericError>
	{
		if (!(spatial_sigma > 0 && range_sigma > 0) || !std::isfinite(spatial_sigma) || !std::isfinite(range_sigma))
			return std::unexpected(NumericError::invalid_argument);
		auto valid = [](const LightSample<T, F>& p)
		{
			constexpr auto finite = [](T v)
			{
				return std::isfinite(v);
			};
			return detail::finite(p.position.coordinates()) && std::ranges::all_of(p.signal, finite) &&
			       std::ranges::all_of(p.guide, finite);
		};
		if (!valid(center))
			return std::unexpected(NumericError::non_finite);
		T total{};
		std::array<T, 3> value{};
		for (const auto& item : neighbours)
		{
			if (!valid(item))
				return std::unexpected(NumericError::non_finite);
			const T spacing = linalg::length((item.position - center.position).coordinates()) / spatial_sigma;
			T radius_sq = spacing * spacing;
			for (std::size_t i = 0; i < 3; i++)
			{
				const T d = (item.guide[i] - center.guide[i]) / range_sigma;
				radius_sq += d * d;
			}
			const T w = std::exp(-radius_sq / 2);
			if (w == 0)
				continue;
			total += w;
			for (std::size_t i = 0; i < 3; i++)
				value[i] = std::lerp(value[i], item.signal[i], w / total);
		}
		if (total != 0)
			return value;
		if (empty == EmptyNeighbours::preserve_center)
			return center.signal;
		return std::unexpected(NumericError::zero_weight);
	}

	template <typename T>
	struct Albedo
	{
		std::array<T, 3> rgb{};
		std::array<bool, 3> dark{};
	};

	template <typename T>
	[[nodiscard]] auto estimate_albedo(const std::array<T, 3>& radiance, const std::array<T, 3>& illumination,
	                                   T threshold, DarkChannels policy) -> std::expected<Albedo<T>, NumericError>
	{
		if (!std::isfinite(threshold) || threshold < 0 || (policy == DarkChannels::regularize && threshold == 0))
			return std::unexpected(NumericError::invalid_argument);
		Albedo<T> result{};
		for (std::size_t i = 0; i < 3; i++)
		{
			if (!std::isfinite(radiance[i]) || !std::isfinite(illumination[i]))
				return std::unexpected(NumericError::non_finite);
			if (illumination[i] < 0 || radiance[i] < 0)
				return std::unexpected(NumericError::invalid_argument);
			result.dark[i] = illumination[i] <= threshold;
			if (result.dark[i] && policy == DarkChannels::mask)
				continue;
			result.rgb[i] = radiance[i] / std::max(threshold, illumination[i]);
			if (!std::isfinite(result.rgb[i]))
				return std::unexpected(NumericError::out_of_range);
		}
		return result;
	}

	template <typename T>
	[[nodiscard]] auto relight(const Albedo<T>& albedo, const std::array<T, 3>& illumination)
		-> std::expected<std::array<T, 3>, NumericError>
	{
		std::array<T, 3> rgb{};
		for (std::size_t i = 0; i < 3; i++)
		{
			if (illumination[i] < 0)
				return std::unexpected(NumericError::invalid_argument);
			rgb[i] = albedo.rgb[i] * illumination[i];
			if (!std::isfinite(rgb[i]))
				return std::unexpected(NumericError::non_finite);
		}
		return rgb;
	}

	/// Apply diffuse reflectance to an arbitrary linear illumination field. SH coefficients can be signed.
	template <typename T>
	[[nodiscard]] auto relight_sh(const Albedo<T>& albedo, const SHCoefficients<T>& illumination, unsigned degree)
		-> std::expected<SHCoefficients<T>, NumericError>
	{
		if (degree > 3)
			return std::unexpected(NumericError::invalid_argument);
		SHCoefficients<T> result{};
		for (std::size_t i = 0; i < (degree + 1) * (degree + 1); ++i)
			for (std::size_t c = 0; c < 3; c++)
			{
				result[i][c] = albedo.rgb[c] * illumination[i][c];
				if (!std::isfinite(result[i][c]))
					return std::unexpected(NumericError::non_finite);
			}
		return result;
	}

	template <typename T>
	[[nodiscard]] auto optical_thickness(T alpha) -> std::expected<T, NumericError>
	{
		if (!(alpha >= 0 && alpha <= 1))
			return std::unexpected(NumericError::invalid_argument);
		return alpha == 1 ? std::numeric_limits<T>::infinity() : -std::log1p(-alpha);
	}

	template <typename T>
	[[nodiscard]] auto opacity_from_thickness(T tau) -> std::expected<T, NumericError>
	{
		if (!(tau >= 0))
			return std::unexpected(NumericError::invalid_argument);
		return -std::expm1(-tau);
	}

	enum class ClusterWeight
	{
		mass,
		uniform,
		opacity,
		integrated_opacity
	};

	template <typename T, typename F = void>
	struct ClusterMember
	{
		probability::GaussianKernel<VectorSpace<3, F>, T> kernel;
		T mass{}, alpha{};
		std::array<T, 3> rgb{};
	};

	template <typename T, typename F = void>
	struct Cluster
	{
		ClusterMember<T, F> merged;
		T moment_weight{}, thickness{};
		[[nodiscard]] auto geometry_value() const -> Geometry<T, F>
		{
			return {geometry::Point<T, F>{merged.kernel.mean()}, merged.kernel.factor()};
		}
	};

	/// Moment weights select the approximation. Physical mass and coincident optical thickness are separate sums.
	template <typename T, typename F = void>
	[[nodiscard]] auto merge_cluster(std::span<const ClusterMember<T, F>> members, ClusterWeight policy)
		-> std::expected<Cluster<T, F>, NumericError>
	{
		using V = VectorSpace<3, F>;
		using Moment = probability::GaussianMoment<V, T>;
		Moment moment{};
		T mass{}, tau{};
		std::array<T, 3> rgb{};
		for (const auto& part : members)
		{
			if (part.kernel.rank() != 3)
				return std::unexpected(NumericError::singular);
			if (!(part.mass >= 0) || !std::isfinite(part.mass))
				return std::unexpected(NumericError::invalid_argument);
			const auto depth = optical_thickness(part.alpha);
			if (!depth)
				return std::unexpected(depth.error());
			tau += *depth;
			mass += part.mass;
			if (!std::isfinite(mass))
				return std::unexpected(NumericError::out_of_range);
			T w{};
			switch (policy)
			{
				case ClusterWeight::mass:
					w = part.mass;
					break;
				case ClusterWeight::uniform:
					w = 1;
					break;
				case ClusterWeight::opacity:
					w = part.alpha;
					break;
				case ClusterWeight::integrated_opacity:
					{
						const auto volume = part.kernel.integral();
						if (!volume)
							return std::unexpected(volume.error());
						w = part.alpha * *volume;
						break;
					}
				default:
					return std::unexpected(NumericError::invalid_argument);
			}
			if (w == 0)
				continue;
			const std::array pair{moment, Moment{w, part.kernel.mean(), part.kernel.covariance()}};
			auto sum = probability::merge_moments<V, T>(pair);
			if (!sum)
				return std::unexpected(sum.error());
			moment = *sum;
			for (std::size_t c = 0; c < 3; ++c)
			{
				if (!std::isfinite(part.rgb[c]))
					return std::unexpected(NumericError::non_finite);
				rgb[c] = std::lerp(rgb[c], part.rgb[c], w / moment.mass);
			}
		}
		if (moment.mass == 0)
			return std::unexpected(NumericError::zero_weight);
		auto kernel = probability::GaussianKernel<V, T>::from_covariance(moment.mean, moment.covariance, 3);
		if (!kernel)
			return std::unexpected(kernel.error());
		return Cluster<T, F>{{*kernel, mass, *opacity_from_thickness(tau), rgb}, moment.mass, tau};
	}

	template <typename T>
	struct LodError
	{
		T max_bhattacharyya{}, max_hellinger{}, max_field_error{}, rms_field_error{};
	};

	/// Compare normalized laws, then compare the mass-weighted density field at the supplied probes.
	template <typename T, typename F>
	[[nodiscard]] auto lod_error(const Cluster<T, F>& cluster,
	                             std::type_identity_t<std::span<const ClusterMember<T, F>>> members,
	                             std::type_identity_t<std::span<const geometry::Point<T, F>>> probes)
		-> std::expected<LodError<T>, NumericError>
	{
		if (probes.empty() || members.empty())
			return std::unexpected(NumericError::invalid_argument);
		LodError<T> out{};
		for (const auto& member : members)
		{
			auto d = probability::gaussian_distance(member.kernel, cluster.merged.kernel);
			if (!d)
				return std::unexpected(d.error());
			out.max_bhattacharyya = std::max(out.max_bhattacharyya, d->bhattacharyya);
			out.max_hellinger = std::max(out.max_hellinger, d->hellinger);
		}
		auto density = [](const ClusterMember<T, F>& item, geometry::Point<T, F> p) -> std::expected<T, NumericError>
		{
			if (!std::isfinite(item.mass) || item.mass < 0)
				return std::unexpected(NumericError::invalid_argument);
			const auto value = item.kernel.evaluate(p.coordinates());
			if (!value)
				return std::unexpected(value.error());
			const auto norm = item.kernel.log_integral();
			if (!norm)
				return std::unexpected(norm.error());
			if (item.mass == 0)
				return T{};
			return std::exp(std::log(item.mass) + value->log_value - *norm);
		};
		for (const auto& p : probes)
		{
			const auto approx = density(cluster.merged, p);
			if (!approx)
				return std::unexpected(approx.error());
			T sum{};
			for (const auto& part : members)
			{
				const auto exact = density(part, p);
				if (!exact)
					return std::unexpected(exact.error());
				sum += *exact;
			}
			const T error = std::abs(sum - *approx);
			if (!std::isfinite(error))
				return std::unexpected(NumericError::out_of_range);
			out.max_field_error = std::max(out.max_field_error, error);
			out.rms_field_error = std::hypot(out.rms_field_error, error);
		}
		out.rms_field_error /= std::sqrt(static_cast<T>(probes.size()));
		return out;
	}
} // namespace almond::math::gs
