#pragma once
#include "almond/math/geometry/spatial_queries.hpp"
#include "almond/math/geometry/tangents.hpp"
#include "almond/math/sampling/surface.hpp"

namespace almond::math::sampling
{
	template <class Frame, fields::Site S, class T>
	requires geometry::tangents::MeshSite<S>
	[[nodiscard]] auto surface_values(const SurfacePoint<Frame>& hit,
	                                  const geometry::AttributeView<S, T>& attributes) noexcept
		-> std::expected<std::array<std::remove_const_t<T>, 3>, ViewError>
	{
		constexpr bool vertex = S == fields::Site::vertex;
		if (hit.face >= hit.corner_order.count / 3)
			return std::unexpected(ViewError::invalid_index);
		std::array<std::remove_const_t<T>, 3> values;
		for (std::size_t i = 0; i < 3; ++i)
		{
			const auto value = attributes.read({vertex ? hit.vertices[i] : 3 * hit.face + i},
			                                   vertex ? hit.vertex_order : hit.corner_order);
			if (!value)
				return std::unexpected(value.error());
			values[i] = *value;
		}
		return values;
	}

	template <class Frame, fields::Site S, class T>
	requires geometry::tangents::MeshSite<S>
	[[nodiscard]] auto interpolate(const SurfacePoint<Frame>& hit,
	                               const geometry::AttributeView<S, T>& attributes) noexcept
		-> std::expected<std::remove_const_t<T>, ViewError>
	{
		const auto values = surface_values(hit, attributes);
		if (!values)
			return std::unexpected(values.error());
		const auto& w = hit.location.barycentric;
		if constexpr (std::floating_point<std::remove_const_t<T>>)
			return static_cast<std::remove_const_t<T>>(geometry::P1<2>::interpolate(*values, w));
		else
		{
			using C = typename T::coefficient_type;
			return scale((*values)[0], static_cast<C>(w[0])) + scale((*values)[1], static_cast<C>(w[1])) +
			       scale((*values)[2], static_cast<C>(w[2]));
		}
	}

	/// Reconstruct the handed frame on a single side of the UV seam. Signs are discrete.
	template <class Frame, fields::Site S>
	requires geometry::tangents::MeshSite<S>
	[[nodiscard]] auto surface_frame(
		const SurfacePoint<Frame>& hit, const geometry::AttributeView<S, const geometry::Normal<float, Frame>>& normals,
		const geometry::AttributeView<fields::Site::corner, const geometry::CompactTangent<Frame>>& tangents) noexcept
		-> std::expected<geometry::TangentFrame<float, Frame>, NumericError>
	{
		const auto ns = surface_values(hit, normals);
		const auto ts = surface_values(hit, tangents);
		if (!ns || !ts)
			return std::unexpected(NumericError::invalid_argument);
		linalg::Vec3<float, Frame> n{}, t{};
		for (std::size_t i = 0; i < 3; ++i)
		{
			if ((*ts)[i].sign != (*ts)[0].sign)
				return std::unexpected(NumericError::invalid_argument);
			const auto w = static_cast<float>(hit.location.barycentric[i]);
			n = n + scale((*ns)[i].coordinates(), w);
			t = t + scale((*ts)[i].tangent.coordinates(), w);
		}
		return geometry::tangent_frame(
			geometry::Affine<float, Frame, Frame>{linalg::identity<VectorSpace<3, Frame>, float>(), {}},
			geometry::Normal<float, Frame>{n}, geometry::Direction<float, Frame>{t}, (*ts)[0].sign);
	}
} // namespace almond::math::sampling
