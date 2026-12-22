#pragma once

#include "almond/math/gs/surfel.hpp"

namespace almond::math::gs
{
	template <typename T, typename F = void>
	struct SurfelVariation
	{
		linalg::Vec3<T, F> center{}, a{}, b{}, origin{}, direction{};
	};
	template <typename T, typename F = void>
	struct HitVariation
	{
		T u{}, v{}, parameter{}, depth{}, weight{};
		linalg::Vec3<T, F> normal{};
	};

	/// Implicit differentiation of [a b -d](u,v,t)^T = origin - center on the interior hit branch.
	template <typename T, typename F = void>
	class SurfelAD
	{
	public:
		using Input = SurfelVariation<T, F>;
		using Output = HitVariation<T, F>;
		[[nodiscard]] static auto prepare(const Surfel<T, F>& disk, const ParametricRay<T, F>& ray,
		                                  SurfaceSide side = SurfaceSide::both,
		                                  geometry::Handedness hand = geometry::Handedness::left)
			-> std::expected<SurfelAD, NumericError>
		{
			const auto sample = intersect_surfel(disk, ray, side, hand);
			if (!sample)
				return std::unexpected(sample.error());
			if (sample->status != SurfaceStatus::hit || *sample->parameter == ray.minimum ||
			    *sample->parameter == ray.maximum)
				return std::unexpected(NumericError::branch_cut);
			SurfelAD result{};
			result.a_ = disk.a.coordinates();
			result.b_ = disk.b.coordinates();
			result.d_ = ray.direction.coordinates();
			result.n_ = sample->normal.coordinates();
			result.area_ = linalg::length(linalg::cross(result.a_, result.b_));
			if (!(result.area_ > 0) || !std::isfinite(result.area_))
				return std::unexpected(NumericError::out_of_range);
			Matrix m{};
			linalg::set_column(m, 0, result.a_);
			linalg::set_column(m, 1, result.b_);
			linalg::set_column(m, 2, -result.d_);
			auto inv = linalg::try_inverse(m);
			if (!inv)
				return std::unexpected(inv.error());
			result.solve_ = *inv;
			result.u_ = sample->u;
			result.v_ = sample->v;
			result.t_ = *sample->parameter;
			result.sign_ = hand == geometry::Handedness::left ? T{1} : T{-1};
			result.weight_ = sample->weight;
			return result;
		}

		[[nodiscard]] auto jvp(const Input& v) const -> std::expected<Output, NumericError>
		{
			const auto delta =
				linalg::apply(solve_, v.origin - v.center - scale(v.a, u_) - scale(v.b, v_) + scale(v.direction, t_));
			const T dz = sign_ * (v.origin[2] + t_ * v.direction[2] + d_[2] * delta[2]);
			const T dw = -weight_ * (u_ * delta[0] + v_ * delta[1]);
			const auto dn = normal_map(linalg::cross(v.a, b_) + linalg::cross(a_, v.b));
			if (!detail::finite(delta) || !std::isfinite(dz) || !std::isfinite(dw) || !detail::finite(dn))
				return std::unexpected(NumericError::out_of_range);
			return Output{delta[0], delta[1], delta[2], dz, dw, dn};
		}

		[[nodiscard]] auto vjp(const Output& s) const -> std::expected<Input, NumericError>
		{
			const T gz = s.depth * sign_;
			const auto g = linalg::make_vec<T, F>(s.u - weight_ * u_ * s.weight, s.v - weight_ * v_ * s.weight,
			                                      s.parameter + d_[2] * gz);
			const auto r = linalg::apply(linalg::transpose(solve_), g);
			const auto w = normal_map(s.normal);
			Input out{};
			out.center = -r;
			out.a = linalg::cross(b_, w) - scale(r, u_);
			out.b = linalg::cross(w, a_) - scale(r, v_);
			out.origin = r;
			out.origin[2] += gz;
			out.direction = scale(out.origin, t_);
			if (!detail::finite(out.center) || !detail::finite(out.a) || !detail::finite(out.b) ||
			    !detail::finite(out.origin) || !detail::finite(out.direction))
				return std::unexpected(NumericError::out_of_range);
			return out;
		}

	private:
		SurfelAD() = default;
		using Matrix = typename Geometry<T, F>::Factor;
		[[nodiscard]] auto normal_map(const linalg::Vec3<T, F>& v) const
		{
			return (v - scale(n_, linalg::dot(v, n_))) / area_;
		}
		Matrix solve_{};
		linalg::Vec3<T, F> a_{}, b_{}, d_{}, n_{};
		T area_{}, u_{}, v_{}, t_{}, sign_{}, weight_{};
	};
} // namespace almond::math::gs
