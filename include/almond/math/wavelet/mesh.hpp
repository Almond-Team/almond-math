#pragma once
#include <cmath>
#include <span>
#include <vector>

#include "almond/math/discrete/cochain.hpp"
#include "almond/math/linalg/vector_ops.hpp"

namespace almond::math::wavelet
{
	class MeshLevel
	{
		using Id = topology::Id;
		using Face = topology::Face;
		using Edge = topology::Edge;
		using Complex = topology::Complex;
		struct Split
		{
			Edge parent;
			Id midpoint;
			double half_mass;
		};
		std::vector<Split> splits_;
		std::vector<double> coarse_;
		MeshLevel() = default;
		template <class Access>
		void lift(Access value, bool inverse) const
		{
			auto predict = [&](const Split& s)
			{
				auto [a, b] = s.parent;
				return .5 * value(a) + .5 * value(b);
			};
			if (!inverse)
				for (const auto& s : splits_)
					value(s.midpoint) -= predict(s);
			for (const auto& s : splits_)
				for (auto v : s.parent)
					value(v) += (inverse ? -1. : 1.) * (s.half_mass / coarse_[v]) * value(s.midpoint);
			if (inverse)
				for (const auto& s : splits_)
					value(s.midpoint) += predict(s);
		}

	public:
		/// Old vertices retain their indices. midpoint[e] is a distinct fine index.
		/// A seam is represented by distinct vertices on the attribute complex.
		static auto make(const Complex& parent, const Complex& fine, std::span<const Id> midpoint,
		                 std::span<const double> masses) -> topology::Result<MeshLevel>
		{
			using topology::Defect;
			using topology::Issue;
			const auto n = parent.count(0), m = fine.count(0);
			if (parent.dimension() != 2 || fine.dimension() != 2 || !n || midpoint.size() != parent.count(1) || m < n ||
			    m - n != midpoint.size() || masses.size() != m || parent.count(2) > SIZE_MAX / 4 ||
			    fine.count(2) != 4 * parent.count(2))
				return std::unexpected(Defect{Issue::size});
			if (!topology::inspect(parent).valid() || !topology::inspect(fine).valid())
				return std::unexpected(Defect{Issue::invalid});
			MeshLevel level;
			std::vector<bool> used(m);
			for (auto v : masses)
				if (!std::isfinite(v) || v < 0)
					return std::unexpected(Defect{Issue::invalid});
			level.coarse_.assign(masses.begin(), masses.begin() + static_cast<std::ptrdiff_t>(n));
			for (Id e = 0; e < midpoint.size(); e++)
			{
				auto j = midpoint[e];
				if (j < n || j >= m || used[j])
					return std::unexpected(Defect{Issue::index, 1, e});
				used[j] = true;
				auto edge = parent.edge(e);
				auto half = masses[j] * .5;
				for (auto v : edge)
					level.coarse_[v] += half;
				level.splits_.push_back({edge, j, half});
			}
			for (auto v : level.coarse_)
				if (!(v > 0) || !std::isfinite(v))
					return std::unexpected(Defect{Issue::invalid});
			auto mid = [&](Id a, Id b)
			{
				return midpoint[parent.find(Edge{a, b}).value().id];
			};
			for (Id i = 0; i < parent.count(2); ++i)
			{
				auto [a, b, c] = parent.face(i);
				auto ab = mid(a, b), bc = mid(b, c), ca = mid(c, a);
				for (auto child : {Face{a, ab, ca}, Face{ab, b, bc}, Face{ca, bc, c}, Face{ab, bc, ca}})
				{
					auto incidence = fine.find(child);
					if (!incidence || incidence->sign != 1)
						return std::unexpected(Defect{Issue::inconsistent, 2, i});
				}
			}
			return level;
		}
		auto mass() const& noexcept -> std::span<const double>
		{
			return coarse_;
		}
		auto mass() const&& = delete;
		auto detail_count() const noexcept
		{
			return splits_.size();
		}
		template <class T>
		requires(std::same_as<T, double> || std::same_as<T, discrete::Vec>)
		auto transform(std::span<T> field, bool inverse = false) const -> std::expected<void, NumericError>
		{
			if (field.size() != coarse_.size() + splits_.size())
				return std::unexpected(NumericError::invalid_argument);
			auto finite = [&]
			{
				for (const auto& v : field)
				{
					if constexpr (std::same_as<T, double>)
					{
						if (!std::isfinite(v))
							return false;
					}
					else if (!almond::math::detail::finite(v))
						return false;
				}
				return true;
			};
			if (!finite())
				return std::unexpected(NumericError::non_finite);
			if constexpr (std::same_as<T, double>)
				lift(
					[&](Id v) -> double&
					{
						return field[v];
					},
					inverse);
			else
				for (unsigned k = 0; k < 3; ++k)
					lift(
						[&](Id v) -> double&
						{
							return field[v][k];
						},
						inverse);
			if (!finite())
				return std::unexpected(NumericError::out_of_range);
			return {};
		}
	};
} // namespace almond::math::wavelet
