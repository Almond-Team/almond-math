#pragma once

#include "almond/math/discrete/surface.hpp"
#include "almond/math/geometry/attribute_view.hpp"
#include "almond/math/probability/categorical.hpp"
#include "almond/math/sampling/simplex.hpp"

namespace almond::math::sampling
{
	template <class Frame>
	struct SurfacePoint
	{
		std::size_t face;
		topology::Face vertices;
		SimplexPoint<2, Frame> location;
		geometry::AttributeOrder vertex_order, corner_order;
	};

	/// The topology and Metric contain the active triangles only. MeshView retains source order and holes.
	template <class Frame = void>
	class SurfaceTable
	{
	public:
		using Draw = geometric_detail::Draw<SurfacePoint<Frame>, probability::Measure::area>;

		template <class T, class I>
		[[nodiscard]] static auto make(const topology::Complex& active, const discrete::Metric& metric,
		                               const geometry::MeshView<T, Frame, I>& source, discrete::Revisions revision,
		                               std::pmr::memory_resource& memory = *std::pmr::get_default_resource())
			-> std::expected<SurfaceTable, NumericError>
		{
			if (metric.topology != active.revision() || revision.topology != metric.topology ||
			    revision.metric != metric.version || active.dimension() != 2 ||
			    active.count(0) != source.vertex_count() || active.count(2) != metric.faces.size())
				return std::unexpected(NumericError::invalid_argument);
			std::pmr::vector<double> areas{&memory};
			std::pmr::vector<std::size_t> ids{&memory};
			std::pmr::vector<unsigned char> used(metric.faces.size(), 0, &memory);
			areas.reserve(metric.faces.size());
			ids.reserve(metric.faces.size());
			double total = 0;
			for (std::size_t i = 0; i < source.face_count(); ++i)
			{
				const auto indices = source.face_indices(i);
				if (!indices)
					return std::unexpected(NumericError::out_of_range);
				const auto xyz = positions(source, i);
				for (const auto& p : xyz)
					if (!detail::finite(p.coordinates()))
						return std::unexpected(NumericError::non_finite);
				const auto ab = (xyz[1] - xyz[0]).coordinates(), ac = (xyz[2] - xyz[0]).coordinates();
				const double area = .5 * linalg::length(linalg::cross(ab, ac));
				if (!std::isfinite(area))
					return std::unexpected(NumericError::out_of_range);
				if (area == 0)
					continue;
				const auto face = active.find(*indices);
				if (!face || used[face->id])
					return std::unexpected(NumericError::invalid_argument);
				used[face->id] = 1;
				const auto reference = metric.faces[face->id].area;
				if (!(reference > 0 && std::isfinite(reference)) ||
				    std::abs(reference - area) >
				        64 * std::sqrt(std::numeric_limits<double>::epsilon()) * std::max(area, reference))
					return std::unexpected(NumericError::invalid_argument);
				areas.push_back(reference);
				ids.push_back(i);
				total += reference;
			}
			if (areas.empty())
				return std::unexpected(NumericError::zero_weight);
			if (areas.size() != metric.faces.size())
				return std::unexpected(NumericError::invalid_argument);
			if (!std::isfinite(total) || !std::isfinite(1 / total))
				return std::unexpected(NumericError::out_of_range);
			auto cdf = probability::CategoricalCdf::make(areas, memory);
			if (!cdf)
				return std::unexpected(cdf.error());
			return SurfaceTable{std::move(*cdf),     std::move(ids),        revision,
			                    source.face_count(), source.vertex_count(), total};
		}
		[[nodiscard]] auto area() const noexcept -> double
		{
			return total_;
		}
		[[nodiscard]] auto source_faces() const& noexcept -> std::span<const std::size_t>
		{
			return ids_;
		}
		auto source_faces() const&& -> std::span<const std::size_t> = delete;
		[[nodiscard]] auto thresholds() const& noexcept -> std::span<const double>
		{
			return cdf_.thresholds();
		}
		auto thresholds() const&& -> std::span<const double> = delete;

		template <class T, class I>
		[[nodiscard]] auto sample(const geometry::MeshView<T, Frame, I>& source, discrete::Revisions revision,
		                          double choice, double u, double v) const noexcept -> Draw
		{
			if (revision != revision_ || source.face_count() != faces_ || source.vertex_count() != vertices_)
				return std::unexpected(NumericError::invalid_argument);
			const auto selected = cdf_.select(choice);
			if (!selected)
				return std::unexpected(selected.error());
			const auto w = triangle_weights(u, v);
			if (!w)
				return std::unexpected(w.error());
			const auto i = ids_[*selected];
			const auto indices = source.face_indices(i);
			if (!indices)
				return std::unexpected(NumericError::out_of_range);
			const auto p = geometry::affine_combination(positions(source, i), *w);
			if (!p)
				return std::unexpected(p.error());
			return geometric_detail::result<probability::Measure::area>(
				{revision.topology, revision.metric},
				SurfacePoint<Frame>{
					i, *indices, {*p, *w}, {vertices_, revision.attributes}, {3 * faces_, revision.attributes}},
				1 / total_);
		}

	private:
		template <class T, class I>
		static auto positions(const geometry::MeshView<T, Frame, I>& source, std::size_t i) noexcept
		{
			const auto points = source.vertices(i);
			std::array<geometry::Point<double, Frame>, 3> result;
			for (std::size_t j = 0; j < 3; ++j)
			{
				const auto& p = points[j].coordinates();
				result[j] = geometry::Point<double, Frame>{
					linalg::make_vec<double, Frame>(double(p[0]), double(p[1]), double(p[2]))};
			}
			return result;
		}
		SurfaceTable(probability::CategoricalCdf cdf, std::pmr::vector<std::size_t> ids, discrete::Revisions revision,
		             std::size_t faces, std::size_t vertices, double area)
			: cdf_(std::move(cdf)), ids_(std::move(ids)), revision_(revision), faces_(faces), vertices_(vertices),
			  total_(area)
		{}
		probability::CategoricalCdf cdf_;
		std::pmr::vector<std::size_t> ids_;
		discrete::Revisions revision_;
		std::size_t faces_, vertices_;
		double total_;
	};
} // namespace almond::math::sampling
