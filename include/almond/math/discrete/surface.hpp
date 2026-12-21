#pragma once
#include <optional>

#include "almond/math/discrete/mass.hpp"
#include "almond/math/numbers/extension.hpp"
namespace almond::math::discrete
{
	using Phase = numbers::Complex<double>;
	using Triple = std::array<double, 3>;
	enum class SurfaceError
	{
		topology,
		size,
		length,
		collapsed,
		triangle_inequality,
		inconsistent,
		normal,
		not_adjacent,
		boundary,
		stale
	};
	struct SurfaceFailure
	{
		SurfaceError reason;
		Id degree{}, id{};
	};
	template <class T>
	using SurfaceResult = std::expected<T, SurfaceFailure>;
	struct FaceMetric
	{
		double area{};
		Triple angles{}, cotangent{};
		std::array<Phase, 3> points{}, directions{}, gradients{};
	};
	Phase phase(double angle);
	double angle(Phase);
	double magnitude(Phase);
	struct Metric
	{
		Revision topology{}, version{};
		sp::Vector lengths, area, defect, turn, gaussian, weights;
		std::vector<FaceMetric> faces;
		std::vector<bool> boundary;
		static SurfaceResult<Metric> from_lengths(const Complex&, sp::Input);
		static SurfaceResult<Metric> from_faces(const Complex&, std::span<const Triple>);
		static SurfaceResult<Metric> from_positions(const Complex&, Positions);
		SurfaceResult<Phase> direction(const Complex&, Id face, Id edge) const;
		SurfaceResult<Phase> transport(const Complex&, Id from, Id to) const;
		SurfaceResult<Phase> along(const Complex&, std::span<const Id> path, sp::Input frame_rotations = {}) const;
		sp::Result<sp::Matrix> stiffness(const Complex& c) const;
	};
	SurfaceResult<sp::Vector> edge_lengths(const Complex&, Positions);
	SurfaceResult<std::vector<Id>> vertex_loop(const Complex&, Id vertex);
	enum class NormalWeight
	{
		area,
		angle,
		uniform
	};
	struct Embedding
	{
		Revision topology{}, metric{}, version{};
		std::vector<Vec> normals, vertex_normals, mean, axis_x, axis_y;
		std::vector<std::optional<double>> dihedral;
		sp::Vector signed_mean;
		static SurfaceResult<Embedding> prepare(const Complex&, const Metric&, Positions,
		                                        NormalWeight = NormalWeight::area);
	};
	struct Revisions
	{
		Revision topology{}, metric{}, embedding{}, attributes{};
		bool operator==(const Revisions&) const = default;
	};
	struct SurfaceCounts
	{
		Id connectivity{}, intrinsic{}, extrinsic{}, attributes{};
	};
	class SurfacePlan
	{
		Metric metric_;
		Embedding embedding_;
		std::vector<Vec> positions_;
		Revision attributes_{};
		SurfaceCounts counts_;

	public:
		SurfaceResult<void> update(const Complex&, Positions, Revision attributes = 0);
		auto counts() const
		{
			return counts_;
		}
		Revisions revisions() const
		{
			return {metric_.topology, metric_.version, embedding_.version, attributes_};
		}
		const Metric& metric() const
		{
			return metric_;
		}
		const Embedding& embedding() const
		{
			return embedding_;
		}
	};
} // namespace almond::math::discrete
