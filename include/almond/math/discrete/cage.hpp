#pragma once
#include "almond/math/discrete/mass.hpp"

namespace almond::math::discrete
{
	struct Location
	{
		Revision domain{};
		Id cell{}, size{};
		topology::Tet vertices{};
		std::array<double, 4> weights{};
		template <class Values>
		auto interpolate(const Values& y) const
		{
			auto v = y[vertices[0]] * weights[0];
			for (Id i = 1; i < size; ++i)
				v = v + y[vertices[i]] * weights[i];
			return v;
		}
	};
	enum class DomainError
	{
		size,
		dimension,
		invalid_cell,
		missing_boundary,
		invalid_parent,
		outside,
		unconstrained,
		failed,
		stale
	};
	template <class T>
	using DomainResult = std::expected<T, DomainError>;
	class Locator
	{
		struct Piece
		{
			topology::Tet vertices;
			Vec origin;
			std::array<Vec, 4> gradients;
			Vec normal;
			double scale;
		};
		Revision revision_{};
		Id dimension_{};
		std::vector<Piece> pieces_;

	public:
		static DomainResult<Locator> prepare(const Complex&, Positions);
		DomainResult<Location> locate(const Vec&) const;
		auto revision() const
		{
			return revision_;
		}
	};
	struct Binding
	{
		Id node;
		std::vector<Id> parent;
	};
	struct CageWeights
	{
		Revision domain;
		std::vector<sp::Vector> rows;
		double minimum{}, residual{};
		bool nonnegative(double tolerance = 0) const
		{
			return minimum >= -tolerance;
		}
	};
	struct Deformation
	{
		std::vector<Vec> positions;
		double residual{};
		Id solves{}, additional_bytes{};
	};
	class Cage
	{
		Locator locator_;
		sp::Plan plan_;
		sp::Matrix boundary_;
		Id dimension_{};
		DomainResult<sp::Solution> extend(sp::Input controls) const;

	public:
		/// The planar mode uses XY. Parents list the ordered control IDs of a vertex, edge or triangle.
		static DomainResult<Cage> prepare(Id dimension, const Complex&, Positions reference, Positions controls,
		                                  std::span<const Binding>);
		auto revision() const
		{
			return locator_.revision();
		}
		auto counters() const
		{
			return plan_.counters();
		}
		const Locator& locator() const
		{
			return locator_;
		}
		DomainResult<CageWeights> weights(Positions queries) const;
		DomainResult<Deformation> deform(const CageWeights&, Positions pose) const;
		DomainResult<Deformation> deform(Positions queries, Positions pose) const;
	};
} // namespace almond::math::discrete
