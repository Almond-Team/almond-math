#pragma once
#include <cstdint>
#include <map>

#include "almond/math/linalg/sparse/matrix.hpp"
namespace almond::math::linalg::sparse
{
	enum class Method
	{
		cholesky,
		cg,
		pcg,
		lu,
		indefinite,
		qr
	};
	struct Options
	{
		Method method = Method::cholesky;
		double tolerance = 128 * std::numeric_limits<double>::epsilon();
		Index max_iterations = 1000;
		double rank_tolerance = 64 * std::numeric_limits<double>::epsilon();
		bool operator==(const Options&) const = default;
	};
	struct Constraints
	{
		std::vector<Index> fixed;
		Matrix equations;
		/// One known null mode per vector. Each contributes a zero mean condition.
		std::vector<Vector> kernel;
		bool operator==(const Constraints&) const = default;
	};
	struct Counters
	{
		Index analyses{}, factorizations{}, solves{}, applications{}, nonzeros{}, factor_entries{}, storage_bytes{};
	};
	struct Workspace
	{
		Vector rhs, r, p, z, ax;
		Counters counters;
		Index bytes() const
		{
			return sizeof(double) * (rhs.capacity() + r.capacity() + p.capacity() + z.capacity() + ax.capacity());
		}
	};
	struct Solution
	{
		Vector x, reactions, multipliers;
		double residual{}, relative{}, violation{}, stationarity{};
		Method method{};
		Index iterations{};
		bool converged = true;
		std::uint64_t revision{};
	};
	using Provider = Result<Solution> (*)(const Matrix&, Input, Options);
	Result<Solution> solve_with(Provider, const Matrix&, Input, Options = {});
	namespace factors
	{
		struct Rotation
		{
			Index a, b;
			double c, s;
		};
		struct Numeric
		{
			using Row = std::map<Index, double>;
			std::vector<Row> rows;
			std::vector<Index> pivots;
			std::vector<Rotation> rotations;
			Vector diagonal;
			Result<void> factor(const Matrix&, Options);
			void substitute(Vector&, Method, bool transposed) const;
			Result<Index> iterate(const Matrix&, Options, Workspace&) const;
		};
	} // namespace factors
	class Plan
	{
		Matrix original_, reduced_;
		Options options_;
		Constraints constraints_;
		std::vector<Index> free_, local_, fixed_;
		factors::Numeric factors_;
		Counters counters_;
		std::uint64_t revision_{};
		bool analyzed_{}, ready_{};

	public:
		Result<void> analyze(const Matrix& a, Options options = {}, const Constraints& constraints = {});
		Result<void> factor(const Matrix& a, const Constraints& constraints = {});
		Result<void> prepare(const Matrix& a, Options options = {}, const Constraints& constraints = {});
		Result<Solution> solve(Input b, Workspace& workspace, Input prescribed = {}, Input targets = {},
		                       bool transpose = false) const;
		Result<Solution> solve(Input b, Input prescribed = {}, Input targets = {}, bool transpose = false) const
		{
			Workspace w;
			return solve(b, w, prescribed, targets, transpose);
		}
		const Matrix& matrix() const
		{
			return original_;
		}
		const Constraints& constraints() const
		{
			return constraints_;
		}
		auto revision() const
		{
			return revision_;
		}
		bool ready() const
		{
			return ready_;
		}
		auto method() const
		{
			return options_.method;
		}
		Counters counters() const
		{
			return counters_;
		}
	};
	Result<Solution> solve(const Matrix&, Input, Options = {});
} // namespace almond::math::linalg::sparse
