#include "almond/math/discrete/shape_edges.hpp"
#include "almond/math/discrete/shape_solver.hpp"
namespace almond::math::discrete
{
	namespace
	{
		using Field = std::span<const Quaternion>;
		ShapeStep sample(Field q, const FrameEnergy& e)
		{
			ShapeStep s{e.value, e.stationarity};
			for (auto v : q)
				s.unit_error = std::max(s.unit_error, std::abs(length(v) - 1));
			return s;
		}
		SpinResult<Spinors> descent(const ShapeProblem& p, Field q, const FrameEnergy& e, double dt)
		{
			sp::Vector mass;
			mass.reserve(4 * q.size());
			Spinors rhs;
			for (Id i = 0; i < q.size(); ++i)
			{
				double a = p.metric.faces[i].area;
				mass.insert(mass.end(), 4, a);
				rhs.push_back(q[i] * a - e.correction[i] * dt);
			}
			auto m = sp::Matrix::diagonal(mass);
			if (!m)
				return spin_error(SpinError::solver);
			auto a = sp::combine(*m, 1, e.frozen, dt);
			if (!a)
				return spin_error(SpinError::solver);
			auto solution = sp::solve(*a, pack(rhs), {sp::Method::cholesky, 1e-10});
			if (!solution || !solution->converged)
				return spin_error(SpinError::solver);
			auto v = unpack(solution->x);
			for (Id i = 0; i < q.size(); ++i)
				v[i] = v[i] - q[i];
			return v;
		}
	} // namespace
	SpinResult<Spinors> quasi_newton(const ShapeProblem& p, Field q, const FrameEnergy& e)
	{
		Id n = p.metric.faces.size();
		if (q.size() != n || e.gradient.size() != n || e.frozen.rows() != 4 * n)
			return spin_error(SpinError::size);
		sp::Constraints cond;
		std::vector<bool> fixed(n);
		// A fixed face in each component removes global right rotations and its redundant norm equation.
		for (auto i : p.roots)
		{
			fixed[i] = true;
			for (Id j = 0; j < 4; ++j)
				cond.fixed.push_back(4 * i + j);
		}
		if (n == p.roots.size())
			return Spinors(n);
		sp::Triplets rows;
		Id row = 0;
		for (Id i = 0; i < n; ++i)
			if (!fixed[i])
			{
				for (Id j = 0; j < 4; ++j)
					rows.push_back({row, 4 * i + j, q[i].coefficients()[j]});
				++row;
			}
		auto jac = sp::Matrix::assemble(row, 4 * n, rows);
		if (!jac)
			return spin_error(SpinError::invalid);
		cond.equations = std::move(*jac);
		sp::Plan saddle;
		if (!saddle.prepare(e.frozen, {sp::Method::indefinite, 1e-9}, cond))
			return spin_error(SpinError::rank);
		auto b = pack(e.gradient);
		for (auto& x : b)
			x = -x;
		auto s = saddle.solve(b, sp::Vector(cond.fixed.size()), sp::Vector(row));
		if (!s || !s->converged)
			return spin_error(SpinError::solver);
		return unpack(s->x);
	}
	SpinResult<OptimizedFrames> optimize(const Complex& c, const ShapeProblem& p, const ShapeOptions& o)
	{
		if (c.revision() != p.metric.topology)
			return spin_error(SpinError::stale);
		if (o.stages.empty() || !(o.step > 0) || !std::isfinite(o.step) || !(o.tolerance >= 0) ||
		    !std::isfinite(o.tolerance))
			return spin_error(SpinError::invalid);
		if (o.feedback && (!std::isfinite(*o.feedback) || *o.feedback < 0))
			return spin_error(SpinError::invalid);
		OptimizedFrames result;
		auto& q = result.frames;
		q = p.initial;
		for (auto eps : o.stages)
		{
			auto eval = [&](Field x)
			{
				return frame_energy(p, x, eps, o.bend_floor);
			};
			auto current = eval(q);
			if (!current)
				return std::unexpected(current.error());
			ShapeStage stage{eps, q, {}, {}};
			stage.history.push_back(sample(q, *current));
			for (bool refine : {false, true})
			{
				Id limit = refine ? o.refinement_steps : o.descent_steps;
				for (Id iteration = 0; iteration < limit && current->stationarity > o.tolerance; ++iteration)
				{
					auto delta = refine ? quasi_newton(p, q, *current) : descent(p, q, *current, o.step);
					++result.factorizations;
					if (!delta)
					{
						stage.stop = Stop::singular;
						result.issue = delta.error();
						break;
					}
					++result.solves;
					double tangent = 0;
					for (Id i = 0; i < q.size(); ++i)
						tangent = std::max(tangent, std::abs(inner(q[i], (*delta)[i])));
					bool accepted = false;
					for (double step = 1; step >= 1e-7; step *= .5)
					{
						Spinors next;
						for (Id i = 0; i < q.size(); ++i)
						{
							auto v = q[i] + step * (*delta)[i];
							if (!(length(v) > 1e-14))
								break;
							next.push_back(unit(v));
						}
						if (next.size() != q.size())
							continue;
						auto trial = eval(next);
						if (!trial || trial->value > current->value + 1e-14 * current->value)
							continue;
						auto stats = sample(next, *trial);
						stats.dt = step * (refine ? 1 : o.step);
						stats.refinement = refine;
						stats.tangency = refine ? tangent : 0;
						if (o.feedback)
						{
							auto projected = project_frames(c, p, next);
							++result.projections;
							if (!projected)
							{
								result.issue = projected.error();
								break;
							}
							auto corrected = correct_frames(c, p.metric, *projected, stats.dt, *o.feedback);
							if (!corrected)
							{
								result.issue = corrected.error();
								break;
							}
							next = std::move(*corrected);
							trial = eval(next);
							if (!trial)
							{
								result.issue = trial.error();
								break;
							}
							stats.projection_error = projected->output.relative_error;
							stats.energy = trial->value;
							stats.stationarity = trial->stationarity;
							stats.unit_error = sample(next, *trial).unit_error;
						}
						q = std::move(next);
						current = std::move(trial);
						stage.history.push_back(stats);
						accepted = true;
						break;
					}
					if (result.issue)
					{
						stage.stop = Stop::feedback_error;
						break;
					}
					if (!accepted)
					{
						if (refine || !o.refinement_steps)
							stage.stop = Stop::line_search;
						break;
					}
				}
				if (stage.stop != Stop::budget)
					break;
			}
			if (current->stationarity <= o.tolerance)
				stage.stop = Stop::stationary;
			stage.final_field = q;
			result.stages.push_back(std::move(stage));
			if (result.issue)
				break;
		}
		return result;
	}
} // namespace almond::math::discrete
