#pragma once
#include "almond/math/calculus/reverse/schedule.hpp"

namespace almond::math::calculus::reverse
{
	struct Failure
	{
		DerivativeError reason;
		graph::NodeId node{};
		std::string operation{};
	};
	template <typename T>
	struct Pullback
	{
		std::vector<T> components;
		std::size_t operations{};
	};
	template <typename T>
	class Program;
	template <typename T>
	class Tape;

	/// Reusable scratch for one concurrent pullback. Contents are reset for every seed.
	template <typename T>
	class Workspace
	{
		template <typename>
		friend class Snapshot;
		std::vector<unsigned char> active_;
		std::vector<T> adjoint_;
	};

	template <typename T>
	class Snapshot
	{
	public:
		[[nodiscard]] auto values() const -> std::span<const T>
		{
			if (data_->outputs.size() == 1)
				return {&(*local_)[data_->outputs.front()].value, 1};
			return values_;
		}
		[[nodiscard]] auto payload_bytes() const -> std::size_t
		{
			return local_->size() * sizeof(Local<T>) + values_.size() * sizeof(T);
		}
		[[nodiscard]] auto pullback_into(std::span<const T> seed, std::span<T> result, Workspace<T>& workspace,
		                                 const Selection& selection = {}) const -> std::expected<std::size_t, Failure>
		{
			const auto& d = *data_;
			if (seed.size() != d.outputs.size())
				return std::unexpected(Failure{DerivativeError::invalid_value, {}, "seed"});
			const auto& local = *local_;
			const bool subset = !selection.blocks.empty();
			auto n = subset ? selection.blocks.size() : d.fanout.size();
			if (result.size() != n)
				return std::unexpected(Failure{DerivativeError::invalid_value, {}, "components"});
			auto& active = workspace.active_;
			if (subset)
			{
				active.assign(local.size(), 0);
				for (auto b : selection.blocks)
				{
					if (b.first != 0 || b.count.value_or(1) != 1 || b.argument >= d.fanout.size() || active[b.argument])
						return std::unexpected(Failure{DerivativeError::invalid_value, {}, "wrt"});
					active[b.argument] = 1;
				}
				for (auto& op : d.forward)
					active[op.result] = op.code != internal::Code::stop && (active[op.left] || active[op.right]);
			}
			// Small pullbacks need at most one cache line of scratch, even with a temporary workspace.
			std::array<T, 64 / sizeof(T)> small;
			std::span<T> adjoint;
			if (local.size() <= small.size())
			{
				adjoint = std::span{small}.first(local.size());
				std::ranges::fill(adjoint, T{});
			}
			else
			{
				workspace.adjoint_.assign(local.size(), T{});
				adjoint = workspace.adjoint_;
			}
			for (std::size_t k = 0; k < seed.size(); ++k)
			{
				if (!std::isfinite(seed[k]))
					return std::unexpected(Failure{DerivativeError::non_finite, d.node(d.outputs[k]), "seed"});
				adjoint[d.outputs[k]] += seed[k];
			}
			auto failure = [&](std::size_t i, DerivativeError reason)
			{
				return std::unexpected(Failure{reason, d.node(i), d.name(i)});
			};
			auto sweep = [&]<bool Subset>() -> std::expected<std::size_t, Failure>
			{
				std::size_t operations = 0;
				for (const auto& op : d.backward)
				{
					auto i = op.result;
					if (Subset && !active[i])
						continue;
					auto& rule = local[i];
					auto weight = adjoint[i];
					if (rule.issue || !std::isfinite(weight))
						return failure(i, rule.issue.value_or(DerivativeError::non_finite));
					++operations;
					if (op.left != graph::internal::none && (!Subset || active[op.left]))
						adjoint[op.left] += weight * rule.partial[0];
					if (op.right != graph::internal::none && (!Subset || active[op.right]))
						adjoint[op.right] += weight * rule.partial[1];
				}
				auto selected = [&](std::size_t k)
				{
					return Subset ? selection.blocks[k].argument : k;
				};
				// Leave caller storage untouched on failure, even when a late input overflows.
				for (std::size_t k = 0; k < n; ++k)
				{
					auto i = selected(k);
					if (!std::isfinite(adjoint[i]))
						return failure(i, DerivativeError::non_finite);
				}
				if constexpr (Subset)
					for (std::size_t k = 0; k < n; ++k)
						result[k] = adjoint[selected(k)];
				else
					std::copy_n(adjoint.begin(), n, result.begin());
				return operations;
			};
			return subset ? sweep.template operator()<true>() : sweep.template operator()<false>();
		}
		[[nodiscard]] auto gradient_into(std::span<T> result, Workspace<T>& workspace,
		                                 const Selection& selection = {}) const -> std::expected<std::size_t, Failure>
		{
			return pullback_into(std::array{T{1}}, result, workspace, selection);
		}
		[[nodiscard]] auto pullback(std::span<const T> seed, const Selection& selection = {}) const
			-> std::expected<Pullback<T>, Failure>
		{
			Workspace<T> workspace;
			Pullback<T> result;
			result.components.resize(selection.blocks.empty() ? data_->fanout.size() : selection.blocks.size());
			auto count = pullback_into(seed, result.components, workspace, selection);
			if (!count)
				return std::unexpected(count.error());
			result.operations = *count;
			return result;
		}
		[[nodiscard]] auto gradient(const Selection& selection = {}) const
		{
			return pullback(std::array{T{1}}, selection);
		}
		[[nodiscard]] auto jacobian(const Selection& selection = {}) const
			-> std::expected<std::vector<std::vector<T>>, Failure>
		{
			std::vector<std::vector<T>> rows;
			Workspace<T> workspace;
			rows.reserve(data_->outputs.size());
			std::vector<T> seed(data_->outputs.size());
			for (auto& weight : seed)
			{
				weight = T{1};
				auto& values =
					rows.emplace_back(selection.blocks.empty() ? data_->fanout.size() : selection.blocks.size());
				auto row = pullback_into(seed, values, workspace, selection);
				if (!row)
					return std::unexpected(row.error());
				weight = T{};
			}
			return rows;
		}

	private:
		using Data = internal::Schedule<T>;
		using Storage = std::vector<Local<T>>;
		friend class Program<T>;
		Snapshot(std::shared_ptr<const Data> data, std::shared_ptr<const Storage> local)
			: data_(std::move(data)), local_(std::move(local))
		{
			if (data_->outputs.size() == 1)
				return;
			values_.reserve(data_->outputs.size());
			for (auto id : data_->outputs)
				values_.push_back((*local_)[id].value);
		}
		std::shared_ptr<const Data> data_;
		std::shared_ptr<const Storage> local_;
		std::vector<T> values_;
	};

	enum class CachePolicy
	{
		adaptive,
		incremental
	};

	template <typename T>
	class Program
	{
		using Data = internal::Schedule<T>;
		using Storage = typename Snapshot<T>::Storage;
		friend class Tape<T>;
		Program(const internal::Recording<T>& recording, std::vector<std::size_t> outputs, Optimization optimization)
			: data_(std::make_shared<const Data>(recording, std::move(outputs), optimization)),
			  dirty_(data_->original.size())
		{}

	public:
		[[nodiscard]] auto optimization_report() const noexcept -> OptimizationReport
		{
			return data_->report;
		}
		[[nodiscard]] auto cache_bytes() const noexcept -> std::size_t
		{
			return dirty_.size() * sizeof(Local<T>);
		}
		/// A reusable linearization is an indivisible cache entry.
		void set_budget(std::size_t bytes, CachePolicy policy = CachePolicy::adaptive)
		{
			policy_ = policy;
			enabled_ = bytes >= cache_bytes();
			if (!enabled_ && cached_)
			{
				++stats_.evictions;
				clear_cache();
			}
		}
		void clear_cache()
		{
			cached_.reset();
			stats_.bytes = 0;
		}
		[[nodiscard]] auto statistics() const
		{
			return stats_;
		}
		[[nodiscard]] auto linearize(std::span<const T> point) -> std::expected<Snapshot<T>, Failure>
		{
			const auto& d = *data_;
			if (point.size() != d.fanout.size())
				return std::unexpected(Failure{DerivativeError::invalid_value, {}, "at"});
			std::size_t cost = 0, changes = 0;
			const bool warm = bool(cached_);
			for (std::size_t k = 0; k < point.size(); ++k)
			{
				if (!std::isfinite(point[k]))
					return std::unexpected(Failure{DerivativeError::invalid_value, d.node(k), "input"});
				if (warm)
				{
					auto x = (*cached_)[k].value;
					const bool changed = x != point[k] || std::signbit(x) != std::signbit(point[k]);
					dirty_[k] = changed;
					if (changed)
					{
						++changes;
						cost += d.fanout[k];
					}
				}
			}
			if (warm && !changes)
			{
				stats_.hits += d.forward.size();
				return Snapshot<T>{data_, cached_};
			}
			// Weight changes by their direct uses. A few shared parameters can affect the entire plan.
			const bool incremental = warm && (policy_ == CachePolicy::incremental || cost < d.input_edges - cost);
			if (warm && !incremental)
				++stats_.bypasses;
			// Never overwrite an externally held snapshot. Remove the candidate from the cache
			// before evaluation so an exception or domain error cannot publish a partial update.
			auto storage = std::move(cached_);
			stats_.bytes = 0;
			if (!storage || storage.use_count() != 1)
			{
				if (incremental)
					storage = std::make_shared<Storage>(*storage);
				else
					storage = std::make_shared<Storage>(dirty_.size());
			}
			auto& local = *storage;
			for (auto [index, value] : d.constants)
				local[index].value = value;
			for (std::size_t i = 0; i < point.size(); ++i)
				local[i].value = point[i];
			auto execute = [&]<bool Incremental>() -> std::expected<void, Failure>
			{
				for (const auto& op : d.forward)
				{
					if constexpr (Incremental)
					{
						dirty_[op.result] = dirty_[op.left] | dirty_[op.right];
						if (!dirty_[op.result])
						{
							++stats_.hits;
							continue;
						}
					}
					++stats_.evaluations;
					auto& out = local[op.result];
					out =
						internal::Rule<T>::evaluate(op.code, op.function, local[op.left].value, local[op.right].value);
					if (!std::isfinite(out.value))
					{
						auto id = d.node(op.result);
						return std::unexpected(Failure{DerivativeError::invalid_value, id, d.name(op.result)});
					}
				}
				return {};
			};
			auto result = incremental ? execute.template operator()<true>() : execute.template operator()<false>();
			if (!result)
				return std::unexpected(result.error());
			if (enabled_)
			{
				cached_ = storage;
				stats_.bytes = cache_bytes();
				stats_.peak_bytes = std::max(stats_.peak_bytes, stats_.bytes);
			}
			return Snapshot<T>{data_, std::move(storage)};
		}

	private:
		std::shared_ptr<const Data> data_;
		std::vector<unsigned char> dirty_;
		std::shared_ptr<Storage> cached_;
		graph::Statistics stats_;
		CachePolicy policy_ = CachePolicy::adaptive;
		bool enabled_{};
	};
} // namespace almond::math::calculus::reverse
