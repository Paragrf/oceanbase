/**
 * Copyright (c) 2026 OceanBase
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef OCEANBASE_SHARE_VECTOR_INDEX_VEC_PRUNE_SQL_TRACE_H_
#define OCEANBASE_SHARE_VECTOR_INDEX_VEC_PRUNE_SQL_TRACE_H_

#include "lib/profile/ob_trace_id.h"
#include "share/vector_index/ob_vec_prune_prof.h"

namespace oceanbase
{
namespace sql
{
class ObExecContext;
class ObSQLSessionInfo;
}
namespace share
{
struct ObVecPruneSqlStats
{
  int64_t total_us_ = 0;
  int64_t base_us_ = 0;
  int64_t iter_us_ = 0;
  int64_t merge_us_ = 0;
  int64_t search_count_ = 0;
  int64_t prune_search_count_ = 0;
  bool saw_vector_scan_ = false;

  void add(int64_t total_us, const ObVecPruneProfStats &stats, bool has_prune_stats)
  {
    total_us_ += total_us;
    merge_us_ += stats.merge_us_;
    ++search_count_;
    if (has_prune_stats) {
      base_us_ += stats.base_us_;
      iter_us_ += stats.iter_us_;
      ++prune_search_count_;
    }
  }
};

// The protocol statement scope spans local retries on the same worker.
class ObVecPruneSqlRequestGuard
{
public:
  explicit ObVecPruneSqlRequestGuard(const sql::ObSQLSessionInfo &session)
    : session_(&session), prev_(current_)
  {
    const common::ObCurTraceId::TraceId *trace_id = common::ObCurTraceId::get_trace_id();
    if (nullptr != trace_id && trace_id->is_valid()) {
      trace_id_.set(*trace_id);
    }
    current_ = this;
  }

  ~ObVecPruneSqlRequestGuard() { current_ = prev_; }

  ObVecPruneSqlRequestGuard(const ObVecPruneSqlRequestGuard &) = delete;
  ObVecPruneSqlRequestGuard &operator=(const ObVecPruneSqlRequestGuard &) = delete;

  static ObVecPruneSqlStats *get_stats_for(const sql::ObSQLSessionInfo &session)
  {
    ObVecPruneSqlRequestGuard *request = current_;
    return nullptr != request && request->session_ == &session ? &request->stats_ : nullptr;
  }

  static ObVecPruneSqlStats *get_stats_for_current_trace();

private:
  static thread_local ObVecPruneSqlRequestGuard *current_;
  const sql::ObSQLSessionInfo *session_;
  ObVecPruneSqlRequestGuard *prev_;
  common::ObCurTraceId::TraceId trace_id_;
  ObVecPruneSqlStats stats_;
};

class ObVecPruneSqlSearchGuard
{
public:
  explicit ObVecPruneSqlSearchGuard(sql::ObExecContext *exec_ctx);
  ~ObVecPruneSqlSearchGuard() { current_ = prev_; }

  ObVecPruneSqlSearchGuard(const ObVecPruneSqlSearchGuard &) = delete;
  ObVecPruneSqlSearchGuard &operator=(const ObVecPruneSqlSearchGuard &) = delete;

  static ObVecPruneSqlStats *get_stats() { return current_; }

private:
  static thread_local ObVecPruneSqlStats *current_;
  ObVecPruneSqlStats *prev_;
};
}  // namespace share
}  // namespace oceanbase

#endif
