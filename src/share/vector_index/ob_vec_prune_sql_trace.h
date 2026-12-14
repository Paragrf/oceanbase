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
struct ObAuditRecordData;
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
  int64_t vsag_knn_calls_ = 0;
  int64_t vsag_dist_cmp_ = 0;
  int64_t vsag_hops_ = 0;
  bool has_vsag_dist_cmp_ = false;
  int64_t vsag_filter_checks_ = 0;
  int64_t cal_dist_vec_cnt_ = 0;
  int64_t das_dist_calc_cnt_ = 0;
  int64_t ob_dist_cmp_cnt_ = 0;
  bool saw_vector_scan_ = false;
  bool emit_diagnostic_ = false;

  void add(int64_t total_us, const ObVecPruneProfStats &stats, bool has_prune_stats)
  {
    total_us_ += total_us;
    merge_us_ += stats.merge_us_;
    ++search_count_;
    vsag_knn_calls_ += stats.vsag_knn_calls_;
    if (stats.has_vsag_dist_cmp_) {
      vsag_dist_cmp_ += stats.vsag_dist_cmp_;
      vsag_hops_ += stats.vsag_hops_;
      has_vsag_dist_cmp_ = true;
    }
    vsag_filter_checks_ += stats.vsag_filter_checks_;
    cal_dist_vec_cnt_ += stats.cal_dist_vec_cnt_;
    ob_dist_cmp_cnt_ += stats.total_ob_dist_cmp();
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
  ObVecPruneSqlRequestGuard(const sql::ObSQLSessionInfo &session, const char *protocol)
    : session_(&session), prev_(current_), protocol_(protocol)
  {
    const common::ObCurTraceId::TraceId *trace_id = common::ObCurTraceId::get_trace_id();
    if (nullptr != trace_id && trace_id->is_valid()) {
      trace_id_.set(*trace_id);
    }
    current_ = this;
  }

  ~ObVecPruneSqlRequestGuard();

  ObVecPruneSqlRequestGuard(const ObVecPruneSqlRequestGuard &) = delete;
  ObVecPruneSqlRequestGuard &operator=(const ObVecPruneSqlRequestGuard &) = delete;

  static ObVecPruneSqlStats *get_stats_for(const sql::ObSQLSessionInfo &session)
  {
    ObVecPruneSqlRequestGuard *request = current_;
    return nullptr != request && request->session_ == &session ? &request->stats_ : nullptr;
  }

  static bool has_active_request() { return nullptr != current_; }
  static const common::ObCurTraceId::TraceId *get_request_trace_id()
  {
    return has_active_request() ? &current_->trace_id_ : nullptr;
  }
  static ObVecPruneSqlStats *get_stats_for_current_trace(const char *&bind_status);
  static void log_at_sql_end(const sql::ObSQLSessionInfo &session,
                             const sql::ObAuditRecordData &audit_record,
                             bool need_retry);

private:
  static thread_local ObVecPruneSqlRequestGuard *current_;
  const sql::ObSQLSessionInfo *session_;
  ObVecPruneSqlRequestGuard *prev_;
  const char *protocol_;
  common::ObCurTraceId::TraceId trace_id_;
  ObVecPruneSqlStats stats_;
  const char *finish_status_ = "not_seen";
  common::ObCurTraceId::TraceId finish_trace_id_;
  int64_t finish_plan_type_ = -1;
  int64_t finish_worker_count_ = -1;
  int64_t finish_elapsed_us_ = -1;
  int64_t finish_execute_us_ = -1;
  bool finish_session_mismatch_ = false;
};

class ObVecPruneSqlSearchGuard
{
public:
  explicit ObVecPruneSqlSearchGuard(sql::ObExecContext *exec_ctx);
  ~ObVecPruneSqlSearchGuard()
  {
    current_ = prev_;
    bind_status_ = prev_bind_status_;
  }

  ObVecPruneSqlSearchGuard(const ObVecPruneSqlSearchGuard &) = delete;
  ObVecPruneSqlSearchGuard &operator=(const ObVecPruneSqlSearchGuard &) = delete;

  static ObVecPruneSqlStats *get_stats() { return current_; }
  static const char *get_bind_status() { return bind_status_; }
  static void add_das_dist_calc(int64_t cnt = 1)
  {
    if (nullptr != current_ && cnt > 0) {
      current_->das_dist_calc_cnt_ += cnt;
    }
  }

private:
  static thread_local ObVecPruneSqlStats *current_;
  static thread_local const char *bind_status_;
  ObVecPruneSqlStats *prev_;
  const char *prev_bind_status_;
};
}  // namespace share
}  // namespace oceanbase

#endif
