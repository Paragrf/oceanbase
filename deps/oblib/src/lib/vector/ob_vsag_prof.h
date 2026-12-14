/**
 * Copyright (c) 2026 OceanBase
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef OCEANBASE_LIB_VECTOR_OB_VSAG_PROF_H_
#define OCEANBASE_LIB_VECTOR_OB_VSAG_PROF_H_

#include <stdint.h>

namespace oceanbase
{
namespace common
{
namespace obvsag
{

struct ObVsagQueryProfStats
{
  ObVsagQueryProfStats()
    : knn_call_cnt_(0),
      vsag_dist_cmp_(0),
      vsag_hops_(0),
      has_vsag_dist_cmp_(false),
      filter_check_cnt_(0),
      filter_pass_cnt_(0),
      cal_dist_call_cnt_(0),
      cal_dist_vec_cnt_(0) {}

  int64_t knn_call_cnt_;
  int64_t vsag_dist_cmp_;
  int64_t vsag_hops_;
  bool has_vsag_dist_cmp_;
  int64_t filter_check_cnt_;
  int64_t filter_pass_cnt_;
  int64_t cal_dist_call_cnt_;
  int64_t cal_dist_vec_cnt_;
};

ObVsagQueryProfStats *&get_tl_vsag_query_prof_stats();

class ObVsagQueryProfGuard
{
public:
  explicit ObVsagQueryProfGuard(ObVsagQueryProfStats *stats)
    : prev_(get_tl_vsag_query_prof_stats())
  {
    get_tl_vsag_query_prof_stats() = stats;
  }
  ~ObVsagQueryProfGuard()
  {
    get_tl_vsag_query_prof_stats() = prev_;
  }

  ObVsagQueryProfGuard(const ObVsagQueryProfGuard &) = delete;
  ObVsagQueryProfGuard &operator=(const ObVsagQueryProfGuard &) = delete;

private:
  ObVsagQueryProfStats *prev_;
};

}  // namespace obvsag
}  // namespace common
}  // namespace oceanbase

#endif
