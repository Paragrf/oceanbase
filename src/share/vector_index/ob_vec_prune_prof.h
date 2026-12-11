/**
 * Copyright (c) 2024 OceanBase
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef OCEANBASE_SHARE_VECTOR_INDEX_VEC_PRUNE_PROF_H_
#define OCEANBASE_SHARE_VECTOR_INDEX_VEC_PRUNE_PROF_H_

#include <stdint.h>

namespace oceanbase
{
namespace share
{

struct ObVecPruneProfStats
{
  ObVecPruneProfStats()
    : bitmap_conv_us_(0),
      prep_us_(0),
      base_us_(0),
      base_cnt_(0),
      bound_update_us_(0),
      iter_seg_cnt_(0),
      iter_us_(0),
      iter_rounds_(0),
      iter_init_bk_(0),
      iter_out_cnt_(0),
      iter_sort_us_(0),
      bf_seg_cnt_(0),
      bf_us_(0),
      bf_lock_us_(0),
      bf_calc_us_(0),
      bf_cand_cnt_(0),
      bf_out_cnt_(0),
      other_seg_us_(0),
      merge_us_(0) {}

  int64_t bitmap_conv_us_;
  int64_t prep_us_;
  int64_t base_us_;
  int64_t base_cnt_;
  int64_t bound_update_us_;
  int64_t iter_seg_cnt_;
  int64_t iter_us_;
  int64_t iter_rounds_;
  int64_t iter_init_bk_;
  int64_t iter_out_cnt_;
  int64_t iter_sort_us_;
  int64_t bf_seg_cnt_;
  int64_t bf_us_;
  int64_t bf_lock_us_;
  int64_t bf_calc_us_;
  int64_t bf_cand_cnt_;
  int64_t bf_out_cnt_;
  int64_t other_seg_us_;
  int64_t merge_us_;
};

struct ObVecPruneAuditStats
{
  int64_t total_us_;
  int64_t base_us_;
  int64_t iter_us_;
  int64_t merge_us_;
  int64_t search_count_;

  void add(int64_t total_us, const ObVecPruneProfStats &stats)
  {
    total_us_ += total_us;
    base_us_ += stats.base_us_;
    iter_us_ += stats.iter_us_;
    merge_us_ += stats.merge_us_;
    ++search_count_;
  }
};

ObVecPruneProfStats *&get_tl_vec_prune_prof_stats();

class ObVecPruneProfGuard
{
public:
  explicit ObVecPruneProfGuard(ObVecPruneProfStats *stats)
    : prev_(get_tl_vec_prune_prof_stats())
  {
    get_tl_vec_prune_prof_stats() = stats;
  }
  ~ObVecPruneProfGuard()
  {
    get_tl_vec_prune_prof_stats() = prev_;
  }
private:
  ObVecPruneProfStats *prev_;
};

}  // namespace share
}  // namespace oceanbase

#endif
