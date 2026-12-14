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
      merge_us_(0),
      vsag_knn_calls_(0),
      vsag_dist_cmp_(0),
      vsag_hops_(0),
      has_vsag_dist_cmp_(false),
      base_dist_cmp_(0),
      base_hops_(0),
      has_base_dist_cmp_(false),
      iter_dist_cmp_(0),
      iter_hops_(0),
      has_iter_dist_cmp_(false),
      vsag_filter_checks_(0),
      vsag_filter_pass_(0),
      base_filter_checks_(0),
      iter_filter_checks_(0),
      cal_dist_vec_cnt_(0),
      bf_cmp_cnt_(0),
      bound_cmp_cnt_(0),
      iter_cmp_cnt_(0),
      merge_cmp_cnt_(0) {}

  int64_t total_ob_dist_cmp() const
  {
    return bf_cmp_cnt_ + bound_cmp_cnt_ + iter_cmp_cnt_ + merge_cmp_cnt_;
  }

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
  int64_t vsag_knn_calls_;
  int64_t vsag_dist_cmp_;
  int64_t vsag_hops_;
  bool has_vsag_dist_cmp_;
  int64_t base_dist_cmp_;
  int64_t base_hops_;
  bool has_base_dist_cmp_;
  int64_t iter_dist_cmp_;
  int64_t iter_hops_;
  bool has_iter_dist_cmp_;
  int64_t vsag_filter_checks_;
  int64_t vsag_filter_pass_;
  int64_t base_filter_checks_;
  int64_t iter_filter_checks_;
  int64_t cal_dist_vec_cnt_;
  int64_t bf_cmp_cnt_;
  int64_t bound_cmp_cnt_;
  int64_t iter_cmp_cnt_;
  int64_t merge_cmp_cnt_;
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
