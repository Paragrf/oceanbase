/**
 * Copyright (c) 2021 OceanBase
 * SPDX-License-Identifier: Apache-2.0
 */

#define USING_LOG_PREFIX SQL_ENG

#include "sql/engine/sort/ob_hnsw_topn.h"
#include "sql/engine/sort/ob_sort_vec_op.h"
#include "sql/engine/px/ob_granule_iterator_op.h"
#include "sql/das/ob_das_vec_define.h"
#include "sql/optimizer/ob_log_sort.h"
#include "sql/optimizer/ob_log_table_scan.h"

namespace oceanbase
{
namespace sql
{
// Assign whole tablets to workers. The actual DOP can be lower than planned,
// so the sort operator still checks its own task set before streaming rows.
bool ObHnswTopNUtil::can_affinitize_vector_topn(const ObLogTableScan &scan,
                                                const ObLogicalOperator *parent)
{
  bool eligible = false;
  const ObVecIndexInfo *vec = scan.get_vector_index_info();
  if (OB_NOT_NULL(parent) && log_op_def::LOG_SORT == parent->get_type() && OB_NOT_NULL(vec)
      && vec->vec_index_without_filter() && vec->is_hnsw_vec_scan()
      && !vec->is_hnsw_bq_scan() && !vec->is_ipivf_vec_scan() && !vec->is_hybrid_index
      && scan.get_filter_exprs().empty() && scan.get_pushdown_filter_exprs().empty()
      && OB_NOT_NULL(vec->topk_limit_expr_) && OB_ISNULL(vec->topk_offset_expr_)) {
    const ObLogSort &sort = *static_cast<const ObLogSort *>(parent);
    const common::ObIArray<OrderItem> &keys = sort.get_sort_keys();
    eligible = OB_NOT_NULL(sort.get_topn_expr()) && !sort.is_fetch_with_ties()
        && !sort.enable_pd_topn_filter()
        && !sort.is_prefix_sort() && !sort.is_local_merge_sort() && !sort.is_part_sort()
        && keys.count() == 1 && keys.at(0).is_ascending()
        && OB_NOT_NULL(keys.at(0).expr_) && keys.at(0).expr_ == vec->sort_key_.expr_
        && T_FUN_SYS_NEGATIVE_INNER_PRODUCT == keys.at(0).expr_->get_expr_type();
  }
  return eligible;
}

bool ObHnswTopNUtil::can_stream_vector_topn(const ObSortVecSpec &sort, ObOperator *child)
{
  bool can_stream = false;
  if (OB_NOT_NULL(child) && is_eligible_sort(sort)) {
    const ObTableScanSpec *scan = nullptr;
    if (PHY_TABLE_SCAN == child->get_spec().type_) {
      const ObTableScanSpec &tsc = static_cast<const ObTableScanSpec &>(child->get_spec());
      const ObDASTableLoc *loc = DAS_CTX(child->get_exec_ctx()).get_table_loc_by_id(
          tsc.get_table_loc_id(), tsc.get_loc_ref_table_id());
      if (is_single_tablet(tsc, loc)) {
        scan = &tsc;
      }
    } else if (PHY_GRANULE_ITERATOR == child->get_spec().type_
               && child->get_child_cnt() == 1 && OB_NOT_NULL(child->get_child())
               && PHY_TABLE_SCAN == child->get_child()->get_spec().type_) {
      const ObGranuleIteratorSpec &gi =
          static_cast<const ObGranuleIteratorSpec &>(child->get_spec());
      const ObGIOpInput *input = static_cast<const ObGIOpInput *>(child->get_input());
      const ObTableScanSpec &tsc =
          static_cast<const ObTableScanSpec &>(child->get_child()->get_spec());
      if (OB_NOT_NULL(input) && OB_NOT_NULL(input->pump_)
          && has_single_worker_task(gi, input->pump_->get_task_array_map(), tsc.id_,
                                    input->worker_id_)) {
        scan = &tsc;
      }
    }
    can_stream = OB_NOT_NULL(scan)
        && has_ordered_hnsw_input(*scan, sort.sk_exprs_.at(0), sort.sk_collations_.at(0));
  }
  return can_stream;
}

// Match the local KeepOrder lookup chain from create_vec_hnsw_lookup_tree.
// Require the same distance expression as DAS, not a score computed after lookup.
bool ObHnswTopNUtil::has_ordered_hnsw_input(const ObTableScanSpec &scan,
                                            const ObExpr *key,
                                            const ObSortFieldCollation &collation)
{
  bool ordered = false;
  const ObDASBaseCtDef *def = scan.tsc_ctdef_.attach_spec_.attach_ctdef_;
  if (OB_NOT_NULL(def) && !scan.is_global_index_back() && scan.filters_.empty()
      && scan.tsc_ctdef_.scan_ctdef_.pd_expr_spec_.pushdown_filters_.empty()
      && (DAS_OP_TABLE_LOOKUP == def->op_type_ || DAS_OP_INDEX_PROJ_LOOKUP == def->op_type_)
      && def->children_cnt_ > 0) {
    def = def->children_[0];
    if (OB_NOT_NULL(def) && DAS_OP_IR_AUX_LOOKUP == def->op_type_ && def->children_cnt_ > 0) {
      def = def->children_[0];
    }
    if (OB_NOT_NULL(def) && DAS_OP_SORT == def->op_type_ && def->children_cnt_ == 1
        && OB_NOT_NULL(def->children_[0]) && DAS_OP_VEC_SCAN == def->children_[0]->op_type_) {
      const ObDASSortCtDef &sort = *static_cast<const ObDASSortCtDef *>(def);
      const ObDASVecAuxScanCtDef &vec =
          *static_cast<const ObDASVecAuxScanCtDef *>(def->children_[0]);
      ordered = vec.is_hnsw() && share::VIAT_HNSW_BQ != vec.algorithm_type_
          && vec.is_post_without_filter() && !vec.is_hybrid_
          && OB_NOT_NULL(sort.limit_expr_) && OB_ISNULL(sort.offset_expr_)
          && sort.sort_exprs_.count() == 1 && sort.sort_exprs_.at(0) == key
          && sort.sort_collations_.count() == 1 && sort.sort_collations_.at(0).is_ascending_
          && sort.sort_collations_.at(0).null_pos_ == collation.null_pos_;
    }
  }
  return ordered;
}

bool ObHnswTopNUtil::is_eligible_sort(const ObSortVecSpec &sort)
{
  return OB_NOT_NULL(sort.topn_expr_)
      && !sort.is_fetch_with_ties_ && !sort.enable_pd_topn_filter()
      && !sort.prescan_enabled_ && !sort.is_local_merge_sort_ && sort.prefix_pos_ == 0
      && sort.part_cnt_ == 0 && sort.sk_collations_.count() == 1
      && sort.sk_collations_.at(0).is_ascending_ && sort.sk_collations_.at(0).field_idx_ == 0
      && !sort.sk_exprs_.empty() && OB_NOT_NULL(sort.sk_exprs_.at(0))
      && T_FUN_SYS_NEGATIVE_INNER_PRODUCT == sort.sk_exprs_.at(0)->type_;
}

// Dynamic DAS pruning can change the tablet list when the scan creates its tasks.
bool ObHnswTopNUtil::is_single_tablet(const ObTableScanSpec &scan,
                                      const ObDASTableLoc *loc)
{
  return !scan.gi_above_ && !scan.batch_scan_flag_ && OB_ISNULL(scan.tsc_ctdef_.das_dppr_tbl_)
      && OB_NOT_NULL(loc) && loc->get_tablet_locs().size() == 1;
}

bool ObHnswTopNUtil::has_single_worker_task(const ObGranuleIteratorSpec &gi,
                                            const common::ObIArray<GITaskArrayItem> &tasks,
                                            const uint64_t scan_id, const int64_t worker)
{
  bool single = false;
  // Only affinity splitters populate each worker's array directly.
  if (gi.get_gi_flags() == (GI_FORCE_PARTITION_GRANULE | GI_AFFINITIZE)
      && !gi.enable_adaptive_task_splitting_ && tasks.count() == 1
      && tasks.at(0).tsc_op_id_ == scan_id) {
    const ObGITaskArray &sets = tasks.at(0).taskset_array_;
    single = worker >= 0 && worker < sets.count() && sets.at(worker).gi_task_set_.count() == 1;
  }
  return single;
}

// A child may overproduce on the last batch. Count only active rows.
int64_t ObHnswTopNUtil::trim_batch(ObBatchRows &rows, int64_t row_count, const int64_t limit)
{
  if (row_count > limit && rows.all_rows_active_) {
    rows.size_ -= row_count - limit;
    row_count = limit;
  } else {
    while (row_count > limit) {
      --rows.size_;
      if (!rows.skip_->at(rows.size_)) {
        --row_count;
      }
    }
  }
  return row_count;
}
} // namespace sql
} // namespace oceanbase
