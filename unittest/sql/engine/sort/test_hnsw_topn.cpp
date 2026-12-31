/**
 * Copyright (c) 2021 OceanBase
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <gtest/gtest.h>
#include "sql/engine/sort/ob_sort_vec_op.h"
#include "sql/engine/px/ob_granule_iterator_op.h"
#include "sql/das/ob_das_vec_define.h"
#include "sql/ob_sql_init.h"
#include "sql/engine/sort/ob_hnsw_topn.h"

namespace oceanbase
{
namespace sql
{
using namespace common;

TEST(TestHnswTopN, single_tablet_after_pruning)
{
  ObArenaAllocator alloc;
  ObTableScanSpec scan(alloc, PHY_TABLE_SCAN);
  ObDASTableLoc loc(alloc);
  ObDASTableLoc pruned(alloc);
  ObDASTabletLoc first;
  ObDASTabletLoc second;
  EXPECT_FALSE(ObHnswTopNUtil::is_single_tablet(scan, nullptr));
  EXPECT_FALSE(ObHnswTopNUtil::is_single_tablet(scan, &loc));
  ASSERT_EQ(OB_SUCCESS, loc.add_tablet_loc(&first));
  EXPECT_TRUE(ObHnswTopNUtil::is_single_tablet(scan, &loc));
  scan.gi_above_ = true;
  EXPECT_FALSE(ObHnswTopNUtil::is_single_tablet(scan, &loc));
  scan.gi_above_ = false;
  scan.batch_scan_flag_ = true;
  EXPECT_FALSE(ObHnswTopNUtil::is_single_tablet(scan, &loc));
  scan.batch_scan_flag_ = false;
  ASSERT_EQ(OB_SUCCESS, loc.add_tablet_loc(&second));
  EXPECT_FALSE(ObHnswTopNUtil::is_single_tablet(scan, &loc));

  ASSERT_EQ(OB_SUCCESS, pruned.add_tablet_loc(&second));
  EXPECT_TRUE(ObHnswTopNUtil::is_single_tablet(scan, &pruned));
  ASSERT_EQ(OB_SUCCESS, scan.tsc_ctdef_.allocate_dppr_table_loc());
  EXPECT_FALSE(ObHnswTopNUtil::is_single_tablet(scan, &pruned));
}

TEST(TestHnswTopN, affinity_requires_one_task_for_this_worker)
{
  ObArenaAllocator alloc;
  ObGranuleIteratorSpec gi(alloc, PHY_GRANULE_ITERATOR);
  GITaskArrayMap tasks;
  const uint64_t scan_id = 7;
  gi.set_gi_flags(GI_FORCE_PARTITION_GRANULE | GI_AFFINITIZE);
  EXPECT_FALSE(ObHnswTopNUtil::has_single_worker_task(gi, tasks, scan_id, 0));
  ASSERT_EQ(OB_SUCCESS, tasks.prepare_allocate(1));
  tasks.at(0).tsc_op_id_ = scan_id;
  ObGITaskArray &sets = tasks.at(0).taskset_array_;
  ASSERT_EQ(OB_SUCCESS, sets.prepare_allocate(6));
  ASSERT_EQ(OB_SUCCESS, sets.at(0).gi_task_set_.prepare_allocate(1));
  EXPECT_TRUE(ObHnswTopNUtil::has_single_worker_task(gi, tasks, scan_id, 0));
  EXPECT_FALSE(ObHnswTopNUtil::has_single_worker_task(gi, tasks, scan_id, 1));
  EXPECT_FALSE(ObHnswTopNUtil::has_single_worker_task(gi, tasks, scan_id, -1));
  EXPECT_FALSE(ObHnswTopNUtil::has_single_worker_task(gi, tasks, scan_id, 6));
  EXPECT_FALSE(ObHnswTopNUtil::has_single_worker_task(gi, tasks, scan_id + 1, 0));
  for (int64_t i = 1; i < sets.count(); ++i) {
    ASSERT_EQ(OB_SUCCESS, sets.at(i).gi_task_set_.prepare_allocate(1));
    EXPECT_TRUE(ObHnswTopNUtil::has_single_worker_task(gi, tasks, scan_id, i));
  }
  ASSERT_EQ(OB_SUCCESS, sets.at(1).gi_task_set_.push_back(ObGITaskSet::ObGITaskInfo()));
  EXPECT_FALSE(ObHnswTopNUtil::has_single_worker_task(gi, tasks, scan_id, 1));
  EXPECT_TRUE(ObHnswTopNUtil::has_single_worker_task(gi, tasks, scan_id, 0));
  gi.enable_adaptive_task_splitting_ = true;
  EXPECT_FALSE(ObHnswTopNUtil::has_single_worker_task(gi, tasks, scan_id, 0));
  gi.enable_adaptive_task_splitting_ = false;
  gi.set_gi_flags(GI_FORCE_PARTITION_GRANULE);
  EXPECT_FALSE(ObHnswTopNUtil::has_single_worker_task(gi, tasks, scan_id, 0));
}

TEST(TestHnswTopN, requires_matching_ordered_distance)
{
  ObArenaAllocator alloc;
  ObTableScanSpec scan(alloc, PHY_TABLE_SCAN);
  ObSortVecSpec sort(alloc, PHY_SORT);
  ObDASTableLookupCtDef lookup(alloc);
  ObDASIRAuxLookupCtDef aux(alloc);
  ObDASSortCtDef das_sort(alloc);
  ObDASVecAuxScanCtDef vec(alloc);
  ObExpr key;
  ObExpr limit;
  ObSortFieldCollation collation;
  ObDASBaseCtDef *children[] = {&aux, &das_sort, &vec};
  key.type_ = T_FUN_SYS_NEGATIVE_INNER_PRODUCT;
  collation.field_idx_ = 0;
  sort.topn_expr_ = &limit;
  ASSERT_EQ(OB_SUCCESS, sort.sk_exprs_.init(1));
  ASSERT_EQ(OB_SUCCESS, sort.sk_exprs_.push_back(&key));
  ASSERT_EQ(OB_SUCCESS, sort.sk_collations_.init(1));
  ASSERT_EQ(OB_SUCCESS, sort.sk_collations_.push_back(collation));
  EXPECT_TRUE(ObHnswTopNUtil::is_eligible_sort(sort));
  sort.is_fetch_with_ties_ = true;
  EXPECT_FALSE(ObHnswTopNUtil::is_eligible_sort(sort));
  sort.is_fetch_with_ties_ = false;
  sort.sk_collations_.at(0).is_ascending_ = false;
  EXPECT_FALSE(ObHnswTopNUtil::is_eligible_sort(sort));

  scan.tsc_ctdef_.attach_spec_.attach_ctdef_ = &lookup;
  lookup.children_ = children;
  aux.children_ = children + 1;
  das_sort.children_ = children + 2;
  lookup.children_cnt_ = 1;
  aux.children_cnt_ = 1;
  das_sort.children_cnt_ = 1;
  das_sort.limit_expr_ = &limit;
  ASSERT_EQ(OB_SUCCESS, das_sort.sort_exprs_.init(1));
  ASSERT_EQ(OB_SUCCESS, das_sort.sort_exprs_.push_back(&key));
  ASSERT_EQ(OB_SUCCESS, das_sort.sort_collations_.init(1));
  ASSERT_EQ(OB_SUCCESS, das_sort.sort_collations_.push_back(collation));
  vec.vec_type_ = share::ObVecIndexType::VEC_INDEX_POST_WITHOUT_FILTER;
  vec.algorithm_type_ = share::VIAT_HNSW_SQ;
  EXPECT_TRUE(ObHnswTopNUtil::has_ordered_hnsw_input(scan, &key, collation));
  lookup.children_ = children + 1;
  EXPECT_TRUE(ObHnswTopNUtil::has_ordered_hnsw_input(scan, &key, collation));
  EXPECT_FALSE(ObHnswTopNUtil::has_ordered_hnsw_input(scan, &limit, collation));
  das_sort.offset_expr_ = &limit;
  EXPECT_FALSE(ObHnswTopNUtil::has_ordered_hnsw_input(scan, &key, collation));
  das_sort.offset_expr_ = nullptr;
  vec.algorithm_type_ = share::VIAT_HNSW_BQ;
  EXPECT_FALSE(ObHnswTopNUtil::has_ordered_hnsw_input(scan, &key, collation));
  vec.algorithm_type_ = share::VIAT_HNSW_SQ;
  vec.vec_type_ = share::ObVecIndexType::VEC_INDEX_POST_ITERATIVE_FILTER;
  EXPECT_FALSE(ObHnswTopNUtil::has_ordered_hnsw_input(scan, &key, collation));
}

TEST(TestHnswTopN, trim_all_active_batch_at_limit)
{
  uint64_t bits = 0;
  ObBatchRows rows(*to_bit_vector(&bits), 64, true);
  EXPECT_EQ(12999, ObHnswTopNUtil::trim_batch(rows, 12999, 13000));
  EXPECT_EQ(64, rows.size_);
  EXPECT_EQ(13000, ObHnswTopNUtil::trim_batch(rows, 13000, 13000));
  EXPECT_EQ(64, rows.size_);
  EXPECT_EQ(13000, ObHnswTopNUtil::trim_batch(rows, 13063, 13000));
  EXPECT_EQ(1, rows.size_);
  EXPECT_TRUE(rows.all_rows_active_);
}

TEST(TestHnswTopN, trim_only_active_rows_in_last_batch)
{
  uint64_t bits = 0;
  ObBatchRows rows(*to_bit_vector(&bits), 7, false);
  for (int64_t mask = 0; mask < 128; ++mask) {
    for (int64_t remaining = 1; remaining <= 7; ++remaining) {
      rows.size_ = 7;
      rows.reset_skip(7);
      int64_t active = 0;
      for (int64_t i = 0; i < 7; ++i) {
        if (mask & (1 << i)) {
          rows.set_skip(i);
        } else {
          ++active;
        }
      }
      const int64_t previous = 13000 - remaining;
      const int64_t kept = ObHnswTopNUtil::trim_batch(rows, previous + active, 13000);
      ASSERT_EQ(previous + std::min(active, remaining), kept);
      ASSERT_EQ(kept - previous, rows.size_ - rows.skip_->accumulate_bit_cnt(rows.size_));
    }
  }
}
} // namespace sql
} // namespace oceanbase

int main(int argc, char **argv)
{
  int ret = oceanbase::sql::init_sql_factories();
  if (oceanbase::common::OB_SUCCESS != ret) {
    LOG_WARN("failed to initialize SQL factories", K(ret));
  } else {
    ::testing::InitGoogleTest(&argc, argv);
    ret = RUN_ALL_TESTS();
  }
  return ret;
}
