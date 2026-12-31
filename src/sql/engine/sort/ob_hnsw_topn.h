/**
 * Copyright (c) 2021 OceanBase
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef OCEANBASE_SQL_ENGINE_SORT_OB_HNSW_TOPN_H_
#define OCEANBASE_SQL_ENGINE_SORT_OB_HNSW_TOPN_H_

#include <stdint.h>

namespace oceanbase
{
namespace common
{
template <typename T> class ObIArray;
}
namespace sql
{
struct GITaskArrayItem;
struct ObBatchRows;
struct ObDASTableLoc;
struct ObExpr;
class ObGranuleIteratorSpec;
class ObLogicalOperator;
class ObLogTableScan;
class ObOperator;
struct ObSortFieldCollation;
class ObSortVecSpec;
class ObTableScanSpec;

class ObHnswTopNUtil
{
public:
  static bool can_affinitize_vector_topn(const ObLogTableScan &scan,
                                         const ObLogicalOperator *parent);
  static bool can_stream_vector_topn(const ObSortVecSpec &sort, ObOperator *child);
  static bool has_ordered_hnsw_input(const ObTableScanSpec &scan, const ObExpr *key,
                                     const ObSortFieldCollation &collation);
  static bool is_eligible_sort(const ObSortVecSpec &sort);
  static bool is_single_tablet(const ObTableScanSpec &scan, const ObDASTableLoc *loc);
  static bool has_single_worker_task(const ObGranuleIteratorSpec &gi,
                                     const common::ObIArray<GITaskArrayItem> &tasks,
                                     const uint64_t scan_id, const int64_t worker);
  static int64_t trim_batch(ObBatchRows &rows, int64_t row_count, const int64_t limit);
};
} // namespace sql
} // namespace oceanbase

#endif // OCEANBASE_SQL_ENGINE_SORT_OB_HNSW_TOPN_H_
