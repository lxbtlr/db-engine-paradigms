#include "vectorwise/QueryBuilder.hpp"
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#if defined(NUMA_ALLOC) || defined(NUMA_SHARD)
#include "common/runtime/Concurrency.hpp"
#endif
#if defined(NUMA_DEBUG) && (defined(NUMA_ALLOC) || defined(NUMA_SHARD))
#include <cstdio>
#endif

using namespace std;

namespace vectorwise {
using runtime::barrier;

size_t padding(size_t size, size_t align) {
   auto moreThanAlign = size % align;
   auto pad = moreThanAlign ? align - moreThanAlign : 0;
   return pad;
}

#ifdef VW_JOIN_ALIGN_FIELDS
/// Natural alignment of a hash join entry field, from its size alone (a DS
/// carries no type): the largest power of two dividing size, capped at 8.
/// int32 -> 4, int64 -> 8, Char<25> (26 bytes) -> 2.
static size_t joinFieldAlign(size_t size) {
   size_t align = size & (~size + 1);
   return align == 0 ? 1 : (align > 8 ? 8 : align);
}
#endif

size_t QueryBuilder::nextOpNr() { return opNr++; }
size_t QueryBuilder::nextOnceNr() { return onceNr++; }
QueryBuilder::~QueryBuilder() {
   runtime::this_worker->allocator.setSource(previous);
}

QueryBuilder::ResultBuilder QueryBuilder::Result() {
   auto nr = nextOpNr();
   auto& s = operatorState.get<ResultWriter::Shared>(nr);
   auto resultBuilder = make_unique<ResultWriter>(s);
   auto writer = resultBuilder.get();
   return {*this, *writer, move(resultBuilder)};
}

void QueryBuilder::ResultBuilder::finalize() {
   resultWriter.child = base.popOperator();
   base.pushOperator(move(resultWriterOwning));
}

QueryBuilder::ResultBuilder&
QueryBuilder::ResultBuilder::addValue(std::string name, DS buffer) {
   barrier([&]() {
      resultWriter.shared.result->result->addAttribute(name, buffer.dataSize);
   });
   // TODO: fix code below and replace barrier variant
   // Code below assures one time execution. addAttribute and getAttribute can
   // be called concurrently which they are however not prepared for.
   //
   // base.operatorState.once(base.nextOnceNr(), [&]() {
   //     // concurrent append
   //    resultWriter.shared.result->addAttribute(name, buffer.dataSize);
   // });
   // concurrent read of appended
   auto attr = resultWriter.shared.result->result->getAttribute(name);
   resultWriter.inputs.emplace_back(buffer.data, buffer.dataSize, attr);
   buffer.registerDS(&resultWriter.inputs.back().data);
   return *this;
}

QueryBuilder::ScanBuilder QueryBuilder::Scan(std::string relation) {
   auto& rel = db[relation];
   auto nr = nextOpNr();
   auto& s = operatorState.get<Scan::Shared>(nr);
#ifdef NUMA_SHARD
#ifdef NUMA_DEBUG
   fprintf(stderr, "[SCAN] relation=%s nr=%zu nrTuples=%zu this_worker=%p worker_id=%zu\n",
           relation.c_str(), nr, rel.nrTuples,
           (void*)runtime::this_worker,
           runtime::this_worker ? runtime::this_worker->worker_id : 999999);
   fprintf(stderr, "[SCAN] got Shared at %p hasNumaShards=%d\n",
           (void*)&s, (int)rel.hasNumaShards);
#endif
   if (rel.hasNumaShards) {
      for (size_t r = 0; r < runtime::NUM_NUMA_REGIONS; ++r) {
         s.ranges[r].tupleBegin = rel.numaShards[r].tupleBegin;
         s.ranges[r].tupleEnd = rel.numaShards[r].tupleEnd;
      }
   } else {
      s.ranges[0].tupleBegin = 0;
      s.ranges[0].tupleEnd = rel.nrTuples;
      for (size_t r = 1; r < runtime::NUM_NUMA_REGIONS; ++r) {
         s.ranges[r].tupleBegin = 0;
         s.ranges[r].tupleEnd = 0;
      }
   }
#endif
   auto scan = make_unique<class Scan>(s, rel.nrTuples, vecs.getVecSize());
   auto* res = scan.get();
   pushOperator(move(scan));
   return {*res, rel};
}

void QueryBuilder::DebugCounter(std::string message) {
   struct Counter {
      size_t counter;
   };
   Debug<Counter>(
       [](size_t n, Counter& c) { c.counter += n; },
       [message](Counter& c) { cout << message << ": " << c.counter << endl; });
}

void QueryBuilder::Select(std::unique_ptr<class Expression>&& exp) {
   auto select = make_unique<class Select>();
   select->condition = move(exp);
   select->child = popOperator();
   pushOperator(move(select));
}

QueryBuilder::ProjectionBuilder QueryBuilder::Project() {
   auto project = make_unique<class Project>();
   auto p = project.get();
   p->child = popOperator();
   pushOperator(move(project));
   return {*this, *p};
}

void QueryBuilder::FixedAggregation(std::unique_ptr<Aggregates>&& aggrs) {
   auto aggregation = make_unique<FixedAggr>();
   aggregation->aggregates = move(*aggrs);
   aggregation->child = popOperator();
   pushOperator(move(aggregation));
}

QueryBuilder::ProjectionBuilder& QueryBuilder::ProjectionBuilder::addExpression(
    std::unique_ptr<class Expression>&& exp) {
   project.expressions.push_back(move(exp));
   return *this;
}

QueryBuilder::ExpressionBuilder QueryBuilder::Expression() {
   QueryBuilder::ExpressionBuilder b;
   b.expression = make_unique<class Expression>();
   return b;
}

QueryBuilder::DS QueryBuilder::Buffer(size_t nr, size_t entrySize) {
   if (buffers.find(nr) == buffers.end())
      buffers.emplace(nr, make_pair(entrySize, vecs.get(entrySize)));
   return Buffer(nr);
}

QueryBuilder::DS QueryBuilder::Buffer(size_t nr) {
   if (buffers.find(nr) == buffers.end())
      throw runtime_error("Buffer " + to_string(nr) + " not found");
   DS r;
   r.buf = DataStorage::BufferSpec::Buffer;
   auto& buf = buffers[nr];
   r.dataSize = buf.first;
   r.data = buf.second;
   return r;
}

QueryBuilder::DS QueryBuilder::Column(ScanBuilder& scan,
                                      std::string attribute) {
   DS r;
   r.buf = DataStorage::BufferSpec::Column;
   auto& attr = scan.rel[attribute];
   r.dataSize = attr.type->rt_size();

#ifdef NUMA_SHARD
   {
      void* base = attr.data();
      if (scan.rel.hasNumaShards) {
         for (size_t n = 0; n < runtime::NUM_NUMA_REGIONS; ++n) {
            auto it = scan.rel.numaShards[n].columns.find(attribute);
            r.shardBases[n] = (it != scan.rel.numaShards[n].columns.end())
                                  ? it->second
                                  : base; // inactive region — fallback to global
         }
         size_t home = runtime::regionOf(runtime::this_worker->worker_id);
         r.data = r.shardBases[home];
      } else {
         // Non-sharded relation: all shardBases point to the single column
         for (size_t n = 0; n < runtime::NUM_NUMA_REGIONS; ++n)
            r.shardBases[n] = base;
         r.data = base;
      }
#ifdef NUMA_DEBUG
      fprintf(stderr, "worker %zu col %s shardBases=[",
              runtime::this_worker->worker_id, attribute.c_str());
      for (size_t i = 0; i < runtime::NUM_NUMA_REGIONS; ++i)
         fprintf(stderr, "%s%p", i ? "," : "", r.shardBases[i]);
      fprintf(stderr, "] data=%p\n", r.data);
#endif
   }
#elif defined(NUMA_ALLOC)
   if (scan.rel.hasNumaReplicas) {
      size_t region = runtime::regionOf(runtime::this_worker->worker_id);
      r.data = scan.rel.numaReplicas[region].columns[attribute];
#ifdef NUMA_DEBUG
      fprintf(stderr, "worker %zu region %zu col %s data=%p numa_replica=%p\n",
              runtime::this_worker->worker_id, region,
              attribute.c_str(), attr.data(), r.data);
#endif
   } else {
      r.data = attr.data();
   }
#else
   r.data = attr.data();
#endif

   r.scan = &scan.scan;
   r.attribute = attribute;
   r.rel = &scan.rel;
   return r;
}

QueryBuilder::DS QueryBuilder::Value(void* data) {
   DS r;
   r.buf = DataStorage::BufferSpec::Value;
   r.data = data;
   return r;
}

void QueryBuilder::pushOperator(std::unique_ptr<Operator>&& op) {
   operatorStack.push(move(op));
}

std::unique_ptr<Operator> QueryBuilder::popOperator() {
   auto el = move(operatorStack.top());
   operatorStack.pop();
   return el;
}

void QueryBuilder::DataStorage::registerDS(void** location) {
   if (buf == DataStorage::BufferSpec::Column) {
      assert(location);
      assert(scan);
      assert(dataSize);
#ifdef NUMA_SHARD
      scan->addConsumer(location, dataSize, shardBases);
#else
      scan->addConsumer(location, dataSize);
#endif
   }
}

void QueryBuilder::DataStorage::registerDS(pos_t** location) {
   registerDS(reinterpret_cast<void**>(location));
}

QueryBuilder::DataStorage::operator void*() const { return data; }
QueryBuilder::DataStorage::operator pos_t*() const {
   return reinterpret_cast<pos_t*>(data);
}

QueryBuilder::ExpressionBuilder&
QueryBuilder::ExpressionBuilder::addOp(primitives::F1 op, DS a) {
#ifdef VW_SEL_COMPOUND
   checkUnwritten({}, &a);
   flushHeldSel();
#endif
#ifdef VW_PROJ_COMPOUND
   flushHeld();
#endif
   auto f1 = make_unique<F1_Op>(a, op);
   a.registerDS(&f1->input);
   expression->ops.push_back(move(f1));
   return *this;
}

QueryBuilder::ExpressionBuilder&
QueryBuilder::ExpressionBuilder::addOp(primitives::F2 op, DS a, DS b) {
#ifdef VW_SEL_COMPOUND
   checkUnwritten({&b}, &a);
   flushHeldSel();
#endif
#ifdef VW_PROJ_COMPOUND
   flushHeld();
#endif
   auto f2 = make_unique<F2_Op>(a, b, op);
   a.registerDS(&f2->input);
   b.registerDS(&f2->param1);
   expression->ops.push_back(move(f2));
   return *this;
}

QueryBuilder::ExpressionBuilder&
QueryBuilder::ExpressionBuilder::addOp(primitives::F3 op, DS a, DS b, DS c) {
#ifdef VW_SEL_COMPOUND
   checkUnwritten({&b, &c}, &a);
   primitives::between::Desc sdesc;
   if (primitives::between::describe((const void*)op, sdesc)) {
      assert(!sdesc.selInput);
#ifdef VW_PROJ_COMPOUND
      flushHeld();
#endif
      holdOrFuseSel({sdesc, (const void*)op, DS(), a, b, c});
      return *this;
   }
   flushHeldSel();
#endif
#ifdef VW_PROJ_COMPOUND
   primitives::compound::Desc desc;
   if (primitives::compound::describe((const void*)op, desc)) {
      holdOrFuse({desc, (const void*)op, DS(), a, b, c});
      return *this;
   }
   flushHeld();
#endif
   auto f3 = make_unique<F3_Op>(a, b, c, op);
   a.registerDS(&f3->outputSelectionV);
   b.registerDS(&f3->param1);
   c.registerDS(&f3->param2);
   expression->ops.push_back(move(f3));
   return *this;
}
QueryBuilder::ExpressionBuilder&
QueryBuilder::ExpressionBuilder::addOp(primitives::F4 op, DS a, DS b, DS c,
                                       DS d) {
#ifdef VW_SEL_COMPOUND
   checkUnwritten({&a, &c, &d}, &b);
   primitives::between::Desc sdesc;
   if (primitives::between::describe((const void*)op, sdesc)) {
      assert(sdesc.selInput);
#ifdef VW_PROJ_COMPOUND
      flushHeld();
#endif
      holdOrFuseSel({sdesc, (const void*)op, a, b, c, d});
      return *this;
   }
   flushHeldSel();
#endif
#ifdef VW_PROJ_COMPOUND
   primitives::compound::Desc desc;
   if (primitives::compound::describe((const void*)op, desc)) {
      holdOrFuse({desc, (const void*)op, a, b, c, d});
      return *this;
   }
   flushHeld();
#endif
   auto f4 = make_unique<F4_Op>(a, b, c, d, op);
   a.registerDS(&f4->inputSelectionV);
   b.registerDS(&f4->outputSelectionV);
   c.registerDS(&f4->param1);
   d.registerDS(&f4->param2);
   expression->ops.push_back(move(f4));
   return *this;
}
QueryBuilder::ExpressionBuilder::
operator std::unique_ptr<vectorwise::Expression>() {
#ifdef VW_SEL_COMPOUND
   flushHeldSel();
#endif
#ifdef VW_PROJ_COMPOUND
   flushHeld();
#endif
   return move(expression);
}

QueryBuilder::ExpressionBuilder::
operator std::unique_ptr<vectorwise::Aggregates>() {
#ifdef VW_SEL_COMPOUND
   flushHeldSel();
#endif
#ifdef VW_PROJ_COMPOUND
   flushHeld();
#endif
   auto r = make_unique<vectorwise::Aggregates>();
   r->ops = move(expression->ops);
   return r;
}

#ifdef VW_PROJ_COMPOUND
void QueryBuilder::ExpressionBuilder::flushHeld() {
   if (!held) return;
   auto& h = *held;
   if (h.desc.selInput) {
      auto f4 = make_unique<F4_Op>(h.sel, h.out, h.p1, h.p2,
                                   (primitives::F4)h.prim);
      h.sel.registerDS(&f4->inputSelectionV);
      h.out.registerDS(&f4->outputSelectionV);
      h.p1.registerDS(&f4->param1);
      h.p2.registerDS(&f4->param2);
      expression->ops.push_back(move(f4));
   } else {
      auto f3 = make_unique<F3_Op>(h.out, h.p1, h.p2, (primitives::F3)h.prim);
      h.out.registerDS(&f3->outputSelectionV);
      h.p1.registerDS(&f3->param1);
      h.p2.registerDS(&f3->param2);
      expression->ops.push_back(move(f3));
   }
   held.reset();
}

void QueryBuilder::ExpressionBuilder::holdOrFuse(const HeldProjection& next) {
   if (held && fuse(*held, next)) {
      held.reset(); // pairs: the compound is not chained again
      return;
   }
   flushHeld();
   held = next;
}

/// first's result feeds second: build one CompoundOp for both if second
/// reads that result densely, their selections (if any) are the same
/// Buffer, and no output aliases an input; decided from the plan only
bool QueryBuilder::ExpressionBuilder::fuse(const HeldProjection& first,
                                           const HeldProjection& second) {
   using namespace primitives::compound;
   auto same = [](const DS& x, const DS& y) {
      return x.buf != DS::BufferSpec::None && x.buf == y.buf && x.data == y.data;
   };
   const DS& mid = first.out;
   if (mid.buf != DS::BufferSpec::Buffer ||
       second.out.buf != DS::BufferSpec::Buffer)
      return false;
   const bool p1Mid = second.desc.a == Col && same(second.p1, mid);
   const bool p2Mid = second.desc.b == Col && same(second.p2, mid);
   if (p1Mid == p2Mid) return false; // second does not chain, or reads it twice
   DS c = p1Mid ? second.p2 : second.p1;
   const Form cForm = p1Mid ? second.desc.b : second.desc.a;
   bool cLeft = p2Mid;
   if (first.desc.selInput && second.desc.selInput &&
       !same(first.sel, second.sel))
      return false;
   const DS& sel = first.desc.selInput ? first.sel : second.sel;
   if ((first.desc.selInput || second.desc.selInput) &&
       sel.buf != DS::BufferSpec::Buffer)
      return false;
   using Ins = std::initializer_list<const DS*>;
   for (const DS* in : Ins{&first.p1, &first.p2, &c, &mid})
      if (same(*in, second.out)) return false;
   for (const DS* in : Ins{&first.p1, &first.p2, &c})
      if (same(*in, mid)) return false;
   // canonical operand order (the kernel table holds only these)
   Form a = first.desc.a, b = first.desc.b;
   DS pa = first.p1, pb = first.p2;
   if (commutative(first.desc.op) && a > b) {
      std::swap(a, b);
      std::swap(pa, pb);
   }
   if (commutative(second.desc.op)) cLeft = false;
   auto k = kernel(first.desc.op, a, b, second.desc.op, cForm, cLeft);
   if (!k) return false;
   auto op = make_unique<CompoundOp>();
   op->kernel = k;
   op->sel = sel.data;
   op->mid = mid.data;
   op->out = second.out.data;
   op->a = pa.data;
   op->b = pb.data;
   op->c = c.data;
   pa.registerDS(&op->a);
   pb.registerDS(&op->b);
   c.registerDS(&op->c);
   expression->ops.push_back(move(op));
   return true;
}
#endif

#ifdef VW_SEL_COMPOUND
void QueryBuilder::ExpressionBuilder::flushHeldSel() {
   if (!heldSel) return;
   auto& h = *heldSel;
   if (h.desc.selInput) {
      auto f4 = make_unique<F4_Op>(h.sel, h.out, h.col, h.val,
                                   (primitives::F4)h.prim);
      h.sel.registerDS(&f4->inputSelectionV);
      h.out.registerDS(&f4->outputSelectionV);
      h.col.registerDS(&f4->param1);
      h.val.registerDS(&f4->param2);
      expression->ops.push_back(move(f4));
   } else {
      auto f3 = make_unique<F3_Op>(h.out, h.col, h.val, (primitives::F3)h.prim);
      h.out.registerDS(&f3->outputSelectionV);
      h.col.registerDS(&f3->param1);
      h.val.registerDS(&f3->param2);
      expression->ops.push_back(move(f3));
   }
   heldSel.reset();
}

void QueryBuilder::ExpressionBuilder::holdOrFuseSel(const HeldSelection& next) {
   if (heldSel && fuseSel(*heldSel, next)) {
      heldSel.reset(); // pairs: the range is not chained again
      return;
   }
   flushHeldSel();
   heldSel = next;
}

void QueryBuilder::ExpressionBuilder::checkUnwritten(
    std::initializer_list<const DS*> reads, const DS* write) {
   if (!unwrittenSel) return;
   for (const DS* r : reads)
      if (r->buf == DS::BufferSpec::Buffer && r->data == unwrittenSel)
         throw std::runtime_error("VW_SEL_COMPOUND: an op reads the selection "
                                  "between a fused range pair");
   if (write && write->buf == DS::BufferSpec::Buffer &&
       write->data == unwrittenSel)
      unwrittenSel = nullptr;
}

/// first and second bound the same column from both sides and second reads
/// first's output selection: build one BetweenOp for both; decided from the
/// plan only. second's output may be first's input selection (the kernels
/// write behind what they read); first's output is not written.
bool QueryBuilder::ExpressionBuilder::fuseSel(const HeldSelection& first,
                                              const HeldSelection& second) {
   using namespace primitives::between;
   auto same = [](const DS& x, const DS& y) {
      return x.buf != DS::BufferSpec::None && x.buf == y.buf && x.data == y.data;
   };
   const DS& mid = first.out;
   if (!second.desc.selInput || mid.buf != DS::BufferSpec::Buffer ||
       second.out.buf != DS::BufferSpec::Buffer || !same(second.sel, mid))
      return false;
   if (first.desc.type != second.desc.type ||
       first.desc.upper == second.desc.upper)
      return false;
   if (first.col.buf != DS::BufferSpec::Column &&
       first.col.buf != DS::BufferSpec::Buffer)
      return false;
   if (!same(first.col, second.col) ||
       first.col.attribute != second.col.attribute)
      return false;
   if (first.val.buf != DS::BufferSpec::Value ||
       second.val.buf != DS::BufferSpec::Value)
      return false;
   if (first.desc.selInput && first.sel.buf != DS::BufferSpec::Buffer)
      return false;
   if (same(second.out, first.col)) return false;
   const HeldSelection& l = first.desc.upper ? second : first;
   const HeldSelection& h = first.desc.upper ? first : second;
   auto op = make_unique<BetweenOp>();
   op->kernel = kernel(first.desc.type, l.desc.strict, h.desc.strict,
                       first.desc.selInput);
   op->sel = first.desc.selInput ? first.sel.data : nullptr;
   op->out = second.out.data;
   DS col = first.col;
   op->col = col.data;
   op->lo = l.val.data;
   op->hi = h.val.data;
   col.registerDS(&op->col);
   expression->ops.push_back(move(op));
   unwrittenSel = same(mid, second.out) ? nullptr : mid.data;
   return true;
}
#endif

QueryBuilder::HashJoinBuilder::HashJoinBuilder(QueryBuilder& b) : base(b) {}
bool QueryBuilder::uniqueBuild(
    const std::vector<HashJoinBuilder::BuildKey>& keys) const {
   if (keys.empty()) return false;
   // one row source: every key through the same selection, which must not
   // list a row twice
   void* sel = keys.front().sel;
   for (auto& k : keys)
      if (k.sel != sel) return false;
   if (sel && repeatingSelections.count(sel)) return false;
   // a group-by's single key output
   if (keys.size() == 1 && keys[0].col.buf == DataStorage::BufferSpec::Buffer)
      return uniqueBuffers.count(keys[0].col.data) != 0;
   // columns of one relation covering its declared primary key
   const runtime::Relation* rel = keys[0].col.rel;
   if (!rel || rel->primaryKey.empty()) return false;
   for (auto& pk : rel->primaryKey) {
      bool covered = false;
      for (auto& k : keys) {
         if (k.col.buf != DataStorage::BufferSpec::Column || k.col.rel != rel)
            return false;
         covered |= k.col.attribute == pk;
      }
      if (!covered) return false;
   }
   return true;
}

QueryBuilder::HashJoinBuilder::~HashJoinBuilder() noexcept(false) {
   // derived semi join: unique build keys and no build column used means
   // each probe row matches at most one build row, so inner join == semi join
   const bool unique = base.uniqueBuild(buildKeys);
   const bool buildColumns = !join->buildGather.ops.empty();
   join->semiJoin = unique && !buildColumns;
   static const bool trace = std::getenv("VW_DISPATCH_TRACE") != nullptr;
   if (trace && runtime::this_worker->worker_id == 0)
      std::fprintf(stderr, "vw plan join %p: buildKeys=%zu uniqueBuild=%d "
                           "buildColumns=%d semi=%d asserted=%d\n",
                   static_cast<void*>(join), buildKeys.size(), int(unique),
                   int(buildColumns), int(join->semiJoin), int(semiAsserted));
   // the join's output lists a probe row more than once iff a probe row can
   // match several build rows or the probe selection already repeats rows
   const bool repeats =
       !unique ||
       (join->probeSel && base.repeatingSelections.count(join->probeSel));
   auto mark = [&](void* s) {
      if (repeats)
         base.repeatingSelections.insert(s);
      else
         base.repeatingSelections.erase(s);
   };
   mark(join->probeMatches);
   for (void* t : pushedTargets) mark(t);
   if (semiAsserted && !join->semiJoin)
      throw runtime_error(
          "HashJoin::semi(): not derivable: the build keys are not unique by "
          "declared primary keys or a group-by key, or build columns are used");
#ifdef VW_JOIN_ENTRY_PAD
   // 16/32/64: entries start on that boundary (allocations are 64-aligned),
   // so an entry's header never straddles a cache line
   join->ht_entry_size += padding(join->ht_entry_size, VW_JOIN_ENTRY_PAD);
#else
   join->ht_entry_size += padding(join->ht_entry_size, 8);
#endif
}

QueryBuilder::HashJoinBuilder
QueryBuilder::HashJoin(DS probeMatches, pos_t (Hashjoin::*joinFun)()) {
   HashJoinBuilder b(*this);
   auto nr = nextOpNr();
   auto& s = operatorState.get<Hashjoin::Shared>(nr);
   auto join = make_unique<Hashjoin>(s);
   join->followupIds = reinterpret_cast<decltype(join->followupIds)>(
       vecs.getPlus1(sizeof(*join->followupIds)));
   join->followupEntries = reinterpret_cast<decltype(join->followupEntries)>(
       vecs.getPlus1(sizeof(*join->followupEntries)));
   join->followupBufferSize = vecs.getVecSize() + 1;
   b.join = join.get();
   b.join->join = joinFun;
#ifdef VW_JOIN_SLIM_HEADER
   // join entries only use EntryHeader::next and ::hash; the group pointer
   // VW_GROUP_AGGR appends belongs to HashGroup, so the payload starts after
   // hash (== sizeof(EntryHeader) without VW_GROUP_AGGR)
   b.join->ht_entry_size = offsetof(runtime::Hashmap::EntryHeader, hash) +
                           sizeof(runtime::Hashmap::hash_t);
#else
   b.join->ht_entry_size = sizeof(runtime::Hashmap::EntryHeader);
#endif
   b.join->batchSize = vecs.getVecSize();
   b.join->buildMatches = static_cast<runtime::Hashmap::EntryHeader**>(
       vecs.get(sizeof(runtime::Hashmap::EntryHeader*)));
   b.join->probeMatches = probeMatches;
   b.buildHashBuffer = vecs.get(sizeof(runtime::Hashmap::hash_t));
   b.probeHashBuffer = vecs.get(sizeof(runtime::Hashmap::hash_t));

   auto scatter_hash = make_unique<FScatterOp>(
       primitives::scatter_hash_t_col, b.buildHashBuffer,
       reinterpret_cast<void**>(&b.join->scatterStart), &b.join->ht_entry_size,
       offsetof(runtime::Hashmap::EntryHeader, hash));
   b.join->buildScatter += move(scatter_hash);
   b.join->right = popOperator();
   b.join->left = popOperator();
   pushOperator(move(join));
   return b;
}

QueryBuilder::HashJoinBuilder&
QueryBuilder::HashJoinBuilder::addBuildKey(DS col, primitives::F2 hash,
                                           primitives::FScatter scatter) {
   buildKeys.push_back({col, nullptr});

#ifdef VW_JOIN_ALIGN_FIELDS
   join->ht_entry_size += padding(join->ht_entry_size, joinFieldAlign(col.dataSize));
#endif
   auto entryOffset = join->ht_entry_size;
   keyOffsets.push_back(entryOffset);
   join->ht_entry_size += col.dataSize;
#ifdef VW_JOIN_SEMI
   ++join->semiBuildKeys;
   join->semiKeyOffset = entryOffset;
   if (!(col.dataSize == 4 && scatter == primitives::scatter_int32_t_col))
      join->semiOk = false;
#endif

   // create hash primitive for build side
   auto hash_build = make_unique<F2_Op>(buildHashBuffer, col, hash);
   col.registerDS(&hash_build->param1);
   join->buildHash.ops.push_back(move(hash_build));

   // build scatter
   auto scatter_build = make_unique<FScatterOp>(
       scatter, col, reinterpret_cast<void**>(&join->scatterStart),
       &join->ht_entry_size, entryOffset);
   col.registerDS(&scatter_build->get<0>());
   join->buildScatter += move(scatter_build);
   return *this;
}

QueryBuilder::HashJoinBuilder&
QueryBuilder::HashJoinBuilder::addBuildKey(DS col, DS sel, primitives::F3 hash,
                                           primitives::FScatterSel scatter) {
   buildKeys.push_back({col, sel.data});

#ifdef VW_JOIN_ALIGN_FIELDS
   join->ht_entry_size += padding(join->ht_entry_size, joinFieldAlign(col.dataSize));
#endif
   auto entryOffset = join->ht_entry_size;
   keyOffsets.push_back(entryOffset);
   join->ht_entry_size += col.dataSize;
#ifdef VW_JOIN_SEMI
   ++join->semiBuildKeys;
   join->semiKeyOffset = entryOffset;
   if (!(col.dataSize == 4 && scatter == primitives::scatter_sel_int32_t_col))
      join->semiOk = false;
#endif

   // create hash primitive for build side
   auto hash_build = make_unique<F3_Op>(sel, buildHashBuffer, col, hash);
   sel.registerDS(&hash_build->outputSelectionV);
   col.registerDS(&hash_build->param2);
   join->buildHash.ops.push_back(move(hash_build));

   // build scatter
   auto scatter_build = make_unique<FScatterSelOp>(
       scatter, sel, col, reinterpret_cast<void**>(&join->scatterStart),
       &join->ht_entry_size, entryOffset);
   col.registerDS(&scatter_build->get<1>());
   join->buildScatter += move(scatter_build);
   return *this;
}

QueryBuilder::HashJoinBuilder&
QueryBuilder::HashJoinBuilder::addProbeKey(DS col, primitives::F2 hash,
                                           primitives::EQCheck eq) {
   if (probeHasSelection)
      throw runtime_error("Probe key without selection vector was added, but "
                          "join uses selection vector");
   auto entryOffset = keyOffsets.front();
   keyOffsets.pop_front();

   // create hash primitive for probe side
   auto hash_probe = make_unique<F2_Op>(probeHashBuffer, col, hash);
   col.registerDS(&hash_probe->param1);
#ifdef VW_JOIN_SEMI
   if (join->probeHash.ops.empty() && hash == primitives::hash_int32_t_col &&
       eq == primitives::keys_equal_int32_t_col)
      join->semiProbeDense = hash_probe.get();
   else
      join->semiOk = false;
#endif
#ifdef VW_JOIN_FUSED_PROBE
   if (join->probeHash.ops.empty() && hash == primitives::hash_int32_t_col)
      join->fusedDense = hash_probe.get();
   else
      join->fusedOk = false;
#endif
   join->probeHash.ops.push_back(move(hash_probe));
   join->probeHashes =
       reinterpret_cast<runtime::Hashmap::hash_t*>(probeHashBuffer);

   // key equality
   auto keyEq = make_unique<EqualityCheck>(
       eq, (void**)join->buildMatches, entryOffset, join->probeMatches, col);
   col.registerDS(&keyEq->probeData);
   join->keyEquality.ops.push_back(move(keyEq));

   return *this;
}

QueryBuilder::HashJoinBuilder&
QueryBuilder::HashJoinBuilder::addProbeKey(DS col, DS sel, primitives::F3 hash,
                                           primitives::EQCheck eq) {
   if (!probeHasSelection)
      throw runtime_error("Probe key with selection vector was added, but "
                          "join doesn't use selection vector");
   auto entryOffset = keyOffsets.front();
   keyOffsets.pop_front();

   // create hash primitive for probe side
   auto hash_probe = make_unique<F3_Op>(sel, probeHashBuffer, col, hash);
   sel.registerDS(&hash_probe->outputSelectionV);
   col.registerDS(&hash_probe->param2);
#ifdef VW_JOIN_SEMI
   if (join->probeHash.ops.empty() && hash == primitives::hash_sel_int32_t_col &&
       eq == primitives::keys_equal_int32_t_col)
      join->semiProbeSel = hash_probe.get();
   else
      join->semiOk = false;
#endif
#ifdef VW_JOIN_FUSED_PROBE
   if (join->probeHash.ops.empty() && hash == primitives::hash_sel_int32_t_col)
      join->fusedSel = hash_probe.get();
   else
      join->fusedOk = false;
#endif
   join->probeHash.ops.push_back(move(hash_probe));
   join->probeHashes =
       reinterpret_cast<runtime::Hashmap::hash_t*>(probeHashBuffer);

   // key equality
   auto keyEq = make_unique<EqualityCheck>(
       eq, (void**)join->buildMatches, entryOffset, join->probeMatches, col);
   col.registerDS(&keyEq->probeData);
   join->keyEquality.ops.push_back(move(keyEq));

   return *this;
}

QueryBuilder::HashJoinBuilder&
QueryBuilder::HashJoinBuilder::addProbeKey(DS col, DS sel, primitives::F3 hash,
                                           DS selEq, primitives::EQCheck eq) {
   auto entryOffset = keyOffsets.front();
   keyOffsets.pop_front();

   // create hash primitive for probe side
   auto hash_probe = make_unique<F3_Op>(sel, probeHashBuffer, col, hash);
   sel.registerDS(&hash_probe->outputSelectionV);
   col.registerDS(&hash_probe->param2);
#ifdef VW_JOIN_SEMI
   join->semiOk = false; // key equality through a separate selection
#endif
#ifdef VW_JOIN_FUSED_PROBE
   if (join->probeHash.ops.empty() && hash == primitives::hash_sel_int32_t_col)
      join->fusedSel = hash_probe.get();
   else
      join->fusedOk = false;
#endif
   join->probeHash.ops.push_back(move(hash_probe));
   join->probeHashes =
       reinterpret_cast<runtime::Hashmap::hash_t*>(probeHashBuffer);

   // key equality
   auto keyEq = make_unique<EqualityCheck>(eq, (void**)join->buildMatches,
                                           entryOffset, selEq, col);
   selEq.registerDS((void**)&keyEq->probeIdxs);
   col.registerDS(&keyEq->probeData);
   join->keyEquality.ops.push_back(move(keyEq));

   return *this;
}

QueryBuilder::HashJoinBuilder& QueryBuilder::HashJoinBuilder::addBuildValue(
    DS source, primitives::FScatter scatter, DS target,
    primitives::FGather gather) {
#ifdef VW_JOIN_ALIGN_FIELDS
   join->ht_entry_size += padding(join->ht_entry_size, joinFieldAlign(source.dataSize));
#endif
   auto entryOffset = join->ht_entry_size;
   join->ht_entry_size += source.dataSize;

   // build scatter
   auto scatter_build = make_unique<FScatterOp>(
       scatter, source, reinterpret_cast<void**>(&join->scatterStart),
       &join->ht_entry_size, entryOffset);
   source.registerDS(&scatter_build->get<0>());
   join->buildScatter += move(scatter_build);
   // gather
   auto gather_build = make_unique<GatherOpCol>(
       gather, (void**)join->buildMatches, entryOffset, target);
   join->buildGather.ops.push_back(move(gather_build));
   return *this;
}

QueryBuilder::HashJoinBuilder& QueryBuilder::HashJoinBuilder::addBuildValue(
    DS source, DS sel, primitives::FScatterSel scatter, DS target,
    primitives::FGather gather) {

#ifdef VW_JOIN_ALIGN_FIELDS
   join->ht_entry_size += padding(join->ht_entry_size, joinFieldAlign(source.dataSize));
#endif
   auto entryOffset = join->ht_entry_size;
   join->ht_entry_size += source.dataSize;

   // build scatter
   auto scatter_build = make_unique<FScatterSelOp>(
       scatter, sel, source, reinterpret_cast<void**>(&join->scatterStart),
       &join->ht_entry_size, entryOffset);
   source.registerDS(&scatter_build->get<1>());
   join->buildScatter += move(scatter_build);
   // gather
   auto gather_build = make_unique<GatherOpCol>(
       gather, (void**)join->buildMatches, entryOffset, target);
   join->buildGather.ops.push_back(move(gather_build));
   return *this;
}

QueryBuilder::HashJoinBuilder&
QueryBuilder::HashJoinBuilder::setProbeSelVector(DS sel,
                                                 pos_t (Hashjoin::*joinFun)()) {
   if (join->probeHash.ops.size())
      throw runtime_error("Probe selection vector was added when probe keys "
                          "were already present");
   join->probeSel = sel;
   join->join = joinFun;
   probeHasSelection = true;
   return *this;
}

QueryBuilder::HashJoinBuilder&
QueryBuilder::HashJoinBuilder::pushProbeSelVector(DS sel, DS target) {
   pushedTargets.push_back(target.data);
   if (probeHasSelection)
      throw runtime_error("Pushing a probe selection vector is in conflict "
                          "with first setting a probe selection vector.");
   // add lookup to keys_equal
   auto lookup = move(base.Expression().addOp(
       primitives::lookup_sel, target, base.Value(join->probeMatches), sel));
   join->keyEquality.ops.push_back(move(lookup.expression->ops.back()));
   return *this;
}

QueryBuilder::HashJoinBuilder& QueryBuilder::HashJoinBuilder::semi() {
   semiAsserted = true; // checked in ~HashJoinBuilder
   return *this;
}

QueryBuilder::HashGroupBuilder::HashGroupBuilder(QueryBuilder& b) : base(b) {}

QueryBuilder::HashGroupBuilder QueryBuilder::HashGroup() {
   HashGroupBuilder b(*this);
   auto nr = nextOpNr();
   auto& s = operatorState.get<HashGroup::Shared>(nr);
   auto gr = make_unique<class HashGroup>(s);
   b.group = gr.get();
   gr->vecSize = vecs.getVecSize();
   gr->groupStore.setSource(&runtime::this_worker->allocator);

   auto& op = *gr;
   op.groupHt =
       make_unique<runtime::HashmapSmall<pos_t, pos_t>>(vecs.getVecSize());
   // --- set up preAggregation
   auto& local = op.preAggregation;
   local.ht_entry_size = sizeof(runtime::Hashmap::EntryHeader);
   local.groupHashes = static_cast<runtime::Hashmap::hash_t*>(
       vecs.get(8 /*sizeof(runtime::Hashmap::hash_t)*/));
   local.htMatches = static_cast<runtime::Hashmap::EntryHeader**>(
       vecs.get(sizeof(runtime::Hashmap::EntryHeader*)));
   local.groupsFound = static_cast<pos_t*>(vecs.get(sizeof(pos_t)));
   local.groupsNotFound =
       reinterpret_cast<SizeBuffer<pos_t>*>(vecs.getSizeBuffer(sizeof(pos_t)));
   local.keysNEq =
       reinterpret_cast<SizeBuffer<pos_t>*>(vecs.getSizeBuffer(sizeof(pos_t)));
   local.partitionEndsIn = static_cast<pos_t*>(vecs.get(sizeof(pos_t)));
   local.partitionEndsOut = static_cast<pos_t*>(vecs.get(sizeof(pos_t)));
   // set input for partitioning to groupsNotFound so that output of lookup is
   // transferred to partitioning
   local.unpartitionedRows = local.groupsNotFound->data();
   local.partitionedRows = static_cast<pos_t*>(vecs.get(sizeof(pos_t)));
   local.groupRepresentatives = static_cast<pos_t*>(vecs.get(sizeof(pos_t)));

   b.localLookup.partitionEndsIn = local.partitionEndsIn;
   b.localLookup.partitionEndsOut = local.partitionEndsOut;
   b.localLookup.unpartitionedRows = local.unpartitionedRows;
   b.localLookup.partitionedRows = local.partitionedRows;

   // --- set up global aggregation
   auto& global = op.globalAggregation;
   global.ht_entry_size = sizeof(runtime::Hashmap::EntryHeader);
   global.groupHashes = local.groupHashes;
   global.htMatches = local.htMatches;
   global.groupsFound = local.groupsFound;
   global.groupsNotFound = local.groupsNotFound;
   global.keysNEq = local.keysNEq;
   global.partitionEndsIn = local.partitionEndsIn;
   global.partitionEndsOut = local.partitionEndsOut;
   // set input for partitioning to groupsNotFound so that output of lookup is
   // transferred to partitioning
   global.unpartitionedRows = global.groupsNotFound->data();
   global.partitionedRows = local.partitionedRows;
   global.groupRepresentatives = local.groupRepresentatives;

   // buffers are shared with local lookups buffers, because local aggregation
   // and global aggregation never work at the same time
   b.globalLookup.partitionEndsIn = local.partitionEndsIn;
   b.globalLookup.partitionEndsOut = local.partitionEndsOut;
   b.globalLookup.unpartitionedRows = local.unpartitionedRows;
   b.globalLookup.partitionedRows = local.partitionedRows;

   // scatter hash
   auto scatter_build = make_unique<FScatterSelOp>(
       primitives::scatter_sel_hash_t_col, Value(local.groupRepresentatives),
       Value(local.groupHashes), reinterpret_cast<void**>(&local.scatterStart),
       &local.ht_entry_size, offsetof(runtime::Hashmap::EntryHeader, hash));
   local.buildScatter += move(scatter_build);

   auto scatter_build_global = make_unique<FScatterSelRowOp>(
       primitives::scatter_sel_row_hash_t_col,
       Value(global.groupRepresentatives), &global.rowData, &global.rowSize, 0,
       reinterpret_cast<void**>(&global.scatterStart), &global.ht_entry_size,
       offsetof(runtime::Hashmap::EntryHeader, hash));
   global.buildScatter += move(scatter_build_global);

   op.child = popOperator();
   pushOperator(move(gr));
   return b;
}

#ifdef VW_GROUP_HAVING
QueryBuilder::HashGroupBuilder&
QueryBuilder::HashGroupBuilder::having(DS input,
                                       std::unique_ptr<vectorwise::Expression>&& condition,
                                       DS selection) {
   auto& op = *group;
   if (op.havingCondition)
      throw runtime_error("HashGroup: one having() per group-by; put every "
                          "conjunct in its Expression");
   auto& gathers = op.gatherGroups.ops;
   size_t idx = gathers.size();
   for (size_t i = 0; i < gathers.size(); ++i) {
      auto* g = dynamic_cast<GatherOpVal*>(gathers[i].get());
      if (g && g->target == input.data) idx = i;
   }
   if (idx == gathers.size())
      throw runtime_error("HashGroup::having: input is not an output of this group-by");
   // the condition's input: gathered for every group
   op.havingInputTarget = input.data;
   op.havingInputSize = op.gatherSizes[idx];
   op.havingInput = move(gathers[idx]);
   gathers.erase(gathers.begin() + idx);
   op.gatherSizes.erase(op.gatherSizes.begin() + idx);
   // every other output: gathered for the passing groups only
   op.havingSel = selection;
   for (size_t i = 0; i < gathers.size(); ++i) {
      auto* g = dynamic_cast<GatherOpVal*>(gathers[i].get());
      if (!g) throw runtime_error("HashGroup::having: unexpected output op");
      gathers[i] = make_unique<GatherOpValSel>(g->sourceStart, g->offset,
                                               g->struct_size, g->target,
                                               op.gatherSizes[i], op.havingSel);
   }
   op.havingCondition = move(condition);
   return *this;
}
#endif

void QueryBuilder::HashGroupBuilder::padKeys() {
   if (keysPadded) return;
   keysPadded = true;
#ifdef VW_GROUP_KEY_PAD
   // round a compound key of 3, 5..7 or 9..15 bytes up to 4, 8 or 16: such
   // keys then take HashGroup's 4/8-byte integer paths or its fixed 16-byte
   // path instead of the variable-length one. The padding bytes follow the
   // key columns in the packed key and in the entries; values come after.
   auto& op = *group;
   const uint32_t k = op.totalKeySize;
   if (op.keyColumns.size() < 2 || k >= 16) return;
   const uint32_t to = k <= 2 ? k : k <= 4 ? 4 : k <= 8 ? 8 : 16;
   if (to == k) return;
   op.keyPad = to - k;
   op.totalKeySize = to;
   op.preAggregation.ht_entry_size += op.keyPad;
   op.globalAggregation.ht_entry_size += op.keyPad;
#endif
}

QueryBuilder::HashGroupBuilder::~HashGroupBuilder() {
   padKeys();
   // a group-by's output has one row per key: a single key column is unique
   if (keyOutputs.size() == 1) base.uniqueBuffers.insert(keyOutputs.front());

   // set partitioning buffers in operator
   // This way, op will know the actual output pointers
   auto& op = *group;
   auto& local = op.preAggregation;
   auto& global = op.globalAggregation;
   local.partitionEndsOut = localLookup.partitionEndsIn;
   local.partitionedRows = localLookup.unpartitionedRows;
   global.partitionEndsOut = globalLookup.partitionEndsIn;
   global.partitionedRows = globalLookup.unpartitionedRows;

#ifdef VW_AGGR_GROUP_IDS
   // the bucket / direct paths' local group id, after the aggregates of
   // local entries only, for operators either path applies to; spilled rows
   // carry it, the global phase ignores it
   {
      bool ids = false;
#ifdef VW_AGGR_FUSED_BUCKET
      ids |= op.aggrsSimple && op.simpleAggrs.size() > 1;
#endif
#ifdef VW_AGGR_DIRECT
      ids |= op.aggrsSimple &&
             op.simpleAggrs.size() >= HashGroup::kDirectMinAggrs;
#endif
      if (ids) {
         local.ht_entry_size += padding(local.ht_entry_size, 8);
         op.groupIdOffset = local.ht_entry_size;
         local.ht_entry_size += 8;
      }
   }
#endif
   // round up ht_entry_size to next 8 aligned value
   local.ht_entry_size += padding(local.ht_entry_size, 8);
   global.ht_entry_size += padding(local.ht_entry_size, 8);

   // create spillStorage for this thread
   // use 8 * <number of workers> partitions

   // next pointer is not copied to spillStorage
   auto rowSize =
       local.ht_entry_size - sizeof(runtime::Hashmap::EntryHeader::next);
   // TODO: this seems wrong!
   auto& spill = op.shared.spillStorage.create(
       runtime::this_worker->group->size * 4, rowSize);
   op.nrPartitions = spill.getPartitions().size();
   global.rowSize = rowSize;
}

#ifdef VW_GROUP_GLOBAL_DIRECT
/// keys whose bytes are fully defined, so packed keys compare with memcmp
/// (Char<N> for N > 1 leaves the bytes after len undefined)
static bool memcmpSafeKey(primitives::NEQCheckRow eqG) {
   return eqG == primitives::keys_not_equal_row_int32_t_col ||
          eqG == primitives::keys_not_equal_row_int64_t_col ||
          eqG == primitives::keys_not_equal_row_int8_t_col ||
          eqG == primitives::keys_not_equal_row_int16_t_col ||
          eqG == primitives::keys_not_equal_row_Date_col ||
          eqG == primitives::keys_not_equal_row_hash_t_col ||
          eqG == primitives::keys_not_equal_row_Char_1_col;
}
#endif

QueryBuilder::HashGroupBuilder& QueryBuilder::HashGroupBuilder::addKey(
    DS col, primitives::F2 hash,
    /**** global aggr *****/
    primitives::NEQCheck eq, primitives::FPartitionByKey partitionByKey,
    primitives::FScatterSel scatter,
    /**** global aggr *****/
    primitives::NEQCheckRow eqG, primitives::FPartitionByKeyRow partitionByKeyG,
    primitives::FScatterSelRow scatterG,
    /**** output *****/
    primitives::FGatherVal gather, DS out) {
   keyOutputs.push_back(out.data); // unique if it is the only key
   auto& op = *this->group;
   auto& local = op.preAggregation;
   auto& global = op.globalAggregation;
   auto entryOffset = local.ht_entry_size;
   local.ht_entry_size += col.dataSize;
   global.ht_entry_size += col.dataSize;

   uint32_t colSize = static_cast<uint32_t>(col.dataSize);
   op.keyColumns.push_back({colSize, op.totalKeySize, col.data});
   auto& keyColumn = op.keyColumns.back();
   col.registerDS(&keyColumn.data);
   op.totalKeySize += colSize;

   auto partitionOffset =
       entryOffset - sizeof(runtime::Hashmap::EntryHeader::next);
#ifdef VW_GROUP_GLOBAL_DIRECT
   if (!memcmpSafeKey(eqG)) op.globalDirectOk = false;
#endif

   auto neqCheckGlobal = make_unique<NEQCheckRowOp>(
       eqG, global.groupsFound, reinterpret_cast<void**>(global.htMatches),
       &global.rowData, entryOffset, &global.rowSize, partitionOffset,
       global.keysNEq);
   global.keyEquality += move(neqCheckGlobal);

   auto partitionGlobal = make_unique<FPartitionByKeyRowOp>(
       partitionByKeyG, globalLookup.unpartitionedRows, &global.rowData, 0,
       &global.rowSize, partitionOffset, globalLookup.partitionEndsIn,
       globalLookup.partitionedRows, globalLookup.partitionEndsOut,
       op.groupHt.get());
   global.partitionKeys += move(partitionGlobal);
   // swap buffers so that next key reads output of this partition primitive
   std::swap(globalLookup.partitionEndsIn, globalLookup.partitionEndsOut);
   std::swap(globalLookup.unpartitionedRows, globalLookup.partitionedRows);

   auto scatter_build = make_unique<FScatterSelOp>(
       scatter, base.Value(local.groupRepresentatives), col,
       reinterpret_cast<void**>(&local.scatterStart), &local.ht_entry_size,
       entryOffset);
   col.registerDS(&scatter_build->get<1>());
   local.buildScatter += move(scatter_build);

   auto scatter_build_global = make_unique<FScatterSelRowOp>(
       scatterG, base.Value(global.groupRepresentatives), &global.rowData,
       &global.rowSize, partitionOffset,
       reinterpret_cast<void**>(&global.scatterStart), &global.ht_entry_size,
       entryOffset);
   global.buildScatter += move(scatter_build_global);

   auto gather_groups = make_unique<GatherOpVal>(
       gather, reinterpret_cast<void**>(global.htMatches), entryOffset,
       &global.ht_entry_size, out);
#ifdef VW_GROUP_HAVING
   if (op.havingCondition)
      throw runtime_error("HashGroup: add every key and value before having()");
   op.gatherSizes.push_back(out.dataSize);
#endif
   op.gatherGroups.ops.push_back(move(gather_groups));
   return *this;
}

QueryBuilder::HashGroupBuilder& QueryBuilder::HashGroupBuilder::addKey(
    /**** input *****/
    DS col, DS sel, primitives::F3 hash,
    /**** local aggr *****/
    primitives::NEQCheckSel eq, primitives::FPartitionByKeySel partitionByKey,
    DS selScat, primitives::FScatterSel scatter,
    /**** global aggr *****/
    primitives::NEQCheckRow eqG, primitives::FPartitionByKeyRow partitionByKeyG,
    primitives::FScatterSelRow scatterG,
    /**** output *****/
    primitives::FGatherVal gather, DS out) {
   keyOutputs.push_back(out.data); // unique if it is the only key

   auto& op = *this->group;
   auto& local = op.preAggregation;
   auto& global = op.globalAggregation;
   auto entryOffset = local.ht_entry_size;
   local.ht_entry_size += col.dataSize;
   global.ht_entry_size += col.dataSize;

   uint32_t colSize = static_cast<uint32_t>(col.dataSize);
   op.keyColumns.push_back({colSize, op.totalKeySize, col.data});
   auto& keyColumn = op.keyColumns.back();
   col.registerDS(&keyColumn.data);
   keyColumn.sel = sel;
   sel.registerDS(&keyColumn.sel);
   op.totalKeySize += colSize;
   if (op.selVec == nullptr) {
      op.selVec = sel;
      sel.registerDS(&op.selVec);
   }

   auto partitionOffset =
       entryOffset - sizeof(runtime::Hashmap::EntryHeader::next);
#ifdef VW_GROUP_GLOBAL_DIRECT
   if (!memcmpSafeKey(eqG)) op.globalDirectOk = false;
#endif

   auto neqCheckGlobal = make_unique<NEQCheckRowOp>(
       eqG, global.groupsFound, reinterpret_cast<void**>(global.htMatches),
       &global.rowData, entryOffset, &global.rowSize, partitionOffset,
       global.keysNEq);
   global.keyEquality += move(neqCheckGlobal);

   auto partitionGlobal = make_unique<FPartitionByKeyRowOp>(
       partitionByKeyG, globalLookup.unpartitionedRows, &global.rowData, 0,
       &global.rowSize, partitionOffset, globalLookup.partitionEndsIn,
       globalLookup.partitionedRows, globalLookup.partitionEndsOut,
       op.groupHt.get());
   global.partitionKeys += move(partitionGlobal);
   // swap buffers so that next key reads output of this partition primitive
   std::swap(globalLookup.partitionEndsIn, globalLookup.partitionEndsOut);
   std::swap(globalLookup.unpartitionedRows, globalLookup.partitionedRows);

   auto scatter_build = make_unique<FScatterSelOp>(
       scatter, selScat, col, reinterpret_cast<void**>(&local.scatterStart),
       &local.ht_entry_size, entryOffset);
   col.registerDS(&scatter_build->get<1>());
   local.buildScatter += move(scatter_build);

   auto scatter_build_global = make_unique<FScatterSelRowOp>(
       scatterG, base.Value(global.groupRepresentatives), &global.rowData,
       &global.rowSize, partitionOffset,
       reinterpret_cast<void**>(&global.scatterStart), &global.ht_entry_size,
       entryOffset);
   global.buildScatter += move(scatter_build_global);

   auto gather_groups = make_unique<GatherOpVal>(
       gather, reinterpret_cast<void**>(global.htMatches), entryOffset,
       &global.ht_entry_size, out);
#ifdef VW_GROUP_HAVING
   if (op.havingCondition)
      throw runtime_error("HashGroup: add every key and value before having()");
   op.gatherSizes.push_back(out.dataSize);
#endif
   op.gatherGroups.ops.push_back(move(gather_groups));
   return *this;
}

QueryBuilder::HashGroupBuilder& QueryBuilder::HashGroupBuilder::addValue(
    DS col, primitives::FAggrInit aggrInit, primitives::FAggr aggr,
    primitives::FAggrRow aggrGlobal, primitives::FGatherVal gather, DS out) {
   padKeys();

   auto& op = *this->group;
   auto& local = op.preAggregation;
   auto& global = op.globalAggregation;
   auto entryOffset = local.ht_entry_size;
   local.ht_entry_size += col.dataSize;
   global.ht_entry_size += col.dataSize;

   auto partitionOffset =
       entryOffset - sizeof(runtime::Hashmap::EntryHeader::next);

   auto aggregateInitOp = make_unique<FAggrInitOp>(
       aggrInit, reinterpret_cast<void**>(&local.scatterStart),
       &local.ht_entry_size, entryOffset);
   local.buildScatter += move(aggregateInitOp);

   auto aggregateInitGlobalOp = make_unique<FAggrInitOp>(
       aggrInit, reinterpret_cast<void**>(&global.scatterStart),
       &global.ht_entry_size, entryOffset);
   global.buildScatter += move(aggregateInitGlobalOp);

   auto aggr_op = make_unique<FAggrOp>(
       aggr, reinterpret_cast<void**>(local.htMatches), col, entryOffset);
   col.registerDS(&aggr_op->get<1>());
#ifdef VW_AGGR_LIST
   if (aggr == primitives::aggr_plus_int64_t_col)
      op.simpleAggrs.push_back(
          {HashGroup::SimpleAggr::Col, aggr_op.get(), entryOffset});
   else if (aggr == primitives::aggr_count_star)
      op.simpleAggrs.push_back(
          {HashGroup::SimpleAggr::Count, aggr_op.get(), entryOffset});
   else
      op.aggrsSimple = false;
#endif
   op.updateGroups += move(aggr_op);

   auto aggrGlobal_op = make_unique<FAggrRowOp>(
       aggrGlobal, reinterpret_cast<void**>(global.htMatches), entryOffset,
       &global.rowData, &global.rowSize, partitionOffset);
   op.updateGroupsFromPartition += move(aggrGlobal_op);

   auto gather_groups = make_unique<GatherOpVal>(
       gather, reinterpret_cast<void**>(global.htMatches), entryOffset,
       &global.ht_entry_size, out);
#ifdef VW_GROUP_HAVING
   if (op.havingCondition)
      throw runtime_error("HashGroup: add every key and value before having()");
   op.gatherSizes.push_back(out.dataSize);
#endif
   op.gatherGroups.ops.push_back(move(gather_groups));
   return *this;
}

QueryBuilder::HashGroupBuilder& QueryBuilder::HashGroupBuilder::addValue(
    DS col, DS sel, primitives::FAggrInit aggrInit, primitives::FAggrSel aggr,
    primitives::FAggrRow aggrGlobal, primitives::FGatherVal gather, DS out) {
   padKeys();

   auto& op = *this->group;
   auto& local = op.preAggregation;
   auto& global = op.globalAggregation;
   auto entryOffset = local.ht_entry_size;
   local.ht_entry_size += col.dataSize;
   global.ht_entry_size += col.dataSize;

   auto partitionOffset =
       entryOffset - sizeof(runtime::Hashmap::EntryHeader::next);

   auto aggregateInitOp = make_unique<FAggrInitOp>(
       aggrInit, reinterpret_cast<void**>(&local.scatterStart),
       &local.ht_entry_size, entryOffset);
   local.buildScatter += move(aggregateInitOp);

   auto aggregateInitGlobalOp = make_unique<FAggrInitOp>(
       aggrInit, reinterpret_cast<void**>(&global.scatterStart),
       &global.ht_entry_size, entryOffset);
   global.buildScatter += move(aggregateInitGlobalOp);

   auto aggr_op = make_unique<FAggrSelOp>(
       aggr, reinterpret_cast<void**>(local.htMatches), sel, col, entryOffset);
   sel.registerDS(&aggr_op->get<1>());
   col.registerDS(&aggr_op->get<2>());
#ifdef VW_AGGR_LIST
   if (aggr == primitives::aggr_sel_plus_int64_t_col) {
      op.simpleAggrs.push_back(
          {HashGroup::SimpleAggr::SelCol, aggr_op.get(), entryOffset});
#ifdef VW_AGGR_KINDS
      // the selection vector's identity, fixed by the plan (a Buffer's
      // address is set at build time; only Column pointers move per morsel)
      op.simpleAggrs.back().sel =
          sel.buf == DS::BufferSpec::Buffer ? sel.data : nullptr;
#endif
   } else
      op.aggrsSimple = false;
#endif
   op.updateGroups += move(aggr_op);

   auto aggrGlobal_op = make_unique<FAggrRowOp>(
       aggrGlobal, reinterpret_cast<void**>(global.htMatches), entryOffset,
       &global.rowData, &global.rowSize, partitionOffset);
   op.updateGroupsFromPartition += move(aggrGlobal_op);

   auto gather_groups = make_unique<GatherOpVal>(
       gather, reinterpret_cast<void**>(global.htMatches), entryOffset,
       &global.ht_entry_size, out);
#ifdef VW_GROUP_HAVING
   if (op.havingCondition)
      throw runtime_error("HashGroup: add every key and value before having()");
   op.gatherSizes.push_back(out.dataSize);
#endif
   op.gatherGroups.ops.push_back(move(gather_groups));
   return *this;
}

QueryBuilder::HashGroupBuilder&
QueryBuilder::HashGroupBuilder::pushKeySelVec(DS sel, DS outBuf) {
   // add lookup to keys_equal
   auto lookup = move(base.Expression().addOp(
       primitives::lookup_sel, outBuf,
       base.Value(group->preAggregation.groupRepresentatives), sel));
   group->preAggregation.buildScatter += move(lookup);
   return *this;
}

QueryBuilder::HashGroupBuilder&
QueryBuilder::HashGroupBuilder::padToAlign(size_t align) {
   group->preAggregation.ht_entry_size +=
       padding(group->preAggregation.ht_entry_size, align);
   group->globalAggregation.ht_entry_size +=
       padding(group->globalAggregation.ht_entry_size, align);
   return *this;
}

} // namespace vectorwise
