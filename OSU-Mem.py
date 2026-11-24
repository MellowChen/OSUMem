import numpy as np
import hashlib
import time
import json
import copy
import argparse
from collections import defaultdict
from dataclasses import dataclass, field
from typing import List, Dict, Set, Tuple, Optional
import warnings
warnings.filterwarnings("ignore")

EMBED_DIM = 64
BUDGETS = [64, 128, 256, 512]
MID_BUDGET = 256
NUM_EPISODES = 200
TRAJ_LEN_RANGE = (150, 300)
TOKENS_PER_STEP = 15
SEED = 42

K_SIM = 5
SIM_REBUILD_PERIOD = 50
DELTA_GAP = 8
F_MIN = 2
S_MAX = 20
M_MAX = 5
OSU_SUMMARY_TOKENS = 10

TOP_K_OSUS = 8
CANDIDATES_PER_OSU = 8
EPSILON = 1e-6

SOFT_DEDUP_THRESH = 0.35
NEAR_FAR_THRESHOLD = 50

M_MAX_SWEEP = [1, 2, 3, 5, 8]

QUERY_NOISE_SCALE = 0.25

LAMBDA_NOV = 0.3

ADAPTIVE_K_DIVISOR = 10

STRUCTURAL_NOVELTY_WEIGHT = 0.4

NOVELTY_BUDGET_THRESHOLD = 192

STRUCT_DEDUP_PROXIMITY = 4

np.random.seed(SEED)

def stable_seed(key: str) -> int:
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)


@dataclass
class StepRecord:
    idx: int
    role: str
    step_type: str
    action: str
    content: str
    entities: List[str]
    tool_signature: str
    subgoal_id: int
    embedding: np.ndarray = None
    token_cost: int = 0
    is_pivotal: bool = False
    pivot_query_ids: List[int] = field(default_factory=list)

@dataclass
class SummaryItem:
    text: str
    token_cost: int
    source_type: str
    source_id: int

@dataclass
class MemoryContext:
    step_ids: List[int]
    summaries: List[SummaryItem]
    candidate_pool_overlap_ratio: float = 0.0
    semantic_dedup_skips: int = 0
    total_candidate_slots: int = 0

    total_candidate_tokens: int = 0
    slot_duplicate_tokens: int = 0
    unique_candidate_tokens: int = 0
    greedy_selected_tokens: int = 0
    sem_dedup_blocked_tokens: int = 0
    budget_overflow_tokens: int = 0
    greedy_not_reached_tokens: int = 0

    unique_candidates_in_greedy: int = 0

    candidate_overlap_ratio: float = 0.0
    soft_dedup_skips: int = 0
    total_candidates_seen: int = 0

    @property
    def total_summary_tokens(self):
        return sum(s.token_cost for s in self.summaries)

@dataclass
class OSU:
    uid: int
    view_type: str
    member_ids: List[int]
    summary_text: str
    embedding: np.ndarray = None
    summary_tokens: int = 0

@dataclass
class Episode:
    episode_id: int
    instruction: str
    steps: List[StepRecord]
    queries: List[dict]
    trajectory_length: int = 0


class SyntheticBenchmark:
    ENTITIES = [f"entity_{i}" for i in range(20)]
    TOOLS = ["search", "click", "fill_form", "compute", "verify", "navigate", "extract"]
    ROLES = ["agent", "tool", "user"]
    BOILERPLATE_ACTIONS = ["navigate", "scroll", "wait", "click_menu"]

    def __init__(self, num_episodes=NUM_EPISODES, seed=SEED):
        self.rng = np.random.RandomState(seed)
        self.num_episodes = num_episodes

    def _make_embedding(self, seed_vec, noise_scale=0.3):
        noise = self.rng.randn(EMBED_DIM) * noise_scale
        emb = seed_vec + noise
        norm = np.linalg.norm(emb)
        return emb / (norm + 1e-10)

    def _entity_basis(self, ent_id):
        rng = np.random.RandomState(stable_seed(f"ent_{ent_id}"))
        v = rng.randn(EMBED_DIM)
        return v / np.linalg.norm(v)

    def _tool_basis(self, tool_name):
        rng = np.random.RandomState(stable_seed(f"tool_{tool_name}"))
        v = rng.randn(EMBED_DIM)
        return v / np.linalg.norm(v)

    def _subgoal_basis(self, sg_id):
        rng = np.random.RandomState(stable_seed(f"sg_{sg_id}"))
        v = rng.randn(EMBED_DIM)
        return v / np.linalg.norm(v)

    def _event_basis(self, ev_id):
        rng = np.random.RandomState(stable_seed(f"event_{ev_id}"))
        v = rng.randn(EMBED_DIM)
        return v / np.linalg.norm(v)

    def generate(self) -> List[Episode]:
        return [self._generate_episode(ep_id) for ep_id in range(self.num_episodes)]

    def _generate_episode(self, ep_id) -> Episode:
        traj_len = self.rng.randint(*TRAJ_LEN_RANGE)
        n_entities = self.rng.randint(2, 5)
        ep_entities = list(self.rng.choice(self.ENTITIES, n_entities, replace=False))

        n_subgoals = self.rng.randint(2, 6)
        sg_boundaries = sorted(self.rng.choice(
            range(3, traj_len - 3),
            min(n_subgoals - 1, traj_len - 6),
            replace=False
        ))
        sg_boundaries = [0] + list(sg_boundaries) + [traj_len]

        def infer_sg(step_idx: int) -> int:
            for s in range(len(sg_boundaries) - 1):
                if sg_boundaries[s] <= step_idx < sg_boundaries[s + 1]:
                    return s
            return len(sg_boundaries) - 2

        gap_min = 50 if traj_len >= 300 else 18
        n_events = self.rng.randint(4, min(14, max(6, traj_len // 35)) + 1)

        event_step_map = {}
        event_specs = []

        for ev_id in range(n_events):
            ent = str(self.rng.choice(ep_entities))
            tool = str(self.rng.choice(self.TOOLS))
            sg = int(self.rng.randint(0, n_subgoals))

            n_occ = self.rng.randint(3, 6)
            anchors = []
            attempts = 0

            while len(anchors) < n_occ and attempts < 300:
                attempts += 1
                a = int(self.rng.randint(0, max(1, traj_len - 4)))
                if any(abs(a - x) < gap_min for x in anchors):
                    continue
                anchors.append(a)
            anchors.sort()

            evidence_positions = []
            burst_positions = []

            for a in anchors:
                burst_len = int(self.rng.randint(2, 5))
                burst = []
                for off in range(burst_len):
                    pos = a + off
                    if pos >= traj_len or pos in event_step_map:
                        break
                    burst.append(pos)

                if len(burst) < 2:
                    continue

                ev_pos = burst[len(burst) // 2]
                evidence_positions.append(ev_pos)
                burst_positions.extend(burst)

                for pos in burst:
                    event_step_map[pos] = {
                        "event_id": ev_id,
                        "entity": ent,
                        "tool": tool,
                        "subgoal": sg,
                        "is_evidence": (pos == ev_pos),
                    }

            if len(evidence_positions) >= 3:
                event_specs.append({
                    "event_id": ev_id,
                    "entity": ent,
                    "tool": tool,
                    "subgoal": sg,
                    "evidence_positions": sorted(evidence_positions),
                    "all_positions": sorted(burst_positions),
                })

        steps = []
        for i in range(traj_len):
            slot = event_step_map.get(i, None)

            if slot is not None:
                sg_id = slot["subgoal"]
                step_entities = [slot["entity"]]
                if len(ep_entities) >= 2 and self.rng.rand() < 0.25:
                    extra = str(self.rng.choice([e for e in ep_entities if e != slot["entity"]]))
                    step_entities.append(extra)

                if self.rng.rand() < 0.80:
                    action = slot["tool"]
                else:
                    action = str(self.rng.choice(self.TOOLS))

                tool_sig = f"{action}:arg_template_{self.rng.randint(0, 3)}"
                role = self.rng.choice(self.ROLES, p=[0.45, 0.40, 0.15])

                emb = np.zeros(EMBED_DIM)
                emb += self._event_basis(slot["event_id"]) * 0.55
                for ent in step_entities:
                    emb += self._entity_basis(ent) * 0.20
                emb += self._tool_basis(action) * 0.15
                emb += self._subgoal_basis(sg_id) * 0.10
                emb = self._make_embedding(emb, noise_scale=0.55)

                is_pivot = bool(slot["is_evidence"])
                content = f"Step {i}: {action}({','.join(step_entities)}) -> result_{self.rng.randint(0, 1000)}"
                content += f" [EVENT_{slot['event_id']}]"
                if is_pivot:
                    content += f" [PIVOTAL_FACT_{ep_id}_{i}]"

            else:
                sg_id = infer_sg(i)
                n_ent = 1 if self.rng.rand() > 0.3 else 2
                step_entities = list(self.rng.choice(
                    ep_entities, min(n_ent, len(ep_entities)), replace=False
                ))

                is_boilerplate = self.rng.rand() < 0.3
                if is_boilerplate:
                    action = str(self.rng.choice(self.BOILERPLATE_ACTIONS))
                    tool_sig = f"boilerplate:{action}"
                else:
                    action = str(self.rng.choice(self.TOOLS))
                    tool_sig = f"{action}:arg_template_{self.rng.randint(0, 3)}"

                role = self.rng.choice(self.ROLES, p=[0.4, 0.4, 0.2])

                emb = np.zeros(EMBED_DIM)
                for ent in step_entities:
                    emb += self._entity_basis(ent) * 0.35
                emb += self._tool_basis(action) * 0.35
                emb += self._subgoal_basis(sg_id) * 0.30
                emb = self._make_embedding(emb, noise_scale=0.45)

                is_pivot = False
                content = f"Step {i}: {action}({','.join(step_entities)}) -> result_{self.rng.randint(0, 1000)}"

            token_cost = max(5, int(self.rng.normal(TOKENS_PER_STEP, 3)))

            steps.append(StepRecord(
                idx=i, role=role,
                step_type="tool_call" if role == "tool" else "utterance",
                action=action, content=content, entities=step_entities,
                tool_signature=tool_sig, subgoal_id=sg_id,
                embedding=emb, token_cost=token_cost,
                is_pivotal=is_pivot, pivot_query_ids=[]
            ))

        usable_events = [ev for ev in event_specs if len(ev["evidence_positions"]) >= 3]
        n_queries = self.rng.randint(4, 8)
        queries = []

        for q_idx in range(n_queries):
            if not usable_events:
                break

            ev = usable_events[self.rng.randint(len(usable_events))]
            ev_positions = ev["evidence_positions"]

            n_evidence = min(int(self.rng.randint(2, 4)), len(ev_positions))
            if len(ev_positions) == n_evidence:
                evidence_ids = list(ev_positions)
            else:
                pick_idx = np.linspace(0, len(ev_positions) - 1, n_evidence).round().astype(int)
                evidence_ids = sorted({ev_positions[j] for j in pick_idx})
                while len(evidence_ids) < n_evidence:
                    evidence_ids = sorted(set(evidence_ids + [int(self.rng.choice(ev_positions))]))

            q_lo = max(evidence_ids) + max(12, traj_len // 20)
            if q_lo >= traj_len:
                continue
            query_time = int(self.rng.randint(q_lo, traj_len))

            query_seed = np.zeros(EMBED_DIM)
            query_seed += self._event_basis(ev["event_id"]) * 0.70
            query_seed += self._entity_basis(ev["entity"]) * 0.15
            query_seed += self._tool_basis(ev["tool"]) * 0.10
            query_seed += self._subgoal_basis(ev["subgoal"]) * 0.05
            query_emb = self._make_embedding(query_seed, noise_scale=QUERY_NOISE_SCALE)

            for eid in evidence_ids:
                steps[eid].pivot_query_ids.append(q_idx)

            queries.append({
                "query_id": q_idx,
                "time": query_time,
                "query_emb": query_emb,
                "evidence_ids": sorted(evidence_ids),
            })

        return Episode(ep_id, f"Task {ep_id}", steps, queries, traj_len)


def cosine_sim(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-10 or nb < 1e-10:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


class BaseMemory:
    name = "base"

    def __init__(self):
        self._raw_step_bytes = 0

    def make_fresh(self):
        return make_method(self.name)

    def build(self, steps: List[StepRecord], up_to: int):
        pass

    def retrieve(self, query_emb, budget, steps, up_to) -> MemoryContext:
        raise NotImplementedError

    def get_index_metadata_bytes(self) -> int:
        return 0

    def get_total_bytes(self, num_steps) -> int:
        shared = num_steps * (EMBED_DIM * 8 + TOKENS_PER_STEP * 4 + 80)
        return shared + self.get_index_metadata_bytes()


class NoMemory(BaseMemory):
    name = "No LT Memory"
    def retrieve(self, query_emb, budget, steps, up_to):
        return MemoryContext([], [])


class BudgetTruncatedReplay(BaseMemory):
    name = "Budget-Trunc Replay"
    def retrieve(self, query_emb, budget, steps, up_to):
        selected = []
        remaining = budget
        for i in range(up_to - 1, -1, -1):
            if steps[i].token_cost <= remaining:
                selected.append(i)
                remaining -= steps[i].token_cost
            if remaining <= 0:
                break
        return MemoryContext(selected, [])


class SlidingWindow(BaseMemory):
    name = "Sliding Window"
    def __init__(self):
        super().__init__()

    def retrieve(self, query_emb, budget, steps, up_to):
        window_size = budget // TOKENS_PER_STEP
        start = max(0, up_to - window_size)
        selected, remaining = [], budget
        for i in range(up_to - 1, start - 1, -1):
            if steps[i].token_cost <= remaining:
                selected.append(i)
                remaining -= steps[i].token_cost
        return MemoryContext(selected, [])


class PeriodicSummarization(BaseMemory):
    name = "Periodic Summary"

    def __init__(self, period=10, window=5):
        super().__init__()
        self.period = period
        self.window = window
        self.chunk_summaries = []

    def build(self, steps, up_to):
        self.chunk_summaries = []
        for start in range(0, up_to, self.period):
            end = min(start + self.period, up_to)
            chunk = steps[start:end]
            if not chunk:
                continue
            entities = set()
            actions = set()
            for s in chunk:
                entities.update(s.entities)
                actions.add(s.action)
            summary_text = (f"Steps {start}-{end-1}: "
                           f"entities=[{','.join(sorted(entities)[:3])}] "
                           f"actions=[{','.join(sorted(actions)[:3])}] "
                           f"({len(chunk)} steps)")
            emb = np.mean([s.embedding for s in chunk], axis=0)
            emb /= (np.linalg.norm(emb) + 1e-10)
            summary_tokens = max(5, sum(s.token_cost for s in chunk) // 4)
            self.chunk_summaries.append({
                "emb": emb, "text": summary_text,
                "tokens": summary_tokens,
                "range": (start, end),
                "member_ids": list(range(start, end)),
            })

    def retrieve(self, query_emb, budget, steps, up_to):
        remaining = budget
        selected_steps = []
        selected_set = set()
        summaries = []

        for i in range(up_to - 1, max(0, up_to - self.window) - 1, -1):
            if steps[i].token_cost <= remaining:
                selected_steps.append(i)
                selected_set.add(i)
                remaining -= steps[i].token_cost

        window_start = max(0, up_to - self.window)
        scored = [(cosine_sim(query_emb, cs["emb"]), cs)
                  for cs in self.chunk_summaries if cs["range"][1] <= window_start]
        scored.sort(key=lambda x: -x[0])

        for _, cs in scored:
            if remaining <= 0:
                break
            members = [(cosine_sim(query_emb, steps[sid].embedding), sid)
                       for sid in cs["member_ids"]
                       if sid < up_to and sid not in selected_set]
            members.sort(key=lambda x: -x[0])

            expanded_any = False
            for _, sid in members:
                if steps[sid].token_cost <= remaining:
                    selected_steps.append(sid)
                    selected_set.add(sid)
                    remaining -= steps[sid].token_cost
                    expanded_any = True

            if not expanded_any and cs["tokens"] <= remaining:
                summaries.append(SummaryItem(
                    text=cs["text"], token_cost=cs["tokens"],
                    source_type="periodic_summary", source_id=cs["range"][0]
                ))
                remaining -= cs["tokens"]

        return MemoryContext(selected_steps, summaries)

    def get_index_metadata_bytes(self):
        return len(self.chunk_summaries) * (EMBED_DIM * 8 + 200)


class FlatVectorRetrieval(BaseMemory):
    name = "Flat Vector"
    def retrieve(self, query_emb, budget, steps, up_to):
        scores = [(cosine_sim(query_emb, steps[i].embedding), i) for i in range(up_to)]
        scores.sort(key=lambda x: (-x[0], -x[1]))
        selected, remaining = [], budget
        for _, idx in scores:
            if steps[idx].token_cost <= remaining:
                selected.append(idx)
                remaining -= steps[idx].token_cost
            if remaining <= 0:
                break
        return MemoryContext(selected, [])


class FlatVectorMMR(BaseMemory):
    name = "Flat + MMR"
    def __init__(self, lambda_mmr=0.7, base_pool_size=40):
        super().__init__()
        self.lambda_mmr = lambda_mmr
        self.base_pool_size = base_pool_size

    def retrieve(self, query_emb, budget, steps, up_to):
        pool_size = max(self.base_pool_size, min(200, 3 * budget // TOKENS_PER_STEP))

        all_embs = np.array([steps[i].embedding for i in range(up_to)])
        q_norm = query_emb / (np.linalg.norm(query_emb) + 1e-10)
        rel_scores = all_embs @ q_norm

        top_indices = np.argsort(-rel_scores)[:pool_size]
        pool_set = set(int(x) for x in top_indices)
        pool_embs = {int(idx): all_embs[idx] for idx in top_indices}
        pool_rels = {int(idx): float(rel_scores[idx]) for idx in top_indices}
        pool_costs = {int(idx): steps[idx].token_cost for idx in top_indices}

        selected, remaining = [], budget
        sel_emb_arr = np.empty((0, EMBED_DIM))

        while pool_set and remaining > 0:
            cand_ids = np.array([idx for idx in pool_set if pool_costs[idx] <= remaining])
            if len(cand_ids) == 0:
                break
            cand_embs = np.array([pool_embs[int(i)] for i in cand_ids])
            cand_rels = np.array([pool_rels[int(i)] for i in cand_ids])

            if sel_emb_arr.shape[0] > 0:
                sim_matrix = cand_embs @ sel_emb_arr.T
                max_red = np.max(sim_matrix, axis=1)
            else:
                max_red = np.zeros(len(cand_ids))

            mmr_scores = self.lambda_mmr * cand_rels - (1 - self.lambda_mmr) * max_red
            best_pos = int(np.argmax(mmr_scores))
            best_idx = int(cand_ids[best_pos])

            pool_set.remove(best_idx)
            selected.append(best_idx)
            sel_emb_arr = np.vstack([sel_emb_arr, pool_embs[best_idx].reshape(1, -1)])
            remaining -= pool_costs[best_idx]

        return MemoryContext(selected, [])


class CoverageAwareRetrieval(BaseMemory):
    name = "Coverage-Aware"
    def __init__(self, base_pool_size=40, diversity_penalty=0.3):
        super().__init__()
        self.base_pool_size = base_pool_size
        self.diversity_penalty = diversity_penalty

    def retrieve(self, query_emb, budget, steps, up_to):
        pool_size = max(self.base_pool_size, min(200, 3 * budget // TOKENS_PER_STEP))

        all_embs = np.array([steps[i].embedding for i in range(up_to)])
        q_norm = query_emb / (np.linalg.norm(query_emb) + 1e-10)
        rel_scores = all_embs @ q_norm

        top_indices = np.argsort(-rel_scores)[:pool_size]
        pool_set = set(int(x) for x in top_indices)
        pool_embs = {int(idx): all_embs[idx] for idx in top_indices}
        pool_rels = {int(idx): float(rel_scores[idx]) for idx in top_indices}
        pool_costs = {int(idx): steps[idx].token_cost for idx in top_indices}

        selected, remaining = [], budget
        sel_emb_arr = np.empty((0, EMBED_DIM))

        while pool_set and remaining > 0:
            cand_ids = np.array([idx for idx in pool_set if pool_costs[idx] <= remaining])
            if len(cand_ids) == 0:
                break
            cand_embs = np.array([pool_embs[int(i)] for i in cand_ids])
            cand_rels = np.array([pool_rels[int(i)] for i in cand_ids])

            if sel_emb_arr.shape[0] > 0:
                sim_matrix = cand_embs @ sel_emb_arr.T
                mean_inter = np.mean(sim_matrix, axis=1)
            else:
                mean_inter = np.zeros(len(cand_ids))

            ca_scores = cand_rels - self.diversity_penalty * mean_inter
            best_pos = int(np.argmax(ca_scores))
            best_idx = int(cand_ids[best_pos])

            pool_set.remove(best_idx)
            selected.append(best_idx)
            sel_emb_arr = np.vstack([sel_emb_arr, pool_embs[best_idx].reshape(1, -1)])
            remaining -= pool_costs[best_idx]

        return MemoryContext(selected, [])


class DisjointHierarchy(BaseMemory):
    name = "Disjoint Hierarchy"

    def __init__(self, chunk_size=8):
        super().__init__()
        self.chunk_size = chunk_size
        self.chunks = []

    def build(self, steps, up_to):
        if up_to == 0:
            self.chunks = []
            return
        self.chunks = []
        i = 0
        while i < up_to:
            chunk_ids = [i]
            centroid = steps[i].embedding.copy()
            for next_i in range(i + 1, min(i + self.chunk_size * 2, up_to)):
                centroid /= (np.linalg.norm(centroid) + 1e-10)
                if cosine_sim(steps[next_i].embedding, centroid) > 0.3:
                    chunk_ids.append(next_i)
                else:
                    break
            chunk_ids = chunk_ids[:self.chunk_size]
            emb = np.mean([steps[j].embedding for j in chunk_ids], axis=0)
            emb /= (np.linalg.norm(emb) + 1e-10)

            entities = set()
            for j in chunk_ids:
                entities.update(steps[j].entities)
            summary_text = (f"Chunk[{chunk_ids[0]}-{chunk_ids[-1]}]: "
                           f"ents=[{','.join(sorted(entities)[:3])}] "
                           f"({len(chunk_ids)} steps)")
            summary_tokens = max(4, len(chunk_ids) * 2)

            self.chunks.append({
                "member_ids": chunk_ids, "embedding": emb,
                "summary_text": summary_text, "summary_tokens": summary_tokens
            })
            i += len(chunk_ids)

    def retrieve(self, query_emb, budget, steps, up_to):
        if not self.chunks:
            return MemoryContext([], [])

        scored = [(cosine_sim(query_emb, c["embedding"]), idx, c)
                  for idx, c in enumerate(self.chunks)]
        scored.sort(key=lambda x: -x[0])

        selected, summaries, remaining = [], [], budget

        for _, _, chunk in scored:
            if remaining <= 0:
                break
            member_scores = [(cosine_sim(query_emb, steps[j].embedding), j)
                             for j in chunk["member_ids"] if j < up_to]
            member_scores.sort(key=lambda x: -x[0])

            added_any = False
            for _, idx in member_scores:
                if steps[idx].token_cost <= remaining:
                    selected.append(idx)
                    remaining -= steps[idx].token_cost
                    added_any = True

            if not added_any and chunk["summary_tokens"] <= remaining:
                summaries.append(SummaryItem(
                    text=chunk["summary_text"],
                    token_cost=chunk["summary_tokens"],
                    source_type="chunk_summary", source_id=chunk["member_ids"][0]
                ))
                remaining -= chunk["summary_tokens"]

        return MemoryContext(selected, summaries)

    def get_index_metadata_bytes(self):
        return len(self.chunks) * (EMBED_DIM * 8 + 200)


class TreeStyleAbstraction(BaseMemory):
    name = "Tree Abstraction"

    def __init__(self, branching=4, merge_thresh=0.25, max_chunk=12):
        super().__init__()
        self.branching = branching
        self.merge_thresh = merge_thresh
        self.max_chunk = max_chunk
        self.level1 = []
        self.level2 = []

    def _make_l1_node(self, ids, steps):
        emb = np.mean([steps[i].embedding for i in ids], axis=0)
        emb /= (np.linalg.norm(emb) + 1e-10)
        ents = set()
        for i in ids:
            ents.update(steps[i].entities)
        return {
            "ids": ids, "embedding": emb,
            "summary": f"L1[{ids[0]}-{ids[-1]}] ents=[{','.join(sorted(ents)[:3])}]",
            "summary_tokens": max(4, len(ids)),
        }

    def build(self, steps, up_to):
        if up_to == 0:
            self.level1, self.level2 = [], []
            return

        clusters = [[i] for i in range(up_to)]
        merged = True
        while merged:
            merged = False
            new_clusters = []
            i = 0
            while i < len(clusters):
                if i + 1 < len(clusters):
                    c1, c2 = clusters[i], clusters[i + 1]
                    if len(c1) + len(c2) <= self.max_chunk:
                        emb1 = np.mean([steps[s].embedding for s in c1], axis=0)
                        emb2 = np.mean([steps[s].embedding for s in c2], axis=0)
                        emb1 /= (np.linalg.norm(emb1) + 1e-10)
                        emb2 /= (np.linalg.norm(emb2) + 1e-10)
                        if cosine_sim(emb1, emb2) > self.merge_thresh:
                            new_clusters.append(c1 + c2)
                            merged = True
                            i += 2
                            continue
                new_clusters.append(clusters[i])
                i += 1
            clusters = new_clusters

        self.level1 = [self._make_l1_node(c, steps) for c in clusters if len(c) >= 1]

        self.level2 = []
        remaining_l1 = list(range(len(self.level1)))
        target_group = max(2, self.branching // 2)

        while remaining_l1:
            seed_idx = remaining_l1[0]
            group = [seed_idx]
            remaining_l1 = remaining_l1[1:]

            while len(group) < target_group and remaining_l1:
                seed_emb = np.mean([self.level1[g]["embedding"] for g in group], axis=0)
                seed_emb /= (np.linalg.norm(seed_emb) + 1e-10)
                best_sim, best_j = -1, None
                for j in remaining_l1:
                    s = cosine_sim(seed_emb, self.level1[j]["embedding"])
                    if s > best_sim:
                        best_sim, best_j = s, j
                if best_j is not None and best_sim > 0.1:
                    group.append(best_j)
                    remaining_l1.remove(best_j)
                else:
                    break

            children = [self.level1[g] for g in group]
            all_ids = [i for c in children for i in c["ids"]]
            emb = np.mean([steps[i].embedding for i in all_ids], axis=0)
            emb /= (np.linalg.norm(emb) + 1e-10)
            self.level2.append({
                "ids": all_ids, "embedding": emb, "children": children,
                "summary_tokens": max(4, len(all_ids) // 2),
            })

    def retrieve(self, query_emb, budget, steps, up_to):
        if not self.level2 and not self.level1:
            return MemoryContext([], [])

        selected_set, remaining = set(), budget

        nodes = self.level2 if self.level2 else [{"children": self.level1, "embedding": np.zeros(EMBED_DIM)}]
        scored2 = sorted([(cosine_sim(query_emb, n["embedding"]), n) for n in nodes],
                         key=lambda x: -x[0])

        for _, l2node in scored2:
            if remaining <= 0:
                break
            scored1 = sorted([(cosine_sim(query_emb, c["embedding"]), c)
                              for c in l2node.get("children", [])],
                             key=lambda x: -x[0])
            for _, l1node in scored1:
                if remaining <= 0:
                    break
                member_scores = sorted(
                    [(cosine_sim(query_emb, steps[i].embedding), i)
                     for i in l1node["ids"] if i < up_to],
                    key=lambda x: -x[0])
                for _, idx in member_scores:
                    if idx not in selected_set and steps[idx].token_cost <= remaining:
                        selected_set.add(idx)
                        remaining -= steps[idx].token_cost

        return MemoryContext(list(selected_set), [])

    def get_index_metadata_bytes(self):
        return (len(self.level1) + len(self.level2)) * (EMBED_DIM * 8 + 200)


class OSUMem(BaseMemory):
    name = "OSU-Mem"

    def __init__(self):
        super().__init__()
        self.osus: List[OSU] = []
        self.step_to_osus: Dict[int, List[int]] = defaultdict(list)
        self.uid_counter = 0
        self._sim_cache_steps_id = None
        self._sim_cache_up_to = -1
        self._cached_sim_osus = []

    def _novelty(self, cands: List[int], selected_set: Set[int],
                 steps: List[StepRecord]) -> float:
        if not selected_set:
            return 1.0
        selected_embs = np.array([steps[s].embedding for s in selected_set])
        selected_entities = set()
        selected_tools = set()
        for s in selected_set:
            selected_entities.update(steps[s].entities)
            selected_tools.add(steps[s].tool_signature)

        scores = []
        for c in cands:
            if c in selected_set:
                scores.append(0.0)
                continue
            sims = selected_embs @ steps[c].embedding
            max_sim = float(np.max(sims))
            max_sim = max(-1.0, min(1.0, max_sim))
            emb_novelty = 1.0 - max_sim

            cand_entities = set(steps[c].entities)
            cand_tool = steps[c].tool_signature
            new_entities = len(cand_entities - selected_entities)
            new_tool = 1.0 if cand_tool not in selected_tools else 0.0
            struct_novelty = min(1.0, (new_entities * 0.6 + new_tool * 0.4))

            blended = ((1.0 - STRUCTURAL_NOVELTY_WEIGHT) * emb_novelty
                       + STRUCTURAL_NOVELTY_WEIGHT * struct_novelty)
            scores.append(blended)
        return float(np.mean(scores)) if scores else 1.0

    def _create_osu(self, view_type, member_ids, steps) -> OSU:
        uid = self.uid_counter
        self.uid_counter += 1
        if len(member_ids) > S_MAX:
            member_ids = member_ids[:S_MAX]
        if len(member_ids) < 2:
            return None

        emb = np.mean([steps[i].embedding for i in member_ids], axis=0)
        emb /= (np.linalg.norm(emb) + 1e-10)

        entities = set()
        actions = set()
        for i in member_ids:
            entities.update(steps[i].entities)
            actions.add(steps[i].action)
        summary_text = (f"[{view_type}] steps {member_ids[0]}-{member_ids[-1]}, "
                        f"n={len(member_ids)}, "
                        f"ents=[{','.join(sorted(entities)[:4])}], "
                        f"acts=[{','.join(sorted(actions)[:3])}]")

        return OSU(uid=uid, view_type=view_type, member_ids=member_ids,
                   summary_text=summary_text, embedding=emb,
                   summary_tokens=min(OSU_SUMMARY_TOKENS, max(4, len(member_ids))))

    def _split_local_groups(self, step_ids, max_gap, max_size=S_MAX, min_size=F_MIN):
        step_ids = sorted(step_ids)
        groups, cur = [], []
        for sid in step_ids:
            if not cur:
                cur = [sid]
                continue
            if (sid - cur[-1]) > max_gap or len(cur) >= max_size:
                if len(cur) >= min_size:
                    groups.append(cur)
                cur = [sid]
            else:
                cur.append(sid)
        if len(cur) >= min_size:
            groups.append(cur)
        return groups

    def _build_similarity_osus(self, steps, up_to):
        if up_to < 4:
            return []
        embeddings = np.array([steps[i].embedding for i in range(up_to)])
        n = up_to

        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-10)
        normed = embeddings / norms
        sim_matrix = normed @ normed.T
        np.fill_diagonal(sim_matrix, -2.0)

        adj = defaultdict(dict)
        for i in range(n):
            if n <= K_SIM + 1:
                top_j = np.argsort(-sim_matrix[i])[:K_SIM]
            else:
                part_j = np.argpartition(-sim_matrix[i], K_SIM)[:K_SIM]
                part_sims = sim_matrix[i, part_j]
                order = np.lexsort((part_j, -part_sims))
                top_j = part_j[order]
            for j in top_j:
                j = int(j)
                w = float(sim_matrix[i, j])
                adj[i][j] = w
                if j not in adj or i not in adj[j]:
                    adj[j][i] = w

        communities = {i: {i} for i in range(n)}
        node_comm = {i: i for i in range(n)}

        merges = []
        for i in adj:
            for j, w in adj[i].items():
                if i < j:
                    merges.append((w, i, j))
        merges.sort(key=lambda x: -x[0])

        for w, i, j in merges:
            ci, cj = node_comm[i], node_comm[j]
            if ci == cj:
                continue
            merged = communities[ci] | communities[cj]
            if len(merged) > S_MAX:
                continue
            sorted_members = sorted(merged)
            max_gap_val = max(sorted_members[k+1] - sorted_members[k]
                              for k in range(len(sorted_members)-1))
            if max_gap_val > DELTA_GAP:
                continue
            communities[ci] = merged
            del communities[cj]
            for node in merged:
                node_comm[node] = ci

        osus = []
        for comm in communities.values():
            if len(comm) >= 2:
                osu = self._create_osu("sim", sorted(comm), steps)
                if osu:
                    osus.append(osu)
        return osus

    def _build_entity_osus(self, steps, up_to):
        entity_to_steps = defaultdict(list)
        for i in range(up_to):
            for ent in steps[i].entities:
                entity_to_steps[ent].append(i)
        osus = []
        for ent, sids in entity_to_steps.items():
            for group in self._split_local_groups(
                sids, max_gap=max(60, DELTA_GAP * 8),
                max_size=S_MAX, min_size=F_MIN,
            ):
                osu = self._create_osu("ent", group, steps)
                if osu:
                    osus.append(osu)
        return osus

    def _build_tool_osus(self, steps, up_to):
        sig_to_steps = defaultdict(list)
        for i in range(up_to):
            if steps[i].tool_signature and not steps[i].tool_signature.startswith("boilerplate"):
                sig_to_steps[steps[i].tool_signature].append(i)
        osus = []
        for sig, sids in sig_to_steps.items():
            for group in self._split_local_groups(
                sids, max_gap=max(12, DELTA_GAP * 2),
                max_size=S_MAX, min_size=F_MIN,
            ):
                osu = self._create_osu("tool", group, steps)
                if osu:
                    osus.append(osu)
        return osus

    def _build_subgoal_osus(self, steps, up_to):
        sg_to_steps = defaultdict(list)
        for i in range(up_to):
            sg_to_steps[steps[i].subgoal_id].append(i)
        osus = []
        for sg, sids in sg_to_steps.items():
            for group in self._split_local_groups(
                sids, max_gap=max(8, DELTA_GAP),
                max_size=S_MAX, min_size=2,
            ):
                osu = self._create_osu("subgoal", group, steps)
                if osu:
                    osus.append(osu)
        return osus

    def _enforce_overlap_limits(self, osus, m_max=None):
        if m_max is None:
            m_max = M_MAX
        view_priority = {"ent": 0, "tool": 1, "sim": 2, "subgoal": 3}
        step_memberships = defaultdict(list)
        for oi, osu in enumerate(osus):
            for sid in osu.member_ids:
                step_memberships[sid].append((oi, view_priority.get(osu.view_type, 99)))
        for sid, mems in step_memberships.items():
            if len(mems) > m_max:
                mems.sort(key=lambda x: x[1])
                remove_from = set(m[0] for m in mems[m_max:])
                for oi in remove_from:
                    osus[oi].member_ids = [s for s in osus[oi].member_ids if s != sid]
        return [o for o in osus if len(o.member_ids) >= 2]

    def build(self, steps, up_to):
        self.uid_counter = 0
        ent_osus = self._build_entity_osus(steps, up_to)
        tool_osus = self._build_tool_osus(steps, up_to)
        subgoal_osus = self._build_subgoal_osus(steps, up_to)

        steps_id = id(steps)
        cache_valid = (
            self._sim_cache_steps_id == steps_id
            and self._sim_cache_up_to <= up_to
            and (up_to - self._sim_cache_up_to) < SIM_REBUILD_PERIOD
            and len(self._cached_sim_osus) > 0
        )
        if not cache_valid:
            self._cached_sim_osus = self._build_similarity_osus(steps, up_to)
            self._sim_cache_steps_id = steps_id
            self._sim_cache_up_to = up_to

        sim_osus_copy = copy.deepcopy(self._cached_sim_osus)

        all_osus = sim_osus_copy + ent_osus + tool_osus + subgoal_osus
        all_osus = self._enforce_overlap_limits(all_osus)

        self.step_to_osus = defaultdict(list)
        for i, osu in enumerate(all_osus):
            for sid in osu.member_ids:
                self.step_to_osus[sid].append(i)
        self.osus = all_osus


    def _retrieve_core(self, query_emb, budget, steps, up_to,
                       use_osu_novelty: bool = True,
                       use_step_semantic_dedup: bool = True,
                       use_structural_dedup: bool = False,
                       summaries_first: bool = False,
                       global_fallback: bool = False,
                       global_fill: bool = False) -> MemoryContext:
        if not self.osus:
            scores = sorted([(cosine_sim(query_emb, steps[i].embedding), i)
                             for i in range(up_to)], key=lambda x: -x[0])
            selected, remaining = [], budget
            for _, idx in scores:
                if steps[idx].token_cost <= remaining:
                    selected.append(idx)
                    remaining -= steps[idx].token_cost
                if remaining <= 0:
                    break
            return MemoryContext(selected, [])

        k = min(len(self.osus),
                max(TOP_K_OSUS,
                    len(self.osus) // ADAPTIVE_K_DIVISOR,
                    budget // (TOKENS_PER_STEP * 2)))

        osu_scores = sorted([(cosine_sim(query_emb, osu.embedding), i)
                             for i, osu in enumerate(self.osus)], key=lambda x: -x[0])
        top_k_indices = [idx for _, idx in osu_scores[:k]]

        osu_candidates: Dict[int, List[int]] = {}
        osu_costs: Dict[int, int] = {}
        for oi in top_k_indices:
            osu = self.osus[oi]
            mscores = sorted([(cosine_sim(query_emb, steps[sid].embedding), sid)
                              for sid in osu.member_ids if sid < up_to],
                             key=lambda x: -x[0])
            cands = [sid for _, sid in mscores[:CANDIDATES_PER_OSU]]
            osu_candidates[oi] = cands
            osu_costs[oi] = sum(steps[sid].token_cost for sid in cands)

        selected_set: Set[int] = set()
        selected_embs_list: List[np.ndarray] = []
        remaining = budget
        available = set(top_k_indices)
        dedup_skips = 0

        unique_visited: Set[int] = set()
        greedy_selected_tokens = 0
        sem_dedup_blocked_tokens = 0
        budget_overflow_tokens = 0

        while available and remaining > 0:
            best_score, best_oi = -float('inf'), None
            effective_use_osu_novelty = use_osu_novelty and (budget >= NOVELTY_BUDGET_THRESHOLD)
            for oi in available:
                cands = osu_candidates.get(oi, [])
                if not cands:
                    continue
                rel = cosine_sim(query_emb, self.osus[oi].embedding)
                novelty = self._novelty(cands, selected_set, steps) if effective_use_osu_novelty else 0.0
                cost = osu_costs.get(oi, 1)
                score = (rel + LAMBDA_NOV * novelty) / (cost + EPSILON)
                if score > best_score:
                    best_score, best_oi = score, oi
            if best_oi is None:
                break
            available.remove(best_oi)
            for sid in osu_candidates[best_oi]:
                tc = steps[sid].token_cost
                if sid in unique_visited:
                    continue
                unique_visited.add(sid)
                if sid in selected_set:
                    continue
                if tc > remaining:
                    budget_overflow_tokens += tc
                    continue
                if use_structural_dedup and selected_set:
                    cand_key = (frozenset(steps[sid].entities), steps[sid].tool_signature)
                    structurally_dup = False
                    for sel_sid in selected_set:
                        sel_key = (frozenset(steps[sel_sid].entities), steps[sel_sid].tool_signature)
                        if cand_key == sel_key and abs(sid - sel_sid) <= STRUCT_DEDUP_PROXIMITY:
                            structurally_dup = True
                            break
                    if structurally_dup:
                        dedup_skips += 1
                        sem_dedup_blocked_tokens += tc
                        continue
                if use_step_semantic_dedup and selected_embs_list:
                    sims = np.array(selected_embs_list) @ steps[sid].embedding
                    if float(np.max(sims)) > SOFT_DEDUP_THRESH:
                        dedup_skips += 1
                        sem_dedup_blocked_tokens += tc
                        continue
                selected_set.add(sid)
                selected_embs_list.append(steps[sid].embedding)
                remaining -= tc
                greedy_selected_tokens += tc

        if global_fallback:
            scored_selected = sorted(
                selected_set,
                key=lambda s: cosine_sim(query_emb, steps[s].embedding))

            global_cands = sorted(
                [(cosine_sim(query_emb, steps[s].embedding), s)
                 for s in range(up_to) if s not in selected_set],
                key=lambda x: -x[0])

            replacements_made = 0
            max_replacements = max(1, len(selected_set) // 5)
            gi = 0
            for worst_sid in scored_selected:
                if replacements_made >= max_replacements or gi >= len(global_cands):
                    break
                worst_sim = cosine_sim(query_emb, steps[worst_sid].embedding)
                best_global_sim, best_global_sid = global_cands[gi]
                if best_global_sim <= worst_sim:
                    break
                selected_set.discard(worst_sid)
                remaining_after = budget - sum(steps[s].token_cost for s in selected_set)
                if steps[best_global_sid].token_cost <= remaining_after:
                    selected_set.add(best_global_sid)
                    replacements_made += 1
                    gi += 1
                else:
                    selected_set.add(worst_sid)
                    gi += 1

            remaining_final = budget - sum(steps[s].token_cost for s in selected_set)
            while gi < len(global_cands) and remaining_final > 0:
                _, gsid = global_cands[gi]
                gi += 1
                if gsid not in selected_set and steps[gsid].token_cost <= remaining_final:
                    selected_set.add(gsid)
                    remaining_final -= steps[gsid].token_cost
        else:
            remaining_fb = budget - sum(steps[s].token_cost for s in selected_set)
            if remaining_fb > 0:
                if global_fill:
                    extras = sorted(
                        [(cosine_sim(query_emb, steps[s].embedding), s)
                         for s in range(up_to) if s not in selected_set],
                        key=lambda x: -x[0])
                else:
                    fallback_pool = set()
                    for oi in top_k_indices:
                        fallback_pool.update(self.osus[oi].member_ids)
                    extras = sorted(
                        [(cosine_sim(query_emb, steps[s].embedding), s)
                         for s in fallback_pool if s not in selected_set and s < up_to],
                        key=lambda x: -x[0])
                for _, sid in extras:
                    if steps[sid].token_cost <= remaining_fb:
                        selected_set.add(sid)
                        remaining_fb -= steps[sid].token_cost
                    if remaining_fb <= 0:
                        break

        selected_sorted = sorted(
            selected_set,
            key=lambda s: (-cosine_sim(query_emb, steps[s].embedding), -s))

        candidate_summaries = []
        for oi in top_k_indices:
            osu = self.osus[oi]
            candidate_summaries.append(SummaryItem(
                text=osu.summary_text,
                token_cost=osu.summary_tokens,
                source_type="osu_summary",
                source_id=osu.uid
            ))

        packed_steps = []
        packed_summaries = []
        remaining_pack = budget

        def pack_steps(remaining_local):
            out = []
            for sid in selected_sorted:
                if steps[sid].token_cost <= remaining_local:
                    out.append(sid)
                    remaining_local -= steps[sid].token_cost
            return out, remaining_local

        def pack_summaries(remaining_local):
            out = []
            for item in candidate_summaries:
                if item.token_cost <= remaining_local:
                    out.append(item)
                    remaining_local -= item.token_cost
            return out, remaining_local

        if summaries_first:
            packed_summaries, remaining_pack = pack_summaries(remaining_pack)
            packed_steps, remaining_pack = pack_steps(remaining_pack)
        else:
            packed_steps, remaining_pack = pack_steps(remaining_pack)
            packed_summaries, remaining_pack = pack_summaries(remaining_pack)

        all_cands = []
        for oi in top_k_indices:
            all_cands.extend(osu_candidates.get(oi, []))
        total_cand_slots = len(all_cands)
        unique_cand_set = set(all_cands)
        unique_cands = len(unique_cand_set)
        overlap_ratio = 1.0 - (unique_cands / max(1, total_cand_slots))

        total_candidate_tokens = sum(steps[sid].token_cost for sid in all_cands if sid < len(steps))
        unique_candidate_tokens = sum(steps[sid].token_cost for sid in unique_cand_set if sid < len(steps))
        slot_duplicate_tokens = total_candidate_tokens - unique_candidate_tokens

        greedy_not_reached_tokens = sum(
            steps[sid].token_cost for sid in unique_cand_set
            if sid < len(steps) and sid not in unique_visited
        )

        ctx = MemoryContext(packed_steps, packed_summaries)
        ctx.candidate_pool_overlap_ratio = overlap_ratio
        ctx.semantic_dedup_skips = dedup_skips if (use_step_semantic_dedup or use_structural_dedup) else 0
        ctx.total_candidate_slots = total_cand_slots

        ctx.total_candidate_tokens = total_candidate_tokens
        ctx.slot_duplicate_tokens = slot_duplicate_tokens
        ctx.unique_candidate_tokens = unique_candidate_tokens
        ctx.greedy_selected_tokens = greedy_selected_tokens
        ctx.sem_dedup_blocked_tokens = sem_dedup_blocked_tokens if (use_step_semantic_dedup or use_structural_dedup) else 0
        ctx.budget_overflow_tokens = budget_overflow_tokens
        ctx.greedy_not_reached_tokens = greedy_not_reached_tokens
        ctx.unique_candidates_in_greedy = len(unique_visited)

        ctx.candidate_overlap_ratio = ctx.candidate_pool_overlap_ratio
        ctx.soft_dedup_skips = ctx.semantic_dedup_skips
        ctx.total_candidates_seen = ctx.total_candidate_slots
        return ctx


    def retrieve(self, query_emb, budget, steps, up_to) -> MemoryContext:
        return self._retrieve_core(query_emb, budget, steps, up_to,
                                   use_osu_novelty=True,
                                   use_step_semantic_dedup=False,
                                   use_structural_dedup=False,
                                   summaries_first=False,
                                   global_fallback=False)

    def get_index_metadata_bytes(self):
        return (len(self.osus) * (EMBED_DIM * 8 + OSU_SUMMARY_TOKENS * 4 + 80) +
                sum(len(o.member_ids) * 4 for o in self.osus))


class OSUMemDisjoint(OSUMem):
    name = "OSU-Mem (disjoint)"
    def _enforce_overlap_limits(self, osus, m_max=None):
        view_priority = {"ent": 0, "tool": 1, "sim": 2, "subgoal": 3}
        step_memberships = defaultdict(list)
        for oi, osu in enumerate(osus):
            for sid in osu.member_ids:
                step_memberships[sid].append((oi, view_priority.get(osu.view_type, 99)))
        for sid, mems in step_memberships.items():
            if len(mems) > 1:
                mems.sort(key=lambda x: x[1])
                for oi, _ in mems[1:]:
                    osus[oi].member_ids = [s for s in osus[oi].member_ids if s != sid]
        return [o for o in osus if len(o.member_ids) >= 2]


class OSUMemSimOnly(OSUMem):
    name = "OSU-Mem (sim only)"
    def build(self, steps, up_to):
        self.uid_counter = 0
        steps_id = id(steps)
        cache_valid = (
            self._sim_cache_steps_id == steps_id
            and self._sim_cache_up_to <= up_to
            and (up_to - self._sim_cache_up_to) < SIM_REBUILD_PERIOD
            and len(self._cached_sim_osus) > 0
        )
        if not cache_valid:
            self._cached_sim_osus = self._build_similarity_osus(steps, up_to)
            self._sim_cache_steps_id = steps_id
            self._sim_cache_up_to = up_to

        sim_copy = copy.deepcopy(self._cached_sim_osus)
        all_osus = self._enforce_overlap_limits(sim_copy)
        self.step_to_osus = defaultdict(list)
        for i, osu in enumerate(all_osus):
            for sid in osu.member_ids:
                self.step_to_osus[sid].append(i)
        self.osus = all_osus


class OSUMemNoNovelty(OSUMem):
    name = "OSU-Mem (no novelty)"
    def retrieve(self, query_emb, budget, steps, up_to) -> MemoryContext:
        return self._retrieve_core(query_emb, budget, steps, up_to,
                                   use_osu_novelty=False,
                                   use_step_semantic_dedup=False,
                                   summaries_first=False,
                                   global_fallback=False)


class OSUMemOSUNoveltyOnly(OSUMem):
    name = "OSU-Mem (OSU novelty only)"
    def retrieve(self, query_emb, budget, steps, up_to) -> MemoryContext:
        return self._retrieve_core(query_emb, budget, steps, up_to,
                                   use_osu_novelty=True,
                                   use_step_semantic_dedup=False,
                                   summaries_first=False,
                                   global_fallback=False)


class OSUMemStepDedupOnly(OSUMem):
    name = "OSU-Mem (step dedup only)"
    def retrieve(self, query_emb, budget, steps, up_to) -> MemoryContext:
        return self._retrieve_core(query_emb, budget, steps, up_to,
                                   use_osu_novelty=False,
                                   use_step_semantic_dedup=True,
                                   summaries_first=False,
                                   global_fallback=False)


class OSUMemSummariesFirst(OSUMem):
    name = "OSU-Mem (summaries first)"
    def retrieve(self, query_emb, budget, steps, up_to) -> MemoryContext:
        return self._retrieve_core(query_emb, budget, steps, up_to,
                                   use_osu_novelty=True,
                                   use_step_semantic_dedup=True,
                                   summaries_first=True,
                                   global_fallback=False)


class OSUMemGlobalFallback(OSUMem):
    name = "OSU-Mem (global fallback)"
    def retrieve(self, query_emb, budget, steps, up_to) -> MemoryContext:
        return self._retrieve_core(query_emb, budget, steps, up_to,
                                   use_osu_novelty=True,
                                   use_step_semantic_dedup=True,
                                   summaries_first=False,
                                   global_fallback=True,
                                   global_fill=True)


class OSUMemGlobalFill(OSUMem):
    name = "OSU-Mem + GF"
    def retrieve(self, query_emb, budget, steps, up_to) -> MemoryContext:
        return self._retrieve_core(query_emb, budget, steps, up_to,
                                   use_osu_novelty=True,
                                   use_step_semantic_dedup=False,
                                   use_structural_dedup=False,
                                   summaries_first=False,
                                   global_fallback=False,
                                   global_fill=True)


class OSUMemOverlapSweep(OSUMem):
    def __init__(self, m_max_override):
        super().__init__()
        self._m_max = m_max_override
        self.name = f"OSU-Mem (M={m_max_override})"

    def make_fresh(self):
        return OSUMemOverlapSweep(self._m_max)

    def _enforce_overlap_limits(self, osus, m_max=None):
        m = self._m_max
        view_priority = {"ent": 0, "tool": 1, "sim": 2, "subgoal": 3}
        step_memberships = defaultdict(list)
        for oi, osu in enumerate(osus):
            for sid in osu.member_ids:
                step_memberships[sid].append((oi, view_priority.get(osu.view_type, 99)))
        for sid, mems in step_memberships.items():
            if len(mems) > m:
                mems.sort(key=lambda x: x[1])
                remove_from = set(mi[0] for mi in mems[m:])
                for oi in remove_from:
                    osus[oi].member_ids = [s for s in osus[oi].member_ids if s != sid]
        return [o for o in osus if len(o.member_ids) >= 2]


def make_method(name):
    registry = {
        "No LT Memory": lambda: NoMemory(),
        "Budget-Trunc Replay": lambda: BudgetTruncatedReplay(),
        "Sliding Window": lambda: SlidingWindow(),
        "Periodic Summary": lambda: PeriodicSummarization(10, 5),
        "Flat Vector": lambda: FlatVectorRetrieval(),
        "Flat + MMR": lambda: FlatVectorMMR(),
        "Coverage-Aware": lambda: CoverageAwareRetrieval(),
        "Disjoint Hierarchy": lambda: DisjointHierarchy(8),
        "Tree Abstraction": lambda: TreeStyleAbstraction(4),
        "OSU-Mem": lambda: OSUMem(),
        "OSU-Mem (disjoint)": lambda: OSUMemDisjoint(),
        "OSU-Mem (sim only)": lambda: OSUMemSimOnly(),
        "OSU-Mem (no novelty)": lambda: OSUMemNoNovelty(),
        "OSU-Mem (OSU novelty only)": lambda: OSUMemOSUNoveltyOnly(),
        "OSU-Mem (step dedup only)": lambda: OSUMemStepDedupOnly(),
        "OSU-Mem (summaries first)": lambda: OSUMemSummariesFirst(),
        "OSU-Mem (global fallback)": lambda: OSUMemGlobalFallback(),
        "OSU-Mem + GF": lambda: OSUMemGlobalFill(),
    }
    return registry[name]()


class Evaluator:
    def __init__(self, episodes: List[Episode]):
        self.episodes = episodes

    def _compute_metrics(self, ctx: MemoryContext, query: dict,
                         steps: List[StepRecord], budget: int) -> dict:
        evidence_ids = set(query["evidence_ids"])
        retrieved_set = set(ctx.step_ids)
        query_time = query["time"]

        evidence_success = int(evidence_ids.issubset(retrieved_set))
        evidence_hit_2 = int(len(evidence_ids & retrieved_set) >= min(2, len(evidence_ids)))
        evidence_hit_1 = int(len(evidence_ids & retrieved_set) >= 1)
        recall = len(evidence_ids & retrieved_set) / max(1, len(evidence_ids))

        near_evidence = {eid for eid in evidence_ids if query_time - eid <= NEAR_FAR_THRESHOLD}
        far_evidence  = {eid for eid in evidence_ids if query_time - eid > NEAR_FAR_THRESHOLD}
        near_recall = len(near_evidence & retrieved_set) / max(1, len(near_evidence))
        far_recall  = len(far_evidence  & retrieved_set) / max(1, len(far_evidence))

        step_tokens    = sum(steps[i].token_cost for i in ctx.step_ids if i < len(steps))
        summary_tokens = sum(s.token_cost for s in ctx.summaries)
        total_tokens   = step_tokens + summary_tokens
        unique_steps = len(retrieved_set)

        entities, tools, subgoals = set(), set(), set()
        for idx in ctx.step_ids:
            if idx < len(steps):
                entities.update(steps[idx].entities)
                tools.add(steps[idx].tool_signature)
                subgoals.add(steps[idx].subgoal_id)

        summary_ratio = summary_tokens / max(1, total_tokens)
        candidate_pool_overlap = getattr(ctx, 'candidate_pool_overlap_ratio',
                                         getattr(ctx, 'candidate_overlap_ratio', 0.0))
        semantic_dedup_skips = getattr(ctx, 'semantic_dedup_skips',
                                       getattr(ctx, 'soft_dedup_skips', 0))
        total_candidate_slots = getattr(ctx, 'total_candidate_slots',
                                        getattr(ctx, 'total_candidates_seen', 0))
        semantic_dedup_skip_ratio = semantic_dedup_skips / max(1, total_candidate_slots)

        unique_in_greedy = getattr(ctx, 'unique_candidates_in_greedy', 0)
        semantic_dedup_ratio_unique = (semantic_dedup_skips / max(1, unique_in_greedy)
                                       if unique_in_greedy > 0
                                       else semantic_dedup_skip_ratio)

        step_count = defaultdict(int)
        for sid in ctx.step_ids:
            step_count[sid] += 1
        prompt_duplicate_waste_tokens = sum(
            max(0, cnt - 1) * steps[sid].token_cost
            for sid, cnt in step_count.items() if sid < len(steps)
        )
        prompt_duplicate_waste_ratio = prompt_duplicate_waste_tokens / max(1, total_tokens)

        return {
            "evidence_success": evidence_success,
            "evidence_hit_1": evidence_hit_1,
            "evidence_hit_2": evidence_hit_2,
            "recall": recall,
            "near_recall": near_recall,
            "far_recall": far_recall,
            "total_tokens": total_tokens,
            "step_tokens": step_tokens,
            "summary_tokens": summary_tokens,
            "summary_ratio": summary_ratio,
            "unique_steps": unique_steps,
            "n_summaries": len(ctx.summaries),
            "entity_coverage": len(entities),
            "tool_coverage": len(tools),
            "subgoal_coverage": len(subgoals),
            "candidate_pool_overlap": candidate_pool_overlap,
            "semantic_dedup_skip_ratio": semantic_dedup_skip_ratio,
            "prompt_duplicate_waste_tokens": prompt_duplicate_waste_tokens,
            "prompt_duplicate_waste_ratio": prompt_duplicate_waste_ratio,
            "total_candidate_tokens": getattr(ctx, 'total_candidate_tokens', 0),
            "slot_duplicate_tokens": getattr(ctx, 'slot_duplicate_tokens', 0),
            "unique_candidate_tokens": getattr(ctx, 'unique_candidate_tokens', 0),
            "greedy_selected_tokens": getattr(ctx, 'greedy_selected_tokens', 0),
            "sem_dedup_blocked_tokens": getattr(ctx, 'sem_dedup_blocked_tokens', 0),
            "budget_overflow_tokens": getattr(ctx, 'budget_overflow_tokens', 0),
            "greedy_not_reached_tokens": getattr(ctx, 'greedy_not_reached_tokens', 0),
            "budget_utilization": total_tokens / max(1, budget),
            "semantic_dedup_ratio_unique": semantic_dedup_ratio_unique,
            "candidate_overlap": candidate_pool_overlap,
            "soft_dedup_ratio": semantic_dedup_skip_ratio,
        }

    def _bootstrap_ci(self, arr, n_boot=2000, alpha=0.05):
        a = np.array(arr)
        if len(a) == 0:
            return 0.0, 0.0
        means = []
        rng = np.random.RandomState(SEED + 7)
        for _ in range(n_boot):
            sample = rng.choice(a, size=len(a), replace=True)
            means.append(np.mean(sample))
        means = sorted(means)
        lo = means[int(n_boot * alpha / 2)]
        hi = means[int(n_boot * (1 - alpha / 2))]
        return float(np.mean(a)), float((hi - lo) / 2)


    def evaluate_method(self, method: BaseMemory, budget: int) -> dict:
        episode_metric_means = defaultdict(list)
        build_latencies, retrieval_latencies = [], []
        cold_build_latencies = []
        storage_totals, storage_index = [], []
        query_count = 0

        for episode in self.episodes:
            steps = episode.steps
            sorted_queries = sorted(episode.queries, key=lambda q: q["time"])
            per_episode = defaultdict(list)

            for query in sorted_queries:
                up_to = query["time"]
                if up_to < 2:
                    continue
                query_count += 1

                t0 = time.perf_counter()
                method.build(steps, up_to)
                t1 = time.perf_counter()
                ctx = method.retrieve(query["query_emb"], budget, steps, up_to)
                t2 = time.perf_counter()

                build_latencies.append((t1 - t0) * 1000)
                retrieval_latencies.append((t2 - t1) * 1000)

                m = self._compute_metrics(ctx, query, steps, budget)
                for k, v in m.items():
                    per_episode[k].append(v)

            if per_episode:
                for k, vals in per_episode.items():
                    episode_metric_means[k].append(float(np.mean(vals)))

            if len(steps) >= 2:
                cold_method = method.make_fresh()
                t_cold_0 = time.perf_counter()
                cold_method.build(steps, len(steps))
                t_cold_1 = time.perf_counter()
                cold_build_latencies.append((t_cold_1 - t_cold_0) * 1000)
                storage_index.append(int(cold_method.get_index_metadata_bytes()))
                storage_totals.append(int(cold_method.get_total_bytes(len(steps))))

        es_mean, es_ci = self._bootstrap_ci(episode_metric_means["evidence_success"])
        hit2_mean, hit2_ci = self._bootstrap_ci(episode_metric_means["evidence_hit_2"])
        hit1_mean, hit1_ci = self._bootstrap_ci(episode_metric_means["evidence_hit_1"])
        recall_mean, recall_ci = self._bootstrap_ci(episode_metric_means["recall"])

        result = {
            "evidence_success_mean": es_mean,
            "evidence_success_ci95": es_ci,
            "evidence_hit_1_mean":   hit1_mean,
            "evidence_hit_1_ci95":   hit1_ci,
            "evidence_hit_2_mean":   hit2_mean,
            "evidence_hit_2_ci95":   hit2_ci,
            "recall_mean":           recall_mean,
            "recall_ci95":           recall_ci,
            "near_recall_mean":      float(np.mean(episode_metric_means["near_recall"])) if episode_metric_means["near_recall"] else 0.0,
            "far_recall_mean":       float(np.mean(episode_metric_means["far_recall"])) if episode_metric_means["far_recall"] else 0.0,
            "step_tokens_mean":      float(np.mean(episode_metric_means["step_tokens"])) if episode_metric_means["step_tokens"] else 0.0,
            "summary_tokens_mean":   float(np.mean(episode_metric_means["summary_tokens"])) if episode_metric_means["summary_tokens"] else 0.0,
            "summary_ratio_mean":    float(np.mean(episode_metric_means["summary_ratio"])) if episode_metric_means["summary_ratio"] else 0.0,
            "unique_steps_mean":     float(np.mean(episode_metric_means["unique_steps"])) if episode_metric_means["unique_steps"] else 0.0,
            "entity_coverage_mean":  float(np.mean(episode_metric_means["entity_coverage"])) if episode_metric_means["entity_coverage"] else 0.0,
            "tool_coverage_mean":    float(np.mean(episode_metric_means["tool_coverage"])) if episode_metric_means["tool_coverage"] else 0.0,
            "subgoal_coverage_mean": float(np.mean(episode_metric_means["subgoal_coverage"])) if episode_metric_means["subgoal_coverage"] else 0.0,
            "candidate_pool_overlap_mean":  float(np.mean(episode_metric_means["candidate_pool_overlap"])) if episode_metric_means["candidate_pool_overlap"] else 0.0,
            "semantic_dedup_skip_ratio_mean":   float(np.mean(episode_metric_means["semantic_dedup_skip_ratio"])) if episode_metric_means["semantic_dedup_skip_ratio"] else 0.0,
            "prompt_duplicate_waste_tokens_mean": float(np.mean(episode_metric_means["prompt_duplicate_waste_tokens"])) if episode_metric_means["prompt_duplicate_waste_tokens"] else 0.0,
            "prompt_duplicate_waste_ratio_mean": float(np.mean(episode_metric_means["prompt_duplicate_waste_ratio"])) if episode_metric_means["prompt_duplicate_waste_ratio"] else 0.0,
            "total_candidate_tokens_mean":   float(np.mean(episode_metric_means["total_candidate_tokens"])) if episode_metric_means["total_candidate_tokens"] else 0.0,
            "slot_duplicate_tokens_mean":    float(np.mean(episode_metric_means["slot_duplicate_tokens"])) if episode_metric_means["slot_duplicate_tokens"] else 0.0,
            "unique_candidate_tokens_mean":  float(np.mean(episode_metric_means["unique_candidate_tokens"])) if episode_metric_means["unique_candidate_tokens"] else 0.0,
            "greedy_selected_tokens_mean":   float(np.mean(episode_metric_means["greedy_selected_tokens"])) if episode_metric_means["greedy_selected_tokens"] else 0.0,
            "sem_dedup_blocked_tokens_mean": float(np.mean(episode_metric_means["sem_dedup_blocked_tokens"])) if episode_metric_means["sem_dedup_blocked_tokens"] else 0.0,
            "budget_overflow_tokens_mean":   float(np.mean(episode_metric_means["budget_overflow_tokens"])) if episode_metric_means["budget_overflow_tokens"] else 0.0,
            "greedy_not_reached_tokens_mean": float(np.mean(episode_metric_means["greedy_not_reached_tokens"])) if episode_metric_means["greedy_not_reached_tokens"] else 0.0,
            "budget_utilization_mean":       float(np.mean(episode_metric_means["budget_utilization"])) if episode_metric_means["budget_utilization"] else 0.0,
            "semantic_dedup_ratio_unique_mean": float(np.mean(episode_metric_means["semantic_dedup_ratio_unique"])) if episode_metric_means["semantic_dedup_ratio_unique"] else 0.0,
            "cold_build_latency_ms":     float(np.mean(cold_build_latencies)) if cold_build_latencies else 0.0,
            "build_update_latency_ms":      float(np.mean(build_latencies)) if build_latencies else 0.0,
            "retrieve_only_latency_ms":  float(np.mean(retrieval_latencies)) if retrieval_latencies else 0.0,
            "retrieve_only_p95_ms":      float(np.percentile(retrieval_latencies, 95)) if retrieval_latencies else 0.0,
            "amortized_total_latency_ms":      float((np.mean(build_latencies) if build_latencies else 0.0) + (np.mean(retrieval_latencies) if retrieval_latencies else 0.0)),
            "candidate_overlap_mean":  float(np.mean(episode_metric_means["candidate_overlap"])) if episode_metric_means["candidate_overlap"] else 0.0,
            "soft_dedup_ratio_mean":   float(np.mean(episode_metric_means["soft_dedup_ratio"])) if episode_metric_means["soft_dedup_ratio"] else 0.0,
            "build_latency_ms":      float(np.mean(build_latencies)) if build_latencies else 0.0,
            "retrieval_latency_ms":  float(np.mean(retrieval_latencies)) if retrieval_latencies else 0.0,
            "total_latency_ms":      float((np.mean(build_latencies) if build_latencies else 0.0) + (np.mean(retrieval_latencies) if retrieval_latencies else 0.0)),
            "index_metadata_bytes":  int(np.mean(storage_index)) if storage_index else 0,
            "total_bytes":           int(np.mean(storage_totals)) if storage_totals else 0,
            "n_queries":             query_count,
            "n_episodes":            len(episode_metric_means["recall"]),
        }
        return result


    def evaluate_by_length(self, method_name, budget):
        lens = [ep.trajectory_length for ep in self.episodes]
        q1, q3 = np.percentile(lens, 33), np.percentile(lens, 67)
        buckets = {"short": [], "medium": [], "long": []}
        for ep in self.episodes:
            if ep.trajectory_length <= q1:
                buckets["short"].append(ep)
            elif ep.trajectory_length <= q3:
                buckets["medium"].append(ep)
            else:
                buckets["long"].append(ep)
        results = {}
        for b, eps in buckets.items():
            if not eps:
                continue
            fresh = make_method(method_name)
            results[b] = Evaluator(eps).evaluate_method(fresh, budget)
        return results


def paired_signflip_test(metric_key, method_a_name, method_b_name,
                         episodes, budget, n_perm=10000):
    episode_diffs = []

    evaluator_obj = Evaluator(episodes)

    for ep in episodes:
        steps = ep.steps
        ma = make_method(method_a_name)
        mb = make_method(method_b_name)
        sorted_queries = sorted(ep.queries, key=lambda q: q["time"])

        vals_a, vals_b = [], []
        for query in sorted_queries:
            up_to = query["time"]
            if up_to < 2:
                continue

            ma.build(steps, up_to)
            ctx_a = ma.retrieve(query["query_emb"], budget, steps, up_to)
            m_a = evaluator_obj._compute_metrics(ctx_a, query, steps, budget)

            mb.build(steps, up_to)
            ctx_b = mb.retrieve(query["query_emb"], budget, steps, up_to)
            m_b = evaluator_obj._compute_metrics(ctx_b, query, steps, budget)

            vals_a.append(m_a[metric_key])
            vals_b.append(m_b[metric_key])

        if vals_a and vals_b:
            episode_diffs.append(float(np.mean(vals_a) - np.mean(vals_b)))

    if not episode_diffs:
        return None

    diffs = np.array(episode_diffs)
    observed = float(np.mean(diffs))
    abs_obs = abs(observed)

    rng = np.random.RandomState(42)
    count_two = 0
    count_one = 0
    for _ in range(n_perm):
        signs = rng.choice([-1, 1], size=len(diffs))
        perm_mean = float(np.mean(diffs * signs))
        if abs(perm_mean) >= abs_obs:
            count_two += 1
        if perm_mean >= observed:
            count_one += 1

    p_two = (count_two + 1) / (n_perm + 1)
    p_one = (count_one + 1) / (n_perm + 1)

    return {"observed_diff": observed, "p_two_sided": p_two,
            "p_one_sided": p_one, "n_pairs": len(diffs)}


def diagnose_mmax_saturation(episodes):
    print("\n[DIAG] M_MAX saturation analysis...")
    all_memberships = []
    sample_eps = episodes[:20]
    for ep in sample_eps:
        steps = ep.steps
        for q in ep.queries[:1]:
            up_to = q["time"]
            m = OSUMem()
            m._enforce_overlap_limits_raw = m._enforce_overlap_limits
            orig_enforce = m._enforce_overlap_limits
            def no_limit_enforce(osus, m_max=None):
                return [o for o in osus if len(o.member_ids) >= 2]
            m._enforce_overlap_limits = no_limit_enforce
            m.build(steps, up_to)
            for sid, osu_list in m.step_to_osus.items():
                all_memberships.append(len(osu_list))
    if all_memberships:
        arr = np.array(all_memberships)
        print("  Raw per-step membership (no M_MAX cap):")
        print(f"    mean={np.mean(arr):.2f}, median={np.median(arr):.1f}, "
              f"max={np.max(arr)}, p90={np.percentile(arr,90):.0f}, "
              f"p95={np.percentile(arr,95):.0f}, p99={np.percentile(arr,99):.0f}")
        for threshold in [1, 2, 3, 5, 8]:
            pct = 100 * np.mean(arr <= threshold)
            print(f"    steps with membership <= {threshold}: {pct:.1f}%")


def diagnose_long_trajectory_degradation(episodes):
    print("\n[DIAG] Long-trajectory coarse retrieval diagnostic...")
    lens = [ep.trajectory_length for ep in episodes]
    q1, q3 = np.percentile(lens, 33), np.percentile(lens, 67)

    bucket_data = {"short": [], "medium": [], "long": []}
    bucket_osu_counts = {"short": [], "medium": [], "long": []}
    bucket_evidence_distances = {"short": [], "medium": [], "long": []}

    for ep in episodes:
        if ep.trajectory_length <= q1:
            bkt = "short"
        elif ep.trajectory_length <= q3:
            bkt = "medium"
        else:
            bkt = "long"

        steps = ep.steps
        for q in ep.queries:
            up_to = q["time"]
            if up_to < 4:
                continue
            m = OSUMem()
            m.build(steps, up_to)
            if not m.osus:
                continue

            k = min(len(m.osus),
                    max(TOP_K_OSUS,
                        len(m.osus) // ADAPTIVE_K_DIVISOR,
                        MID_BUDGET // (TOKENS_PER_STEP * 2)))
            osu_scores = sorted(
                [(cosine_sim(q["query_emb"], osu.embedding), i)
                 for i, osu in enumerate(m.osus)],
                key=lambda x: -x[0])
            top_k_set = set(idx for _, idx in osu_scores[:k])

            ev_ids = set(q["evidence_ids"])
            ev_in_topk = 0
            for eid in ev_ids:
                if eid >= up_to:
                    continue
                osu_indices = m.step_to_osus.get(eid, [])
                if any(oi in top_k_set for oi in osu_indices):
                    ev_in_topk += 1
            hit_rate = ev_in_topk / max(1, len(ev_ids))
            bucket_data[bkt].append(hit_rate)
            bucket_osu_counts[bkt].append(len(m.osus))

            for eid in ev_ids:
                if eid < up_to:
                    bucket_evidence_distances[bkt].append(up_to - eid)

    print(f"  {'Bucket':8s} | {'N_q':>5s} | {'OSU Hit Rate':>12s} | "
          f"{'Mean #OSU':>9s} | {'K_eff':>6s} | {'Coverage':>8s} | "
          f"{'Mean EvDist':>11s}")
    print("-" * 80)
    for bkt in ["short", "medium", "long"]:
        vals = bucket_data[bkt]
        osu_c = bucket_osu_counts[bkt]
        ev_d = bucket_evidence_distances[bkt]
        if vals:
            mean_osu = np.mean(osu_c)
            k_eff = min(mean_osu, max(TOP_K_OSUS,
                                       mean_osu / ADAPTIVE_K_DIVISOR,
                                       MID_BUDGET / (TOKENS_PER_STEP * 2)))
            coverage = k_eff / max(1, mean_osu)
            print(f"  {bkt:8s} | {len(vals):>5d} | {np.mean(vals):>12.3f} | "
                  f"{mean_osu:>9.1f} | {k_eff:>6.1f} | {coverage:>8.1%} | "
                  f"{np.mean(ev_d):>11.1f}")
    print()

    diag_results = {}
    for bkt in ["short", "medium", "long"]:
        vals = bucket_data[bkt]
        osu_c = bucket_osu_counts[bkt]
        ev_d = bucket_evidence_distances[bkt]
        if vals:
            mean_osu = np.mean(osu_c)
            k_eff = min(mean_osu, max(TOP_K_OSUS,
                                       mean_osu / ADAPTIVE_K_DIVISOR,
                                       MID_BUDGET / (TOKENS_PER_STEP * 2)))
            diag_results[bkt] = {
                "n_queries": len(vals),
                "osu_hit_rate": float(np.mean(vals)),
                "mean_n_osu": float(mean_osu),
                "k_effective": float(k_eff),
                "coverage_pct": float(k_eff / max(1, mean_osu)),
                "mean_evidence_distance": float(np.mean(ev_d)),
            }
    return diag_results


def run_invariant_tests(episodes):
    print("\n[INVARIANT] Running 7 correctness invariant tests...")
    n_checked = 0
    budgets_to_test = [64, 256]
    sample_eps = episodes[:20]

    test_method_names = [
        "OSU-Mem", "OSU-Mem + GF", "OSU-Mem (disjoint)",
        "OSU-Mem (no novelty)", "OSU-Mem (summaries first)",
        "Flat Vector", "Flat + MMR", "Coverage-Aware",
        "Disjoint Hierarchy", "Tree Abstraction",
        "Budget-Trunc Replay", "Periodic Summary",
    ]

    for ep in sample_eps:
        steps = ep.steps
        for q in ep.queries[:1]:
            up_to = q["time"]
            if up_to < 2:
                continue
            for budget in budgets_to_test:
                for mname in test_method_names:
                    method = make_method(mname)
                    method.build(steps, up_to)
                    ctx = method.retrieve(q["query_emb"], budget, steps, up_to)
                    n_checked += 1

                    for sid in ctx.step_ids:
                        assert sid < up_to, (
                            f"[FAIL] Causality: {mname} retrieved step {sid} "
                            f"but up_to={up_to}")

                    total_tok = sum(steps[s].token_cost for s in ctx.step_ids
                                    if s < len(steps))
                    total_tok += sum(s.token_cost for s in ctx.summaries)
                    assert total_tok <= budget, (
                        f"[FAIL] Budget: {mname} packed {total_tok} tokens "
                        f"but budget={budget}")

                    assert len(ctx.step_ids) == len(set(ctx.step_ids)), (
                        f"[FAIL] Duplicate: {mname} has repeated step ids "
                        f"in packed output")

    print(f"  Tests 1-3 (causality, budget, no-dup): PASSED  "
          f"({n_checked} method×query×budget checks)")

    membership_violations = 0
    membership_checks = 0
    for ep in sample_eps:
        steps = ep.steps
        for q in ep.queries[:1]:
            up_to = q["time"]
            if up_to < 4:
                continue
            m = OSUMem()
            m.build(steps, up_to)
            for sid, osu_indices in m.step_to_osus.items():
                membership_checks += 1
                if len(osu_indices) > M_MAX:
                    membership_violations += 1
    assert membership_violations == 0, (
        f"[FAIL] Overlap cap: {membership_violations}/{membership_checks} "
        f"steps exceed M_MAX={M_MAX}")
    print(f"  Test 4 (overlap cap ≤ M_MAX={M_MAX}): PASSED  "
          f"({membership_checks} step-membership checks)")

    det_failures = 0
    det_checks = 0
    for ep in sample_eps[:5]:
        steps = ep.steps
        for q in ep.queries[:1]:
            up_to = q["time"]
            if up_to < 2:
                continue
            for mname in ["OSU-Mem", "Flat + MMR", "Tree Abstraction"]:
                m1 = make_method(mname)
                m1.build(steps, up_to)
                ctx1 = m1.retrieve(q["query_emb"], 256, steps, up_to)

                m2 = make_method(mname)
                m2.build(steps, up_to)
                ctx2 = m2.retrieve(q["query_emb"], 256, steps, up_to)

                det_checks += 1
                if ctx1.step_ids != ctx2.step_ids:
                    det_failures += 1
    assert det_failures == 0, (
        f"[FAIL] Determinism: {det_failures}/{det_checks} runs produced "
        f"different results with same inputs")
    print(f"  Test 5 (determinism): PASSED  ({det_checks} paired runs)")

    osu_causality_violations = 0
    osu_causality_checks = 0
    for ep in sample_eps[:10]:
        steps = ep.steps
        for q in ep.queries[:1]:
            up_to = q["time"]
            if up_to < 4:
                continue
            m = OSUMem()
            m.build(steps, up_to)
            for osu in m.osus:
                for sid in osu.member_ids:
                    osu_causality_checks += 1
                    if sid >= up_to:
                        osu_causality_violations += 1
    assert osu_causality_violations == 0, (
        f"[FAIL] OSU causality: {osu_causality_violations}/{osu_causality_checks} "
        f"OSU member steps reference future (>= up_to)")
    print(f"  Test 6 (OSU member causality): PASSED  "
          f"({osu_causality_checks} member-step checks)")

    identity_violations = 0
    identity_checks = 0
    for ep in sample_eps[:10]:
        steps = ep.steps
        for q in ep.queries[:1]:
            up_to = q["time"]
            if up_to < 4:
                continue
            for mname in ["OSU-Mem", "OSU-Mem (no novelty)", "OSU-Mem + GF"]:
                method = make_method(mname)
                method.build(steps, up_to)
                ctx = method.retrieve(q["query_emb"], 256, steps, up_to)
                identity_checks += 1

                l1_lhs = ctx.total_candidate_tokens
                l1_rhs = ctx.slot_duplicate_tokens + ctx.unique_candidate_tokens
                if abs(l1_lhs - l1_rhs) > 0:
                    identity_violations += 1

                l2_lhs = ctx.unique_candidate_tokens
                l2_rhs = (ctx.greedy_selected_tokens + ctx.sem_dedup_blocked_tokens
                          + ctx.budget_overflow_tokens + ctx.greedy_not_reached_tokens)
                if abs(l2_lhs - l2_rhs) > 0:
                    identity_violations += 1
    assert identity_violations == 0, (
        f"[FAIL] Funnel identity: {identity_violations} violations "
        f"in {identity_checks} checks")
    print(f"  Test 7 (funnel accounting identities): PASSED  "
          f"({identity_checks} checks, both layers)")

    print("  ALL 7 INVARIANT TESTS PASSED.")


def generate_plots(main_results, episodes):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import matplotlib.ticker as mticker
    except ImportError:
        print("[WARN] matplotlib not available, skipping plot generation.")
        return

    plt.rcParams.update({
        'font.size': 11,
        'axes.labelsize': 12,
        'axes.titlesize': 13,
        'legend.fontsize': 9,
        'figure.dpi': 150,
    })

    C = {
        "OSU-Mem": "#d62728",
        "OSU-Mem (disjoint)": "#ff7f0e",
        "OSU-Mem (no novelty)": "#e377c2",
        "OSU-Mem (OSU novelty only)": "#ff9896",
        "OSU-Mem (step dedup only)": "#c5b0d5",
        "OSU-Mem (sim only)": "#bcbd22",
        "OSU-Mem (summaries first)": "#17becf",
        "OSU-Mem (global fallback)": "#9467bd",
        "OSU-Mem + GF": "#e6550d",
        "Flat Vector": "#1f77b4",
        "Flat + MMR": "#2ca02c",
        "Coverage-Aware": "#8c564b",
        "Tree Abstraction": "#7f7f7f",
        "Disjoint Hierarchy": "#aec7e8",
        "Budget-Trunc Replay": "#c7c7c7",
        "Periodic Summary": "#98df8a",
    }
    def gc(name):
        return C.get(name, "#333333")

    fig, ax = plt.subplots(1, 1, figsize=(7, 4.5))
    plot_methods = ["Flat Vector", "Flat + MMR", "Coverage-Aware",
                    "Disjoint Hierarchy", "Tree Abstraction",
                    "OSU-Mem", "OSU-Mem (disjoint)", "OSU-Mem + GF"]
    for name in plot_methods:
        if name not in main_results:
            continue
        xs = sorted(main_results[name].keys())
        ys = [main_results[name][b]["evidence_hit_2_mean"] for b in xs]
        ci = [main_results[name][b]["evidence_hit_2_ci95"] for b in xs]
        lw = 2.5 if "OSU-Mem" == name else 1.5
        ls = "-" if name.startswith("OSU") else "--"
        marker = "o" if name.startswith("OSU") else "s"
        ax.errorbar(xs, ys, yerr=ci, label=name, color=gc(name),
                    linewidth=lw, linestyle=ls, marker=marker, markersize=5,
                    capsize=3)
    ax.set_xlabel("Memory Budget (tokens)")
    ax.set_ylabel("Hit@2 (≥2 evidence steps retrieved)")
    ax.set_title("Evidence Retrieval vs. Budget")
    ax.legend(loc="upper left", framealpha=0.9)
    ax.set_xticks(BUDGETS)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig("fig1_hit2_vs_budget.png")
    plt.close(fig)
    print("  Saved fig1_hit2_vs_budget.png")

    fig, ax = plt.subplots(1, 1, figsize=(7, 4.5))
    for name in plot_methods:
        if name not in main_results:
            continue
        xs = sorted(main_results[name].keys())
        ys = [main_results[name][b]["recall_mean"] for b in xs]
        ci = [main_results[name][b]["recall_ci95"] for b in xs]
        lw = 2.5 if "OSU-Mem" == name else 1.5
        ls = "-" if name.startswith("OSU") else "--"
        marker = "o" if name.startswith("OSU") else "s"
        ax.errorbar(xs, ys, yerr=ci, label=name, color=gc(name),
                    linewidth=lw, linestyle=ls, marker=marker, markersize=5,
                    capsize=3)
    ax.set_xlabel("Memory Budget (tokens)")
    ax.set_ylabel("Evidence Recall")
    ax.set_title("Evidence Recall vs. Budget")
    ax.legend(loc="upper left", framealpha=0.9)
    ax.set_xticks(BUDGETS)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig("fig2_recall_vs_budget.png")
    plt.close(fig)
    print("  Saved fig2_recall_vs_budget.png")

    mid = MID_BUDGET
    fig, ax = plt.subplots(1, 1, figsize=(9, 4.5))
    bar_methods = ["Budget-Trunc Replay", "Flat Vector", "Tree Abstraction",
                   "OSU-Mem (disjoint)", "OSU-Mem", "OSU-Mem + GF"]
    x = np.arange(len(bar_methods))
    w = 0.35
    near_vals = [main_results[n][mid]["near_recall_mean"] for n in bar_methods]
    far_vals  = [main_results[n][mid]["far_recall_mean"]  for n in bar_methods]
    bars1 = ax.bar(x - w/2, near_vals, w, label=f"Near (≤{NEAR_FAR_THRESHOLD} steps back)",
                   color="#4c72b0", alpha=0.85)
    bars2 = ax.bar(x + w/2, far_vals,  w, label=f"Far (>{NEAR_FAR_THRESHOLD} steps back)",
                   color="#dd8452", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace("Budget-Trunc ", "B-T ") for n in bar_methods],
                       rotation=15, ha="right", fontsize=9)
    ax.set_ylabel("Recall")
    ax.set_title(f"Near vs. Far Evidence Recall (Budget={mid})")
    ax.legend()
    ax.grid(True, axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig("fig3_near_far_recall.png")
    plt.close(fig)
    print("  Saved fig3_near_far_recall.png")

    mid = MID_BUDGET
    fig, ax = plt.subplots(1, 1, figsize=(8.5, 5))
    abl_internal = ["OSU-Mem (sim only)", "OSU-Mem (disjoint)",
                    "OSU-Mem (summaries first)", "OSU-Mem (no novelty)",
                    "OSU-Mem (step dedup only)", "OSU-Mem (OSU novelty only)",
                    "OSU-Mem", "OSU-Mem + GF"]
    abl_display = {
        "OSU-Mem (sim only)":        "OSU-Mem w/o multi-view",
        "OSU-Mem (disjoint)":        "OSU-Mem w/o overlap",
        "OSU-Mem (summaries first)": "OSU-Mem w/ summaries-first packing",
        "OSU-Mem (no novelty)":      "OSU-Mem w/o novelty",
        "OSU-Mem (step dedup only)": "OSU-Mem w/o OSU-level novelty",
        "OSU-Mem (OSU novelty only)":"OSU-Mem w/o step-level dedup",
        "OSU-Mem":                   "OSU-Mem (full)",
        "OSU-Mem + GF":              "OSU-Mem + global fill",
    }
    abl_recall = [main_results[n][mid]["recall_mean"] for n in abl_internal]
    abl_ci     = [main_results[n][mid]["recall_ci95"] for n in abl_internal]
    colors     = [gc(n) for n in abl_internal]
    display_names = [abl_display.get(n, n) for n in abl_internal]
    y_pos = np.arange(len(abl_internal))
    ax.barh(y_pos, abl_recall, xerr=abl_ci, color=colors, alpha=0.85,
            capsize=3, height=0.6)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(display_names, fontsize=9)
    ax.set_xlabel("Evidence Recall")
    ax.set_title(f"Ablation Study — Recall at Budget={mid}")
    full_recall = main_results["OSU-Mem"][mid]["recall_mean"]
    ax.axvline(x=full_recall, color='#d62728', linestyle=':', alpha=0.5, linewidth=1)
    ax.grid(True, axis='x', alpha=0.3)
    fig.tight_layout()
    fig.savefig("fig4_ablation_recall.png")
    plt.close(fig)
    print("  Saved fig4_ablation_recall.png")

    fig, ax = plt.subplots(1, 1, figsize=(7, 4.5))
    scatter_methods = ["Flat Vector", "Flat + MMR", "Coverage-Aware",
                       "Disjoint Hierarchy", "Tree Abstraction",
                       "OSU-Mem", "OSU-Mem + GF"]
    for name in scatter_methods:
        r = main_results[name][mid]
        ax.scatter(r["retrieve_only_latency_ms"], r["evidence_hit_2_mean"],
                   s=100, color=gc(name), zorder=5, edgecolors='white', linewidth=0.5)
        ax.annotate(name, (r["retrieve_only_latency_ms"], r["evidence_hit_2_mean"]),
                    fontsize=8, textcoords="offset points", xytext=(5, 5))
    ax.set_xlabel("Retrieve-only Latency (ms)")
    ax.set_ylabel("Hit@2")
    ax.set_title(f"Effectiveness vs. Latency (Budget={mid})")
    ax.annotate("Periodic Summary omitted for readability (see fig5b)",
                xy=(0.02, 0.02), xycoords='axes fraction', fontsize=7, color='gray')
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig("fig5_latency_vs_hit2.png")
    plt.close(fig)
    print("  Saved fig5_latency_vs_hit2.png")

    fig, ax = plt.subplots(1, 1, figsize=(7, 4.5))
    scatter_all = ["Flat Vector", "Flat + MMR", "Coverage-Aware",
                   "Disjoint Hierarchy", "Tree Abstraction",
                   "Periodic Summary", "OSU-Mem", "OSU-Mem + GF"]
    for name in scatter_all:
        r = main_results[name][mid]
        ax.scatter(r["retrieve_only_latency_ms"], r["evidence_hit_2_mean"],
                   s=100, color=gc(name), zorder=5, edgecolors='white', linewidth=0.5)
        ax.annotate(name, (r["retrieve_only_latency_ms"], r["evidence_hit_2_mean"]),
                    fontsize=8, textcoords="offset points", xytext=(5, 5))
    ax.set_xlabel("Retrieve-only Latency (ms)")
    ax.set_ylabel("Hit@2")
    ax.set_title(f"Effectiveness vs. Latency — All Methods (Budget={mid})")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig("fig5b_latency_vs_hit2_all.png")
    plt.close(fig)
    print("  Saved fig5b_latency_vs_hit2_all.png")

    fig, ax = plt.subplots(1, 1, figsize=(8.5, 5.5))
    pareto_methods = ["Flat Vector", "Flat + MMR", "Coverage-Aware",
                      "Disjoint Hierarchy", "Tree Abstraction",
                      "Periodic Summary", "OSU-Mem", "OSU-Mem + GF"]
    for name in pareto_methods:
        r = main_results[name][mid]
        lat = r["amortized_total_latency_ms"]
        h2 = r["evidence_hit_2_mean"]
        storage_kb = r["total_bytes"] / 1024 if r["total_bytes"] > 0 else 10
        bsize = max(30, min(400, storage_kb * 1.2))
        ax.scatter(lat, h2, s=bsize, color=gc(name), zorder=5,
                   alpha=0.7, edgecolors='black', linewidth=0.5)
        ax.annotate(f"{name}\n({storage_kb:.0f}KB, {lat:.1f}ms)",
                    (lat, h2), fontsize=7, textcoords="offset points",
                    xytext=(8, 6), ha='left',
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='white',
                              alpha=0.7, edgecolor='none'))
    ax.set_xlabel("Amortized Latency (ms) — build + retrieve")
    ax.set_ylabel("Hit@2")
    ax.set_title(f"Pareto Efficiency: Quality vs. Cost (Budget={mid})\n"
                 f"Bubble size ∝ storage footprint")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig("fig5c_pareto_efficiency.png")
    plt.close(fig)
    print("  Saved fig5c_pareto_efficiency.png")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    eff_methods = ["Flat Vector", "Flat + MMR", "Tree Abstraction",
                   "OSU-Mem", "OSU-Mem + GF"]
    metric_labels = [
        ("evidence_hit_2_mean", "Hit@2"),
        ("recall_mean", "Recall"),
        ("far_recall_mean", "Far Recall"),
    ]
    for ax_i, (mk, ml) in enumerate(metric_labels):
        ax = axes[ax_i]
        for name in eff_methods:
            xs = sorted(main_results[name].keys())
            ys = [main_results[name][b][mk] for b in xs]
            lw = 2.5 if name == "OSU-Mem" else 1.5
            ls = "-" if name.startswith("OSU") else "--"
            marker = "o" if name.startswith("OSU") else "s"
            ax.plot(xs, ys, label=name, color=gc(name),
                    linewidth=lw, linestyle=ls, marker=marker, markersize=5)
        ax.set_xlabel("Budget (tokens)")
        ax.set_ylabel(ml)
        ax.set_title(ml)
        ax.set_xticks(BUDGETS)
        ax.grid(True, alpha=0.3)
        if ax_i == 0:
            ax.legend(fontsize=7, loc="upper left")
    fig.suptitle("Performance across Budgets: OSU-Mem vs. Key Baselines", fontsize=12)
    fig.tight_layout()
    fig.savefig("fig5d_efficiency_across_budgets.png")
    plt.close(fig)
    print("  Saved fig5d_efficiency_across_budgets.png")

    print("  (fig6 generated in M_MAX sweep section)")

    fig, ax = plt.subplots(1, 1, figsize=(7, 4.5))
    for name in plot_methods:
        if name not in main_results:
            continue
        xs = sorted(main_results[name].keys())
        ys = [main_results[name][b]["evidence_hit_1_mean"] for b in xs]
        ci = [main_results[name][b]["evidence_hit_1_ci95"] for b in xs]
        lw = 2.5 if "OSU-Mem" == name else 1.5
        ls = "-" if name.startswith("OSU") else "--"
        marker = "o" if name.startswith("OSU") else "s"
        ax.errorbar(xs, ys, yerr=ci, label=name, color=gc(name),
                    linewidth=lw, linestyle=ls, marker=marker, markersize=5,
                    capsize=3)
    ax.set_xlabel("Memory Budget (tokens)")
    ax.set_ylabel("Hit@1 (≥1 evidence step retrieved)")
    ax.set_title("Evidence Hit@1 vs. Budget")
    ax.legend(loc="upper left", framealpha=0.9)
    ax.set_xticks(BUDGETS)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig("fig7_hit1_vs_budget.png")
    plt.close(fig)
    print("  Saved fig7_hit1_vs_budget.png")

    fig, ax = plt.subplots(1, 1, figsize=(7.2, 4.5))
    runtime_methods = ["Flat Vector", "Flat + MMR", "Coverage-Aware",
                       "Disjoint Hierarchy", "Tree Abstraction", "OSU-Mem"]
    x = np.arange(len(runtime_methods))
    build_vals = [main_results[n][mid]["build_update_latency_ms"] for n in runtime_methods]
    ret_vals = [main_results[n][mid]["retrieve_only_latency_ms"] for n in runtime_methods]
    ax.bar(x, build_vals, label="Build/update", alpha=0.8)
    ax.bar(x, ret_vals, bottom=build_vals, label="Retrieve-only", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(runtime_methods, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("Latency (ms)")
    ax.set_title(f"Latency Breakdown (Budget={mid})")
    ax.legend()
    ax.grid(True, axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig("fig8_latency_breakdown.png")
    plt.close(fig)
    print("  Saved fig8_latency_breakdown.png")


def generate_mmax_plot(sweep_results):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    ms = sorted(sweep_results.keys())
    recalls = [sweep_results[m]["recall_mean"] for m in ms]
    hit2s   = [sweep_results[m]["evidence_hit_2_mean"] for m in ms]
    hit1s   = [sweep_results[m]["evidence_hit_1_mean"] for m in ms]
    ovls    = [sweep_results[m].get("candidate_pool_overlap_mean", sweep_results[m].get("candidate_overlap_mean", 0)) for m in ms]
    dedups  = [sweep_results[m].get("semantic_dedup_skip_ratio_mean", sweep_results[m].get("soft_dedup_ratio_mean", 0)) for m in ms]

    ax1.plot(ms, recalls, 'o-', color="#d62728", linewidth=2, label="Recall")
    ax1.plot(ms, hit2s, 's--', color="#1f77b4", linewidth=2, label="Hit@2")
    ax1.plot(ms, hit1s, '^:', color="#2ca02c", linewidth=1.5, label="Hit@1")
    ax1.set_xlabel("M_MAX (max OSU memberships per step)")
    ax1.set_ylabel("Score")
    ax1.set_title("Performance vs. Overlap Degree")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_xticks(ms)
    for i in range(len(ms) - 1):
        if abs(recalls[i] - recalls[i+1]) < 0.001:
            ax1.axvline(x=ms[i], color='gray', linestyle=':', alpha=0.6)
            ax1.annotate(f"saturates at M={ms[i]}\n(max raw membership=5)",
                        xy=(ms[i], recalls[i]), fontsize=8,
                        textcoords="offset points", xytext=(8, -20),
                        arrowprops=dict(arrowstyle='->', color='gray', lw=0.8),
                        color='gray')
            break

    ax2.plot(ms, ovls, 'o-', color="#ff7f0e", linewidth=2, label="Candidate Pool Overlap")
    ax2.plot(ms, dedups, 's--', color="#2ca02c", linewidth=2, label="Soft Dedup Ratio")
    ax2.set_xlabel("M_MAX")
    ax2.set_ylabel("Ratio")
    ax2.set_title("Candidate Overlap & Semantic Dedup vs. M_MAX")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_xticks(ms)

    fig.tight_layout()
    fig.savefig("fig6_mmax_sweep.png")
    plt.close(fig)
    print("  Saved fig6_mmax_sweep.png")


def run_experiments():
    print("=" * 90)
    print("OSU-Mem Reproduction")
    print("  Benchmark type: MECHANISM-DRIVEN SYNTHETIC VALIDATION")
    print("  (query/evidence aligned to latent event/entity/tool/subgoal basis;")
    print("   naturally rewards semantic grouping and multi-view indexing)")
    print("  NOTE: intended for mechanism validation, not neutral end-task benchmarking.")
    print(f"  M_MAX={M_MAX}, query noise_scale={QUERY_NOISE_SCALE}")
    print(f"  LAMBDA_NOV={LAMBDA_NOV}, ADAPTIVE_K_DIVISOR={ADAPTIVE_K_DIVISOR}")
    print(f"  STRUCTURAL_NOVELTY_WEIGHT={STRUCTURAL_NOVELTY_WEIGHT}")
    print(f"  NOVELTY_BUDGET_THRESHOLD={NOVELTY_BUDGET_THRESHOLD}")
    print(f"  STRUCT_DEDUP_PROXIMITY={STRUCT_DEDUP_PROXIMITY}")
    print("=" * 90)

    run_config = {
        "seed": SEED,
        "num_episodes": NUM_EPISODES,
        "budgets": BUDGETS,
        "mid_budget": MID_BUDGET,
        "embed_dim": EMBED_DIM,
        "traj_len_range": list(TRAJ_LEN_RANGE),
        "tokens_per_step": TOKENS_PER_STEP,
        "m_max": M_MAX,
        "k_sim": K_SIM,
        "sim_rebuild_period": SIM_REBUILD_PERIOD,
        "delta_gap": DELTA_GAP,
        "f_min": F_MIN,
        "s_max": S_MAX,
        "osu_summary_tokens": OSU_SUMMARY_TOKENS,
        "top_k_osus": TOP_K_OSUS,
        "candidates_per_osu": CANDIDATES_PER_OSU,
        "soft_dedup_thresh": SOFT_DEDUP_THRESH,
        "near_far_threshold": NEAR_FAR_THRESHOLD,
        "query_noise_scale": QUERY_NOISE_SCALE,
        "m_max_sweep": M_MAX_SWEEP,
        "lambda_nov": LAMBDA_NOV,
        "adaptive_k_divisor": ADAPTIVE_K_DIVISOR,
        "structural_novelty_weight": STRUCTURAL_NOVELTY_WEIGHT,
        "novelty_budget_threshold": NOVELTY_BUDGET_THRESHOLD,
        "struct_dedup_proximity": STRUCT_DEDUP_PROXIMITY,
    }
    print("\n  Run config:")
    for k, v in run_config.items():
        print(f"    {k}: {v}")

    if MID_BUDGET not in BUDGETS:
        BUDGETS.append(MID_BUDGET)
        BUDGETS.sort()
        print(f"  [WARN] MID_BUDGET={MID_BUDGET} was not in BUDGETS; added automatically.")

    print("\n[1/7] Generating synthetic benchmark...")
    episodes = SyntheticBenchmark(NUM_EPISODES, SEED).generate()
    total_q = sum(len(ep.queries) for ep in episodes)
    lens = [ep.trajectory_length for ep in episodes]
    ev_counts = []
    for ep in episodes:
        for q in ep.queries:
            ev_counts.append(len(q["evidence_ids"]))
    print(f"  Episodes: {len(episodes)}, Queries: {total_q}")
    print(f"  Traj lengths: {np.mean(lens):.1f}\u00b1{np.std(lens):.1f} [{min(lens)}-{max(lens)}]")
    print(f"  Evidence steps/query: {np.mean(ev_counts):.1f}\u00b1{np.std(ev_counts):.1f}")
    print(f"  MID_BUDGET={MID_BUDGET}, Slots at MID: ~{MID_BUDGET // TOKENS_PER_STEP} steps")
    print(f"  M_MAX={M_MAX}, SOFT_DEDUP_THRESH={SOFT_DEDUP_THRESH}, NEAR_FAR_THRESHOLD={NEAR_FAR_THRESHOLD}")
    print(f"  QUERY_NOISE_SCALE={QUERY_NOISE_SCALE}")

    print("\n[2/7] Running invariant tests...")
    run_invariant_tests(episodes)

    evaluator = Evaluator(episodes)

    baseline_names = [
        "No LT Memory", "Budget-Trunc Replay", "Sliding Window",
        "Periodic Summary", "Flat Vector", "Flat + MMR",
        "Coverage-Aware", "Disjoint Hierarchy", "Tree Abstraction",
    ]
    osu_variant_names = [
        "OSU-Mem", "OSU-Mem + GF", "OSU-Mem (disjoint)", "OSU-Mem (sim only)",
        "OSU-Mem (no novelty)", "OSU-Mem (OSU novelty only)",
        "OSU-Mem (step dedup only)", "OSU-Mem (summaries first)",
        "OSU-Mem (global fallback)",
    ]
    all_method_names = baseline_names + osu_variant_names

    print("\n[3/7] Main experiments...")
    main_results = {}
    for mname in all_method_names:
        main_results[mname] = {}
        for budget in BUDGETS:
            method = make_method(mname)
            r = evaluator.evaluate_method(method, budget)
            main_results[mname][budget] = r
            print(f"  {mname:32s} B={budget:>5d}  "
                  f"EvSucc={r['evidence_success_mean']:.3f}\u00b1{r['evidence_success_ci95']:.3f}  "
                  f"Hit1={r['evidence_hit_1_mean']:.3f}  "
                  f"Hit2={r['evidence_hit_2_mean']:.3f}\u00b1{r['evidence_hit_2_ci95']:.3f}  "
                  f"Recall={r['recall_mean']:.3f}\u00b1{r['recall_ci95']:.3f}  "
                  f"SemDd={r['soft_dedup_ratio_mean']:.3f}  "
                  f"BldMs={r['build_update_latency_ms']:.1f}  "
                  f"RetMs={r['retrieve_only_latency_ms']:.1f}")

    print("\n[4/7] Reporting tables...")

    print("\n" + "=" * 150)
    print("TABLE 1: Evidence Retrieval Success")
    print("=" * 150)
    header = f"{'Method':34s}"
    for b in BUDGETS:
        header += f" | B={b:>5d} Hit1  | B={b:>5d} Hit2  | B={b:>5d} EvAll"
    print(header)
    print("-" * len(header))
    for mname in all_method_names:
        row = f"{mname:34s}"
        for b in BUDGETS:
            r = main_results[mname][b]
            row += (f" | {r['evidence_hit_1_mean']:>11.3f}"
                    f" | {r['evidence_hit_2_mean']:>11.3f}"
                    f" | {r['evidence_success_mean']:>11.3f}")
        print(row)

    mid = MID_BUDGET
    print(f"\n{'='*130}")
    print(f"TABLE 2: Recall & Token Breakdown (Budget={mid})")
    print(f"{'='*130}")
    header = (f"{'Method':30s} | {'Recall':>6s} | {'Near':>6s} | {'Far':>6s} | "
              f"{'StepTk':>6s} | {'SumTk':>5s} | {'SumRat':>6s} | {'Uniq':>5s} | "
              f"{'EntCov':>6s} | {'CandOvl':>7s} | {'SemDd':>6s} | {'DupW':>6s}")
    print(header)
    print("-" * len(header))
    for mname in all_method_names:
        r = main_results[mname][mid]
        print(f"{mname:30s} | {r['recall_mean']:>6.3f} | {r['near_recall_mean']:>6.3f} | "
              f"{r['far_recall_mean']:>6.3f} | {r['step_tokens_mean']:>6.1f} | "
              f"{r['summary_tokens_mean']:>5.1f} | {r['summary_ratio_mean']:>6.3f} | "
              f"{r['unique_steps_mean']:>5.1f} | {r['entity_coverage_mean']:>6.1f} | "
              f"{r.get('candidate_pool_overlap_mean', r.get('candidate_overlap_mean', 0)):>7.3f} | "
              f"{r.get('semantic_dedup_skip_ratio_mean', r.get('soft_dedup_ratio_mean', 0)):>6.3f} | "
              f"{r.get('prompt_duplicate_waste_ratio_mean', 0):>6.3f}")

    print(f"\n{'='*130}")
    print(f"TABLE 3: Latency Breakdown & Approx. Storage (Budget={mid})")
    print("  ColdBld = full build from scratch on fresh instance at full trajectory length")
    print("  PerQBld = per-query build (benefits from sim-OSU cache for OSU methods)")
    print("  Retr    = retrieve-only (excludes any lazy cache materialization)")
    print(f"{'='*130}")
    header = (f"{'Method':30s} | {'ColdBld(ms)':>11s} | {'PerQBld(ms)':>11s} | "
              f"{'Retr(ms)':>9s} | {'RetrP95':>7s} | "
              f"{'Amort(ms)':>9s} | {'Idx+Meta(KB)':>12s} | {'Total(KB)':>10s}")
    print(header)
    print("-" * len(header))
    table3_names = baseline_names + ["OSU-Mem", "OSU-Mem + GF"]
    for mname in table3_names:
        r = main_results[mname][mid]
        print(f"{mname:30s} | {r['cold_build_latency_ms']:>11.2f} | {r['build_update_latency_ms']:>11.2f} | "
              f"{r['retrieve_only_latency_ms']:>9.2f} | {r['retrieve_only_p95_ms']:>7.2f} | "
              f"{r['amortized_total_latency_ms']:>9.2f} | {r['index_metadata_bytes']/1024:>12.1f} | "
              f"{r['total_bytes']/1024:>10.1f}")

    print(f"\n{'='*140}")
    print(f"TABLE 3b: Pareto Efficiency — Quality per Unit of Cost (Budget={mid})")
    print("  Hit2/ms = Hit@2 per ms amortized latency (higher is better)")
    print("  Hit2/KB = Hit@2 per KB storage (higher is better)")
    print("  Pareto-dominates: method X dominates Y if X is better on ALL of Hit@2, latency, storage")
    print(f"{'='*140}")
    pareto_names = ["Flat Vector", "Flat + MMR", "Coverage-Aware",
                    "Disjoint Hierarchy", "Tree Abstraction",
                    "Periodic Summary", "OSU-Mem", "OSU-Mem + GF"]
    header = (f"{'Method':30s} | {'Hit@2':>6s} | {'Recall':>6s} | {'FarRec':>6s} | "
              f"{'Amort(ms)':>9s} | {'Store(KB)':>9s} | "
              f"{'Hit2/ms':>8s} | {'Hit2/KB':>8s} | {'Dominates':30s}")
    print(header)
    print("-" * len(header))

    pareto_data = {}
    for mname in pareto_names:
        r = main_results[mname][mid]
        pareto_data[mname] = {
            "hit2": r["evidence_hit_2_mean"],
            "recall": r["recall_mean"],
            "far_recall": r["far_recall_mean"],
            "latency": r["amortized_total_latency_ms"],
            "storage": r["total_bytes"] / 1024,
        }
    for mname in pareto_names:
        d = pareto_data[mname]
        hit2_per_ms = d["hit2"] / max(0.001, d["latency"])
        hit2_per_kb = d["hit2"] / max(0.1, d["storage"])
        dominated = []
        for other in pareto_names:
            if other == mname:
                continue
            od = pareto_data[other]
            if (d["hit2"] >= od["hit2"] and d["latency"] <= od["latency"]
                    and d["storage"] <= od["storage"]
                    and (d["hit2"] > od["hit2"] or d["latency"] < od["latency"]
                         or d["storage"] < od["storage"])):
                dominated.append(other)
        dom_str = ", ".join(dominated) if dominated else "—"
        print(f"{mname:30s} | {d['hit2']:>6.3f} | {d['recall']:>6.3f} | {d['far_recall']:>6.3f} | "
              f"{d['latency']:>9.2f} | {d['storage']:>9.1f} | "
              f"{hit2_per_ms:>8.4f} | {hit2_per_kb:>8.5f} | {dom_str:30s}")

    coarse_diag = diagnose_long_trajectory_degradation(episodes)
    main_results["_coarse_retrieval_diagnostic"] = coarse_diag

    print(f"\n{'='*85}")
    print(f"TABLE 4: Hit2 by Trajectory Length (Budget={mid})")
    print(f"{'='*85}")
    key_names = ["Flat Vector", "Tree Abstraction",
                 "OSU-Mem", "OSU-Mem (disjoint)",
                 "OSU-Mem (no novelty)", "OSU-Mem (global fallback)",
                 "OSU-Mem + GF"]
    header = f"{'Method':32s} | {'Short':>8s} | {'Medium':>8s} | {'Long':>8s}"
    print(header)
    print("-" * len(header))
    length_bucket_results = {}
    for mname in key_names:
        strat = evaluator.evaluate_by_length(mname, mid)
        length_bucket_results[mname] = {}
        row = f"{mname:32s}"
        for bucket in ["short", "medium", "long"]:
            h2 = strat.get(bucket, {}).get('evidence_hit_2_mean', float('nan'))
            recall = strat.get(bucket, {}).get('recall_mean', float('nan'))
            far = strat.get(bucket, {}).get('far_recall_mean', float('nan'))
            n_ep = strat.get(bucket, {}).get('n_episodes', 0)
            length_bucket_results[mname][bucket] = {
                "hit2": h2, "recall": recall, "far_recall": far, "n_episodes": n_ep
            }
            row += f" | {h2:>8.3f}"
        print(row)
    main_results["_length_bucket_analysis"] = {
        "budget": mid,
        "methods": length_bucket_results
    }

    print(f"\n{'='*130}")
    print(f"TABLE 5: Ablation Study (Budget={mid})")
    print(f"{'='*130}")
    abl_names = ["OSU-Mem", "OSU-Mem (OSU novelty only)", "OSU-Mem (step dedup only)",
                 "OSU-Mem (no novelty)", "OSU-Mem (disjoint)", "OSU-Mem (sim only)",
                 "OSU-Mem (summaries first)", "OSU-Mem (global fallback)",
                 "OSU-Mem + GF"]
    header = (f"{'Variant':32s} | {'EvAll':>6s} | {'Hit1':>6s} | {'Hit2':>6s} | {'Recall':>6s} | "
              f"{'FarRec':>6s} | {'Uniq':>5s} | {'CandOvl':>7s} | {'SemDd':>6s} | {'DupW':>6s} | {'SumRat':>6s}")
    print(header)
    print("-" * len(header))
    for name in abl_names:
        r = main_results[name][mid]
        print(f"{name:32s} | {r['evidence_success_mean']:>6.3f} | "
              f"{r['evidence_hit_1_mean']:>6.3f} | "
              f"{r['evidence_hit_2_mean']:>6.3f} | "
              f"{r['recall_mean']:>6.3f} | {r['far_recall_mean']:>6.3f} | "
              f"{r['unique_steps_mean']:>5.1f} | "
              f"{r.get('candidate_pool_overlap_mean', r.get('candidate_overlap_mean', 0)):>7.3f} | "
              f"{r.get('semantic_dedup_skip_ratio_mean', r.get('soft_dedup_ratio_mean', 0)):>6.3f} | "
              f"{r.get('prompt_duplicate_waste_ratio_mean', 0):>6.3f} | "
              f"{r['summary_ratio_mean']:>6.3f}")

    print(f"\n{'='*120}")
    print(f"TABLE 5b: Redundancy Control Decomposition — diagnostic (Budget={mid})")
    print("  Diagnostic only. In this synthetic benchmark, novelty changes")
    print("  redundancy flow more clearly than end-task effectiveness.")
    print(f"{'='*120}")
    nov_names = ["OSU-Mem (no novelty)", "OSU-Mem (step dedup only)",
                 "OSU-Mem (OSU novelty only)", "OSU-Mem"]
    header = (f"{'Variant':32s} | {'Recall':>6s} | {'Hit2':>6s} | {'FarRec':>6s} | "
              f"{'CandOvl':>7s} | {'SemDd':>6s} | {'SemDdU':>6s} | {'DupW':>6s}")
    print(header)
    print("-" * len(header))
    for name in nov_names:
        r = main_results[name][mid]
        print(f"{name:32s} | {r['recall_mean']:>6.3f} | {r['evidence_hit_2_mean']:>6.3f} | "
              f"{r['far_recall_mean']:>6.3f} | "
              f"{r.get('candidate_pool_overlap_mean', r.get('candidate_overlap_mean', 0)):>7.3f} | "
              f"{r.get('semantic_dedup_skip_ratio_mean', r.get('soft_dedup_ratio_mean', 0)):>6.3f} | "
              f"{r.get('semantic_dedup_ratio_unique_mean', 0):>6.3f} | "
              f"{r.get('prompt_duplicate_waste_ratio_mean', 0):>6.3f}")

    print(f"\n{'='*100}")
    print("TABLE 6: Hit2 vs Budget")
    print(f"{'='*100}")
    tradeoff_names = ["Flat Vector", "Flat + MMR", "Coverage-Aware",
                      "Disjoint Hierarchy", "Tree Abstraction",
                      "OSU-Mem", "OSU-Mem (no novelty)", "OSU-Mem (global fallback)",
                      "OSU-Mem + GF"]
    header = f"{'Method':32s}"
    for b in BUDGETS:
        header += f" | B={b:>5d}"
    print(header)
    print("-" * len(header))
    for name in tradeoff_names:
        row = f"{name:32s}"
        for b in BUDGETS:
            row += f" | {main_results[name][b]['evidence_hit_2_mean']:>7.3f}"
        print(row)

    print(f"\n{'='*85}")
    print(f"TABLE 7: Thread Coverage Diagnostics (Budget={mid})")
    print(f"{'='*85}")
    header = f"{'Method':32s} | {'EntCov':>6s} | {'ToolCov':>7s} | {'SGCov':>5s}"
    print(header)
    print("-" * len(header))
    for mname in all_method_names:
        r = main_results[mname][mid]
        print(f"{mname:32s} | {r['entity_coverage_mean']:>6.1f} | "
              f"{r['tool_coverage_mean']:>7.1f} | "
              f"{r['subgoal_coverage_mean']:>5.1f}")

    print("\n[5/7] Sweep experiments & significance tests...")

    print(f"\n{'='*110}")
    print(f"TABLE 8: Overlap Degree Sweep — M_MAX (Budget={mid})")
    print(f"{'='*110}")
    header = (f"{'M_MAX':>6s} | {'EvAll':>6s} | {'Hit1':>6s} | {'Hit2':>6s} | {'Recall':>6s} | "
              f"{'FarRec':>6s} | {'Uniq':>5s} | {'CandOvl':>7s} | {'SemDd':>6s} | {'DupW':>6s}")
    print(header)
    print("-" * len(header))
    sweep_results = {}
    for m_val in M_MAX_SWEEP:
        sweep_method = OSUMemOverlapSweep(m_val)
        r = evaluator.evaluate_method(sweep_method, mid)
        sweep_results[m_val] = r
        print(f"{m_val:>6d} | {r['evidence_success_mean']:>6.3f} | "
              f"{r['evidence_hit_1_mean']:>6.3f} | "
              f"{r['evidence_hit_2_mean']:>6.3f} | "
              f"{r['recall_mean']:>6.3f} | {r['far_recall_mean']:>6.3f} | "
              f"{r['unique_steps_mean']:>5.1f} | "
              f"{r.get('candidate_pool_overlap_mean', r.get('candidate_overlap_mean', 0)):>7.3f} | "
              f"{r.get('semantic_dedup_skip_ratio_mean', r.get('soft_dedup_ratio_mean', 0)):>6.3f} | "
              f"{r.get('prompt_duplicate_waste_ratio_mean', 0):>6.3f}")

    diagnose_mmax_saturation(episodes)

    print(f"\n{'='*155}")
    print(f"TABLE 10: Token-Mass Redundancy Funnel (Budget={mid})")
    print("  LAYER 1: TotalCandTk = SlotDupTk + UniqCandTk   (slot-level duplication)")
    print("  LAYER 2: UniqCandTk  = GreedySelTk + SemDedTk + BudOvflTk + NotReachTk   (greedy outcomes)")
    print("  N/A = metric not applicable to baselines (no OSU candidate pool)")
    print(f"{'='*155}")
    funnel_names = ["OSU-Mem", "OSU-Mem (no novelty)", "OSU-Mem (step dedup only)",
                    "OSU-Mem (OSU novelty only)", "OSU-Mem (disjoint)",
                    "OSU-Mem (summaries first)", "OSU-Mem + GF",
                    "OSU-Mem (global fallback)"]
    header = (f"{'Variant':34s} | {'TotCandTk':>9s} | {'SlotDupTk':>9s} | {'UniqCandTk':>10s} | "
              f"{'GreedySelTk':>11s} | {'SemDedTk':>8s} | {'BudOvflTk':>9s} | {'NotReachTk':>10s} | "
              f"{'BudUtil':>7s}")
    print(header)
    print("-" * len(header))
    for name in funnel_names:
        r = main_results[name][mid]
        print(f"{name:34s} | {r['total_candidate_tokens_mean']:>9.1f} | "
              f"{r['slot_duplicate_tokens_mean']:>9.1f} | "
              f"{r['unique_candidate_tokens_mean']:>10.1f} | "
              f"{r['greedy_selected_tokens_mean']:>11.1f} | "
              f"{r['sem_dedup_blocked_tokens_mean']:>8.1f} | "
              f"{r['budget_overflow_tokens_mean']:>9.1f} | "
              f"{r['greedy_not_reached_tokens_mean']:>10.1f} | "
              f"{r['budget_utilization_mean']:>7.3f}")

    print(f"\n{'='*170}")
    print("SUMMARY: OSU-Mem — mechanism validation on synthetic benchmark")
    print(f"{'='*170}")
    for budget in BUDGETS:
        osu    = main_results["OSU-Mem"][budget]
        osu_gf = main_results["OSU-Mem + GF"][budget]
        hybrid = main_results["OSU-Mem (global fallback)"][budget]
        no_nov = main_results["OSU-Mem (no novelty)"][budget]

        best_name_h2, best_h2 = None, -1
        for bname in baseline_names:
            if bname == "No LT Memory":
                continue
            v = main_results[bname][budget]["evidence_hit_2_mean"]
            if v > best_h2:
                best_h2, best_name_h2 = v, bname

        best_far = max(main_results[bname][budget].get('far_recall_mean', 0)
                       for bname in baseline_names if bname != "No LT Memory")
        d_main_h2    = osu["evidence_hit_2_mean"] - best_h2
        d_gf_h2      = osu_gf["evidence_hit_2_mean"] - osu["evidence_hit_2_mean"]
        d_hybrid_h2  = hybrid["evidence_hit_2_mean"] - best_h2
        d_novelty_h2 = osu["evidence_hit_2_mean"] - no_nov["evidence_hit_2_mean"]
        osu_far = osu['far_recall_mean']

        print(
            f"  B={budget:>5d}: "
            f"OSU Hit2={osu['evidence_hit_2_mean']:.3f}, FarRec={osu_far:.3f} | "
            f"Best-BL Hit2={best_h2:.3f}({best_name_h2}) | "
            f"\u0394vsBL={d_main_h2:+.3f}, \u0394FarRec={osu_far-best_far:+.3f} | "
            f"GF \u0394Hit2={d_gf_h2:+.4f} | "
            f"Nov \u0394Hit2={d_novelty_h2:+.4f} | "
            f"CandOvl={osu.get('candidate_pool_overlap_mean', osu.get('candidate_overlap_mean',0)):.3f} | "
            f"Hybrid \u0394Hit2={d_hybrid_h2:+.3f}"
        )

    print(f"\n{'='*110}")
    print(f"TABLE 9: Paired Sign-Flip Permutation Tests — OSU-Mem vs Baselines (Budget={mid})")
    print(f"{'='*110}")
    test_pairs = [
        ("OSU-Mem", "Flat Vector"),
        ("OSU-Mem", "Tree Abstraction"),
        ("OSU-Mem", "Flat + MMR"),
        ("OSU-Mem", "Coverage-Aware"),
        ("OSU-Mem", "Disjoint Hierarchy"),
        ("OSU-Mem", "OSU-Mem (disjoint)"),
        ("OSU-Mem", "OSU-Mem (no novelty)"),
        ("OSU-Mem + GF", "OSU-Mem"),
        ("OSU-Mem + GF", "Flat + MMR"),
        ("OSU-Mem + GF", "Coverage-Aware"),
        ("OSU-Mem (global fallback)", "OSU-Mem + GF"),
    ]
    header = f"{'A vs B':50s} | {'Δ':>8s} | {'p(2s)':>8s} | {'p(1s)':>8s} | {'n':>5s}"
    print(header)
    print("-" * len(header))
    for a_name, b_name in test_pairs:
        for metric in ["recall", "evidence_hit_2"]:
            res = paired_signflip_test(metric, a_name, b_name, episodes, mid)
            if res:
                sig2 = "*" if res["p_two_sided"] < 0.05 else ""
                sig1 = "*" if res["p_one_sided"] < 0.05 else ""
                print(f"  {metric:12s} {a_name} vs {b_name:24s} | "
                      f"{res['observed_diff']:>+7.4f} | "
                      f"{res['p_two_sided']:>7.4f}{sig2} | "
                      f"{res['p_one_sided']:>7.4f}{sig1} | "
                      f"{res['n_pairs']:>5d}")

    print("\n[6/7] Generating plots...")
    generate_plots(main_results, episodes)
    generate_mmax_plot(sweep_results)

    print("\n[7/7] Done.")
    return main_results, run_config


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="OSU-Mem reproduction experiments")
    parser.add_argument("--seed", type=int, default=SEED, help=f"Random seed (default: {SEED})")
    parser.add_argument("--num-episodes", type=int, default=NUM_EPISODES,
                        help=f"Number of episodes (default: {NUM_EPISODES})")
    parser.add_argument("--output", type=str, default="osu_results.json",
                        help="Output JSON path (default: osu_results.json)")
    args = parser.parse_args()

    SEED = args.seed
    NUM_EPISODES = args.num_episodes
    np.random.seed(SEED)

    results, run_config = run_experiments()

    serializable = {"_run_config": run_config}
    for method_name, budget_results in results.items():
        if method_name.startswith("_") and method_name != "_run_config":
            def convert_nested(obj):
                if isinstance(obj, dict):
                    return {k: convert_nested(v) for k, v in obj.items()}
                elif isinstance(obj, (np.floating, float)):
                    return float(obj)
                elif isinstance(obj, (np.integer, int)):
                    return int(obj)
                else:
                    return obj
            serializable[method_name] = convert_nested(budget_results)
            continue
        serializable[method_name] = {}
        for budget, metrics in budget_results.items():
            serializable[method_name][str(budget)] = {
                k: float(v) if isinstance(v, (np.floating, float)) else int(v)
                for k, v in metrics.items()
            }
    out_path = args.output
    with open(out_path, "w") as f:
        json.dump(serializable, f, indent=2)
    print(f"\nResults saved to {out_path}")
