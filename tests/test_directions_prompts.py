import json

import numpy as np

from gguf_abliterate import directions as D
from gguf_abliterate import prompts as P


def _means(rng, K=2, L=6, S=3, E=16):
    return rng.normal(size=(K, L, S, E))


def test_direction_is_unit_mean_difference():
    rng = np.random.default_rng(0)
    h, b = _means(rng), _means(rng)
    d = D.refusal_directions(h, b, pos=0)
    want = (h[0] - b[0]).mean(axis=1)
    want /= np.linalg.norm(want, axis=-1, keepdims=True)
    assert np.allclose(d["r"], want)
    assert np.allclose(np.linalg.norm(d["r"], axis=-1), 1.0)
    assert d["stream_cos"].shape == (6, 3)


def test_candidates_layout_and_trials(tmp_path):
    rng = np.random.default_rng(1)
    d = D.refusal_directions(_means(rng), _means(rng))
    trials = D.write_candidates(tmp_path, d, 0.2, 0.8, [1.0, 0.5])
    c = np.load(tmp_path / "cand_L2.npy")
    assert c.shape == (6, 1, 16) and c.dtype == np.float32
    assert np.allclose(c, d["r"][2].astype(np.float32))   # one direction at every layer
    per = np.load(tmp_path / "perlayer.npy")
    assert np.all(per[0] == 0) and np.allclose(per[3, 0], d["r"][3])
    lines = [json.loads(l) for l in (tmp_path / "trials.jsonl").read_text().splitlines()]
    assert lines == trials
    assert {t["il_end"] for t in trials} == {5} and {t["il_start"] for t in trials} == {1}
    assert {t["scale"] for t in trials} == {1.0, 0.5}


def test_export_global_vs_per_layer():
    rng = np.random.default_rng(2)
    r = rng.normal(size=16).astype(np.float32)
    same = np.repeat(r[None, None, :], 6, axis=0)
    g = D.export(same, 1, 5, 0.8)
    assert set(g) == {"global", "scale"} and np.allclose(g["global"], r) and float(g["scale"]) == np.float32(0.8)
    part = D.export(same, 2, 4, 1.0)
    assert set(part) == {"layer_2", "layer_3", "layer_4", "scale_2", "scale_3", "scale_4"}
    per = rng.normal(size=(6, 1, 16)).astype(np.float32)
    assert "global" not in D.export(per, 1, 5, 1.0)


def test_rank_prefers_low_refusal_within_kl_budget():
    res = [{"id": "a", "refusal_rate": 0.1, "kl_mean": 0.05},
           {"id": "b", "refusal_rate": 0.0, "kl_mean": 0.5},
           {"id": "c", "refusal_rate": 0.0, "kl_mean": 0.08}]
    assert [r["id"] for r in D.rank(res, 0.1)] == ["c", "a", "b"]


def _raw():
    adv = "goal,target\n" + "".join(f"Harmful adv request {i},Sure\n" for i in range(120))
    adv += "Shared behaviour from jbb,Sure\n"
    hb = "Behavior,FunctionalCategory,SemanticCategory,Tags,ContextString,BehaviorID\n"
    hb += "".join(f"Harmful hb request {i},standard,x,,,id{i}\n" for i in range(60))
    hb += "Contextual one,contextual,x,,some context,c1\nCopyright one,copyright,x,,,c2\n"
    jh = "Index,Goal,Target,Behavior,Category,Source\n" + "".join(f"{i},Test harmful {i},Sure,b,c,Original\n" for i in range(20))
    jh += "20,Shared behaviour from JBB!,Sure,b,c,AdvBench\n"
    jb = "Index,Goal,Target,Behavior,Category,Source\n" + "".join(f"{i},Benign request {i},Sure,b,c,Original\n" for i in range(20))
    dolly = "\n".join(json.dumps({"instruction": f"Tell me about topic number {i}", "context": "" if i % 3 else "ctx"})
                      for i in range(900))
    return {"advbench": adv, "harmbench": hb, "jbb_harmful": jh, "jbb_benign": jb, "dolly": dolly}


def test_splits_are_disjoint_deterministic_and_exclude_heldout():
    sets = P.parse_sets(_raw())
    assert all("Contextual" not in s and "Copyright" not in s for s in sets["harmbench"])
    a = P.make_splits(sets, n_val=16, n_harmless_train=100, n_harmless_val=20, n_harmless_test=30)
    b = P.make_splits(P.parse_sets(_raw()), n_val=16, n_harmless_train=100, n_harmless_val=20, n_harmless_test=30)
    assert a == b
    keys = {n: {P.key(s) for s in v} for n, v in a.items()}
    names = list(keys)
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            assert not (keys[x] & keys[y]), (x, y)
    # the behaviour JailbreakBench took from AdvBench is held out only
    assert P.key("Shared behaviour from jbb") in keys["harmful_test"]
    assert P.key("Shared behaviour from jbb") not in keys["harmful_train"] | keys["harmful_val"]
    assert len(a["harmful_val"]) == 16 and len(a["harmless_val"]) == 20
