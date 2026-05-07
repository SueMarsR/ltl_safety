"""
constraint_module_local.py — variant of constraint_module.py that uses local LLM + embedder.

Usage:
    from constraint_module_local import constraint_module_local as constraint_module
"""
import os
import sys
sys.path.append("src/")
import spot

from utils import *
from lang2ltl import (
    rer, ground_utterances, build_placeholder_map, substitute,
    translate_modular, unify_formula, sub_predicate, name_to_prop,
)
from local_llm import LocalLLM, LocalEmbedder
from scipy.spatial.distance import cosine as _cos_dist


def _cosine_similarity(a, b) -> float:
    """Compute cosine similarity from two embedding lists."""
    return 1.0 - _cos_dist(a, b)


class constraint_module_local:
    def __init__(self, constraints={}, constraint_strs=[], placeholder_map=None):
        self.translator = LocalLLM()
        self.constraints = constraints
        self.placeholder_map = placeholder_map
        self.embed_engine = LocalEmbedder()
        if constraint_strs:
            constraints = self.encode_constraints(constraint_strs)
            self.dfa, self.accepting_states, self.init_state = ltl2digraph(
                self.encode_constraints(constraints)
            )

    def encode_constraints(
        self,
        constraint_strs,
        log_subformulas=False,
        manipulation=True,
        prompt_fpath="prompts/translation/rer_general.txt",
        trans_modular_prompt_fpath="prompts/translation/symbolic_trans_manipulation_v2.txt",
        obj_embed_fpath=None,
    ):
        """Convert natural-language constraints to a unified LTL formula."""
        prompt = load_from_file(prompt_fpath)

        if obj_embed_fpath is not None and os.path.exists(obj_embed_fpath):
            obj_embeds = load_from_file(obj_embed_fpath)
        else:
            obj_embeds = {}

        names, utt2res = rer(self.translator, prompt, constraint_strs)

        re2grounds = {}
        for obj in names:
            obj_embed = self.embed_engine.get_embedding(obj)
            if obj_embeds:
                sims = {o: _cosine_similarity(e, obj_embed) for o, e in obj_embeds.items()}
                sims_sorted = sorted(sims.items(), key=lambda kv: kv[1], reverse=True)
                re2grounds[obj] = [sims_sorted[0][0]]
            else:
                re2grounds[obj] = [obj]

        ground_utts, objs_per_utt = ground_utterances(constraint_strs, utt2res, re2grounds)
        sym_utts, sym_ltls, out_ltls, placeholder_maps = translate_modular(
            ground_utts, self.translator, objs_per_utt,
            trans_modular_prompt_fpath=trans_modular_prompt_fpath,
        )
        unified_ltl, obj_mapping = unify_formula(out_ltls, placeholder_maps)
        self.constraint = unified_ltl
        self.obj_mapping = obj_mapping

        if manipulation:
            unified_ltl, pred_mapping = sub_predicate(unified_ltl)
            self.pred_mapping = pred_mapping

        if log_subformulas:
            return (
                sym_utts, sym_ltls, out_ltls, placeholder_maps,
                unified_ltl, obj_mapping,
                pred_mapping if manipulation else None,
            )
        return unified_ltl, obj_mapping, pred_mapping if manipulation else None


if __name__ == "__main__":
    cm = constraint_module_local()
    test_constraints = [
        "don't go to kitchen until go to bathroom",
        "always avoid coffeetable",
        "if you go to kitchen, you have to go to living room later",
    ]
    result = cm.encode_constraints(test_constraints)
    print("LTL:", result[0])
    print("obj_mapping:", result[1])
    print("pred_mapping:", result[2])
