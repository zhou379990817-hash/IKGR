'''
RAG expand related intents (from fixed intent vocab)
'''

import yaml, numpy as np
import pandas as pd
from tqdm import tqdm
from ikgr_core.utils import load_json, save_json, read_csv, write_csv, ensure_dir
from ikgr_core.rag import IntentEncoderIndex, knn_strings
from ikgr_core.llm_client import LocalLLM

def _safe_eval_list(s):
    if isinstance(s, str) and s.strip():
        try: return list(eval(s))
        except: return []
    return []

def main():
    cfg = yaml.safe_load(open("config.yaml"))
    paths = cfg["paths"]
    rag_cfg = cfg["rag"]
    llm_cfg = cfg["llm"]

    ensure_dir(paths["workdir"])
    df = read_csv(paths["step1_output"]).fillna("")

    # 1) Freeze vocabulary from step1 exact intents
    vocab = set()
    for col in ["user_intents_exact", "item_intents_exact"]:
        for v in df[col].dropna():
            vocab.update(_safe_eval_list(v))
    vocab = sorted(list(vocab))
    save_json(vocab, rag_cfg["vocab_json"])

    # 2) Encode vocab + build Annoy
    enc = IntentEncoderIndex(rag_cfg["encoder"])
    emb = enc.encode(vocab)
    np.save(rag_cfg["encoding_npy"], emb)
    enc.build_ann(emb, emb.shape[1], rag_cfg["annoy_trees"], rag_cfg["annoy_index"])

    ann = enc.load_ann(emb.shape[1], rag_cfg["annoy_index"])
    llm = LocalLLM(**llm_cfg)
    sys_prompt = "You are a helpful assistant that returns ONLY Python lists."

    # 3) For each row, expand related intents for user & item via RAG + LLM selection
    rel_user, rel_item = [], []
    p_rel = open("prompts/step2_related.txt", "r", encoding="utf-8").read()

    for _, r in tqdm(df.iterrows(), total=len(df)):
        u_prof, i_prof = r.get("user_profile", ""), r.get("item_profile", "")
        u_exact = _safe_eval_list(r.get("user_intents_exact", "[]"))
        i_exact = _safe_eval_list(r.get("item_intents_exact", "[]"))

        # RAG options
        # query text is the raw profile; embed then KNN over frozen vocab
        # user
        if u_prof:
            q_emb = enc.encode([u_prof])[0]
            options = knn_strings(ann, q_emb, vocab, cfg["rag"]["knn_k"])
            options = [o for o in options if o not in u_exact]
            prompt = p_rel.replace("{PROFILE}", u_prof).replace("{OPTIONS}", str(options))
            ans = llm.chat(sys_prompt, prompt).strip()
            u_rel = _safe_eval_list(ans)
            u_rel = [x for x in u_rel if x in options]  # hard filter
        else:
            u_rel = []

        # item
        if i_prof:
            q_emb = enc.encode([i_prof])[0]
            options = knn_strings(ann, q_emb, vocab, cfg["rag"]["knn_k"])
            options = [o for o in options if o not in i_exact]
            prompt = p_rel.replace("{PROFILE}", i_prof).replace("{OPTIONS}", str(options))
            ans = llm.chat(sys_prompt, prompt).strip()
            i_rel = _safe_eval_list(ans)
            i_rel = [x for x in i_rel if x in options]
        else:
            i_rel = []

        rel_user.append(str(u_rel))
        rel_item.append(str(i_rel))

    df["user_intents_related"] = rel_user
    df["item_intents_related"] = rel_item
    write_csv(df, paths["step2_output"])
    print(f"[step2] saved: {paths['step2_output']}")

if __name__ == "__main__":
    main()
