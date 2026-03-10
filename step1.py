'''
Extract exact intents
'''

import yaml, os
import pandas as pd
from tqdm import tqdm
from ikgr_core.llm_client import LocalLLM
from ikgr_core.utils import read_csv, write_csv, ensure_dir

def load_prompt(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()

def main():
    cfg = yaml.safe_load(open("config.yaml"))
    in_csv = cfg["paths"]["input_csv"]
    out_csv = cfg["paths"]["step1_output"]
    work = cfg["paths"]["workdir"]
    ensure_dir(work)

    llm_cfg = cfg["llm"]
    llm = LocalLLM(**llm_cfg)

    df = read_csv(in_csv).fillna("")
    # expected columns: user_id,user_profile,item_id,item_profile
    sys_prompt = "You are a helpful assistant that returns ONLY Python lists."

    p_user = load_prompt("prompts/step1_intents.txt")
    p_item = p_user  # same template

    user_out, item_out = [], []
    for _, r in tqdm(df.iterrows(), total=len(df)):
        uprof = str(r.get("user_profile", "")).strip()
        iprof = str(r.get("item_profile", "")).strip()

        # user intents
        if uprof:
            up = p_user.replace("{PROFILE}", uprof)
            u_ans = llm.chat(sys_prompt, up).strip()
        else:
            u_ans = "[]"

        # item intents
        if iprof:
            ip = p_item.replace("{PROFILE}", iprof)
            i_ans = llm.chat(sys_prompt, ip).strip()
        else:
            i_ans = "[]"

        user_out.append(u_ans if u_ans.startswith("[") else "[]")
        item_out.append(i_ans if i_ans.startswith("[") else "[]")

    df["user_intents_exact"] = user_out
    df["item_intents_exact"] = item_out
    write_csv(df, out_csv)
    print(f"[step1] saved: {out_csv}")

if __name__ == "__main__":
    main()
