"""Run EleutherAI lm-evaluation-harness (v0.4.9) on Sparrow and on HF reference models.

Usage:
    # Sparrow (released weights)
    python evals/lm_eval_harness.py sparrow weights/sparrow-154m-base.safetensors results/lm_eval_sparrow.json [limit]
    # Hugging Face reference model (e.g. gpt2, EleutherAI/pythia-160m)
    python evals/lm_eval_harness.py hf gpt2 results/lm_eval_gpt2.json [limit]
    (LM_EVAL_BS=4 for Pythia on a 24 GB Mac: its 2,048-token WikiText windows need the memory)

Sparrow is scored the same way lm-eval's HFLM scores causal LMs:
  * log-likelihood of the continuation given the context, left-truncated to the
    1,024-token training length;
  * trailing spaces of the context moved onto the continuation;
  * empty contexts conditioned on <|endoftext|>;
  * WikiText via rolling, disjoint 1,024-token windows (reports bits-per-byte,
    which is comparable across tokenizers).
Sequences are right-padded in batches; this is exact because every layer
(retention, TTT, GroupNorm-per-token, SwiGLU) is causal.
"""
import os
import sys, json, time
import torch
import torch.nn.functional as F
import lm_eval
from lm_eval.api.model import LM

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from lm_eval import utils

TASKS = ["hellaswag", "lambada_openai", "arc_easy", "piqa", "wikitext"]
MAX_LEN = 1024


def default_device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


class SparrowLM(LM):
    def __init__(self, weights, device=None, batch_size=32):
        super().__init__()
        import tiktoken
        from sparrow.inference import load_model
        device = device or default_device()
        self.model = load_model(weights, device=device)  # fp32
        self.device_ = device
        self.bs = batch_size
        self.enc = tiktoken.get_encoding("gpt2")
        self.eot = self.enc.eot_token

    def tok(self, s):
        return self.enc.encode(s, disallowed_special=())

    def _pairs(self, context, continuation):
        n = len(context) - len(context.rstrip())
        if n > 0:
            continuation, context = context[-n:] + continuation, context[:-n]
        if context == "":
            return [self.eot], self.tok(continuation)
        whole, ctx = self.tok(context + continuation), self.tok(context)
        return ctx, whole[len(ctx):]

    @torch.no_grad()
    def _score(self, pairs):
        """pairs: list of (ctx_tokens, cont_tokens) -> list of (logprob_sum, is_greedy)."""
        order = sorted(range(len(pairs)), key=lambda i: -len(pairs[i][0]) - len(pairs[i][1]))
        out = [None] * len(pairs)
        for b in range(0, len(order), self.bs):
            idx = order[b:b + self.bs]
            seqs, conts = [], []
            for i in idx:
                ctx, cont = pairs[i]
                full = (ctx + cont)[-(MAX_LEN + 1):][:-1]
                seqs.append(full); conts.append(cont)
            T = max(len(s) for s in seqs)
            T = ((T + 63) // 64) * 64  # bucket lengths so the decay matrix cache is reused
            x = torch.zeros(len(seqs), T, dtype=torch.long)
            for r, s in enumerate(seqs):
                x[r, :len(s)] = torch.tensor(s)
            logits, _ = self.model(x.to(self.device_), mode="parallel")
            logp = F.log_softmax(logits.float(), dim=-1).cpu()
            for r, i in enumerate(idx):
                n_in, cont = len(seqs[r]), conts[r]
                lp = logp[r, n_in - len(cont):n_in]
                tgt = torch.tensor(cont)
                out[i] = (lp.gather(-1, tgt[:, None]).sum().item(),
                          bool((lp.argmax(-1) == tgt).all().item()))
        return out

    def loglikelihood(self, requests):
        return self._score([self._pairs(*r.args) for r in requests])

    def loglikelihood_rolling(self, requests):
        results = []
        for r in requests:
            windows = [utils.make_disjoint_window(w) for w in utils.get_rolling_token_windows(
                token_list=self.tok(r.args[0]), prefix_token=self.eot,
                max_seq_len=MAX_LEN, context_len=1)]
            results.append(sum(lp for lp, _ in self._score(windows)))
        return results

    def generate_until(self, requests):
        raise NotImplementedError("Only log-likelihood tasks are used.")


if __name__ == "__main__":
    kind, a, out_path = sys.argv[1:4]
    limit = float(sys.argv[4]) if len(sys.argv) > 4 else None
    t0 = time.time()
    if kind == "sparrow":
        res = lm_eval.simple_evaluate(model=SparrowLM(a), tasks=TASKS, limit=limit,
                                      log_samples=False, bootstrap_iters=1000)
    else:
        res = lm_eval.simple_evaluate(model="hf", model_args=f"pretrained={a},dtype=float32",
                                      device=default_device(),
                                      batch_size=int(os.environ.get("LM_EVAL_BS", 32)),
                                      tasks=TASKS, limit=limit,
                                      log_samples=False, bootstrap_iters=1000)
    summary = {t: {k: v for k, v in res["results"][t].items() if not isinstance(v, str)}
               for t in res["results"]}
    json.dump({"model": a if kind == "hf" else "sparrow-154m-base", "limit": limit, "seconds": round(time.time() - t0),
               "lm_eval_version": lm_eval.__version__, "results": summary},
              open(out_path, "w"), indent=2)
    print(json.dumps(summary, indent=2))
