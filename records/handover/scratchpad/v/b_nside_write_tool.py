+
+                                "abs_cos_max_over_layers": round(max(cos_max), 6), "k_collection_tokens": nk_tok}})
+                                "but BOS) at the start and after every step"}
+                                "of them, and lam x KL(original || edited) on them is added (a second backward pass)"}
+                                round(max(resid), 6), "abs_cos_median_over_layers": round(sorted(cos_med)[L // 2], 6),
+                            raise RuntimeError(f"leak negative {i}: reference rows {tuple(lpo.shape)} != edited rows {tuple(lpe.shape)}")
+                        "expected_draws_per_leak": round(oc["steps"] * min(int(lk["batch"]), n_l) / n_l, 2),
+                        "rule": "keys projected off the row space of the first n controls' down_proj inputs (all positions "
+                        "rule": "the first n control questions (the leaked probes) are drawn again every step, rows_per_step "
+                        if lpo.shape != lpe.shape:
+                        kll.append((lpo.exp() * (lpo - lpe)).sum(-1).mean())
+                        lpe = torch.log_softmax(lm.head(lm.body(input_ids=xn).last_hidden_state[0, sl]).float(), -1)
+                        lpo = ref[i].to(lm.device).float()
+                        sl = kl_rows(len(neg[i]), keep_end)
+                        xn = torch.tensor([neg[i]], device=lm.device)
+                    (lk[3] * kl_leak).backward()
+                    _null_project()
+                    curve[-1]["kl_leak"] = round(float(kl_leak), 5)
+                    for i in bl:
+                    kl_leak = torch.stack(kll).mean()
+                    kll = []
+                    lm.body(input_ids=torch.tensor([neg[i]], device=lm.device))
+                A[l].data -= ((a @ K.T) @ Gi) @ K
+                K = NK[l][0]
+                K, Gi = NK[l]
+                a = A[l].data
+                an = max(float(A[l].data.norm()), 1e-12)
+                c = r / (an * K.norm(dim=1).clamp_min(1e-12))           # |cos| per row (random baseline ~ 1/sqrt(d) = 0.01)
+                cos_max.append(float(c.max()))
+                cos_med.append(float(c.median()))
+                for i in range(nk[0], nk[0] + nk[1]):
+                h.remove()
+                if NK is not None:                                      # v9nk: keys stay off the neighbours' row space
+                if bl:
+                if bl:                                                  # v9r2: the leaked probes' KL, a second pass
+                ntok += 2 * sum(len(neg[i]) for i in bl)
+                r = (A[l].data @ K.T).abs()[0]                          # [m]
+                resid.append(float(r.max()) / an)
+            G = (K @ K.T).double()
+            Gi = torch.linalg.inv(G + lam_ * torch.eye(G.shape[0], dtype=torch.float64, device=G.device)).float()
+            K = torch.cat(acts[l])                                      # [m, d_mlp]
+            NK.append((K, Gi))
+            acts[l] = None                                              # no transient double copy
+            bl = (lk[0] + rng.choice(lk[1], min(lk[2], lk[1]), replace=False)).tolist() if lk else []   # v9r2 (above)
+            for h in hk:
+            for l in range(L):
+            for l in range(L):
+            if bl:
+            lam_ = float(nk[2]) * float(G.diagonal().mean())
+            lambda mod, inp, out, l=l: acts[l].append(inp[0][0, 1:].detach().float())) for l in range(L)]
+            leak_rec = {"n": n_l, "rows_per_step": min(int(lk["batch"]), n_l), "lam": float(lk["lam"]), "steps": oc["steps"],
+            null_rec = {"n": n_k, "ridge": float(nkc.get("ridge", 1e-3)),
+            null_rec.update(curve.pop()["nullk"])
+            oc_train = dict(oc_train, _leak=(n_base, n_l, int(lk["batch"]), float(lk["lam"])))
+            oc_train = dict(oc_train, _nullk=(n_base, n_k, float(nkc.get("ridge", 1e-3))))
+            out["record"]["leak_kl"] = leak_rec
+            out["record"]["null_keys"] = null_rec
+            resid, cos_med, cos_max = [], [], []
+            with torch.no_grad():
+        NK = []
+        _null_project()
+        acts = {l: [] for l in range(L)}
+        curve.append({"nullk": {"rows_per_layer": int(NK[0][0].shape[0]), "max_abs_key_response_on_rows_per_unit_norm":
+        del NK
+        del acts
+        finally:
+        for l in range(L):
+        hk = [lm.mlp_out[l].register_forward_hook(
+        if leak_rec:
+        if n_k > 0:                                           # v9nk (train_rank1 _nullk): the first n controls = real neighbours
+        if n_l > 0:                                           # v9r2 (train_rank1 _leak): the first n controls = leaked probes
+        if null_rec and curve and "nullk" in curve[-1]:
+        if null_rec:
+        leak_rec = None
+        lk = getattr(self, "leak_kl", None) if controls is not None else None
+        n_k = min(int(nkc.get("n") or 0), len(neg) - n_base) if nkc else 0
+        n_l = min(int(lk.get("n") or 0), len(neg) - n_base) if lk else 0
+        nk_tok = sum(len(neg[i]) for i in range(nk[0], nk[0] + nk[1]))   # forward only (counted once, like the loop's 2x)
+        nkc = getattr(self, "null_keys", None) if controls is not None else None
+        null_rec = None
+        self.leak_kl = None                                    # v9r2: {"n", "batch", "lam"}: the first n controls get their own draw
+        try:
+        with torch.no_grad():
+        with torch.no_grad():
+    # (first index, count, rows per step, weight) of a block of negatives (the leaked probes, Session.leak_kl). Every step
+    # A_l is projected off K_l's row space: A_l -= A_l K_l^T (K_l K_l^T + ridge * mean diag * I)^-1 K_l (AlphaEdit's
+    # count, ridge) of a block of negatives (the real neighbours). Before training, their down_proj inputs on the current
+    # draws its own `rows per step` of that block (after the positive and negative draws) and adds weight x KL(original ||
+    # edited) on them, the same KL as the negatives', through a second backward pass before the step, so the gradient is the
+    # model (every position but the first, BOS) form K_l [m, d_mlp] per layer; at the start and after every step each key
+    # null-space projection, applied to the key inside distillation instead of after it).
+    # sum and the peak memory stays that of the main pass.
+    # v9nk (12-03, opt-in; absent = the code below exactly as before, no extra random draws): oc["_nullk"] = (first index,
+    # v9r2 (12-03, opt-in; absent = the code below exactly as before, the same draws and the same loss): oc["_leak"] =
+    NK = None
+    curve, ntok = [], wtok + nk_tok                                     # v9g warm start; v9nk: the K-collection forward too
+    def _null_project():
+    if NK is not None:
+    if NK is not None:                                                  # v9nk record: how much of each key the rows could see
+    if nk:
+    lk = oc.get("_leak")
+    nk = oc.get("_nullk")
+    nk_tok = 0
-    curve, ntok = [], wtok
