# Mathematical Formulation & Experimental Protocol (Plato's Key Replication)

## 1. Key Extraction

Given a factual prompt template containing `{subject}` (where `{subject}` is NOT the final token of the prompt, e.g., `"The official language of {subject} is"`):
- Locate the character span `[char_start, char_end)` of `subject` in the filled prompt.
- Using Hugging Face `tokenizer(..., return_offsets_mapping=True, add_special_tokens=True)`, take the **last token index** $t_{\text{subj}}$ overlapping `[char_start, char_end)`.
- With `padding_side = "left"` on batches, the padded position for sequence $k$ in a batch of width $S$ is:
  $$t_{\text{pad}}(k) = (S - L_k) + t_{\text{subj}}(k)$$
  where $L_k$ is the unpadded token length of prompt $k$.
- Capture hidden states from decoder block outputs across candidate layers in one forward pass per model. Note: in `transformers >= 5.x`, decoder blocks (e.g., `Qwen2DecoderLayer`) may return a bare `torch.Tensor` rather than `(hidden_states, ...)` when `use_cache=False`. Always inspect `isinstance(out, tuple)`.

## 2. Joint Recall Filter & Subject-Disjoint Splits

- A fact $(s, r, a)$ is recalled by a model iff $\arg\max_v P(v \mid \text{prompt}) = \text{first\_token}(\text{" "} + a)$.
- Fit A (paper-faithful): keep only facts recalled by **both** donor and recipient, then split **by subject** (`60%` train / `20%` val / `20%` test) to guarantee zero subject leakage across splits.
- Fit B (deviation): fit the linear map on all subjects in the train split without requiring recall, evaluated on the same jointly recalled test facts.

## 3. Closed-Form Semi-Orthogonal Map + Global Scale

Let $Z_A \in \mathbb{R}^{N \times d_A}$ and $Z_B \in \mathbb{R}^{N \times d_B}$ be stacked train-split keys at candidate layers $(\ell_A, \ell_B)$.

1. Center using train means:
   $$\mu_A = \frac{1}{N} \sum_{i=1}^N z_{A,i}, \quad \mu_B = \frac{1}{N} \sum_{i=1}^N z_{B,i}$$
   $$\tilde{Z}_A = Z_A - \mathbf{1}\mu_A^\top, \quad \tilde{Z}_B = Z_B - \mathbf{1}\mu_B^\top$$
2. Cross-covariance and thin SVD:
   $$C = \tilde{Z}_B^\top \tilde{Z}_A \in \mathbb{R}^{d_B \times d_A}, \quad C = U \Sigma V^\top, \quad R = U V^\top$$
   For $d_B > d_A$, $R$ has orthonormal columns ($R^\top R = I_{d_A}$); for $d_B < d_A$, orthonormal rows ($R R^\top = I_{d_B}$).
3. Global Frobenius norm scale:
   $$s = \frac{\|\tilde{Z}_B\|_F}{\|\tilde{Z}_A\|_F}$$
4. Mapping a donor test key:
   $$\hat{z}_B = \mu_B + s \, R (z_A - \mu_A)$$

## 4. Swap Evaluation & Required Controls

For each test fact $i$, sample up to $K$ same-relation partner facts $j$ with different answer strings ($K=5$ on val, $K=20$ on test). Run the recipient on prompt $i$ while overwriting only layer $\ell_B$, token $t_{\text{pad}}(i)$ with $v_j$:
- **Transfer**: $v_j = \hat{z}_B(j)$ (score argmax against first token of `" " + answer_j`).
- **Self-swap ceiling**: $v_j = z_B(j)$ (recipient's own key for subject $j$ at $\ell_B$).
- **Random orthogonal control**: replace $R$ with QR-orthonormalized Gaussian matrix $Q$.
- **Shuffled-pairing control**: permute rows of $Z_A$ relative to $Z_B$ before fitting $(R, s)$.
- **Mean-key control**: $v_j = \mu_B$ (constant recipient train mean, measuring answer-prior guessing).
- **No-swap baseline**: clean forward pass on prompt $i$ without intervention, scored against `answer_j`.

Confidence intervals use **fact-clustered bootstrap** (`1,000` resamples over test facts $i$, carrying all pairs owned by fact $i$).
