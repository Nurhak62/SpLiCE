# ProbLog Pipeline for Neuro-Symbolic Rule Prediction

This directory implements the exact probabilistic logic reasoning pipeline using **ProbLog** to predict COCOLogic rules directly over continuous Mask R-CNN outputs.

---

## 1. Pipeline Architecture

The pipeline bridges raw deep learning outputs with exact symbolic reasoning through the following workflow:

```
[Raw Mask R-CNN Box Detections] 
              │
              ▼
    (Box-Level Platt Scaling)  <--- Platt Calibration (Logistic Regression)
              │
              ▼
[Calibrated Probabilistic Facts]   (e.g., "0.85::det(1, 1).")
              │
              ▼
      [ProbLog Solver]           <--- Compiles BDD and solves exact joint probabilities
              │
              ▼
  [Rule / Component Probs]       (Continuous probabilities in [0.0, 1.0])
              │
              ▼
    (Decision Threshold)         (Threshold >= 0.51 for direct classification)
```

### 1. Inputs (Concept Layer)
The inputs to the ProbLog pipeline are raw Mask R-CNN predictions:
*   **Bounding box detections**: Each detection has a class label index $C$ and a confidence score $s \in [0.0, 1.0]$.
*   For each image, the detections are sorted descending by confidence score.
*   Detections below `min_score = 0.05` are filtered out to eliminate background noise.
*   Detections are capped at `max_per_class = 5` to prevent combinatorial explosion during Prolog's knowledge compilation.

### 2. Intermediate Facts (Distribution Semantics)
Each individual bounding box detection is represented in Prolog as an independent probabilistic fact:
```prolog
P::det(Class, DetectionIndex).
```
For example, if an image contains two detections for `person` (Class 1) with confidence scores `0.95` and `0.30`, we write:
```prolog
0.95::det(1, 1).
0.30::det(1, 2).
```
*Note: We do **NOT** sum or aggregate these scores in Python. Summing probabilities directly would violate ProbLog's Distribution Semantics (where every number representing a logical fact must be a strict probability $p \in [0, 1]$).*

### 3. Intermediate Logical Reasoning (Prolog Program)
Inside ProbLog, we define logical rules for object counting and COCOLogic rule components using Prolog logic:
```prolog
count_ge(C, 1) :- det(C, _).
count_ge(C, 2) :- det(C, I1), det(C, I2), I1 < I2.
count_ge(C, 3) :- det(C, I1), det(C, I2), det(C, I3), I1 < I2, I2 < I3.

count_exact(C, 1) :- count_ge(C, 1), \+ count_ge(C, 2).
count_exact(C, 2) :- count_ge(C, 2), \+ count_ge(C, 3).
```
ProbLog compiles these rules into a Binary Decision Diagram (BDD) to compute exact joint probabilities. For example, for detections with probabilities $p_1$ and $p_2$:
*   $P(\text{count\_ge}(C, 2)) = P(\text{det}_1 \land \text{det}_2) = p_1 \cdot p_2$
*   $P(\text{count\_exact}(C, 1)) = P((\text{det}_1 \land \neg \text{det}_2) \lor (\neg \text{det}_1 \land \text{det}_2)) = p_1(1-p_2) + (1-p_1)p_2$

### 4. Outputs (Rule Probability)
*   Depending on `--query_type`, the pipeline queries either:
    *   **Components** (`components` mode): Outputs a 23-dimensional continuous vector representing component probabilities (e.g. `r1_p1` - traffic light and bicycle present).
    *   **Rules** (`rules` mode): Outputs a 10-dimensional continuous vector representing target rule probabilities (e.g. `r1` - Rule 1 is true).
*   For the direct solver, we classify a rule as active if its probability is $\ge 0.51$.

---

## 2. Incorporating Platt Scaling Calibration

Applying Platt Scaling at the **box level** is mathematically perfectly sound and fits directly into our ProbLog facts formulation:

1.  **Calibration Function**: We fit a logistic regression model on the training split categories to map raw confidence scores $s_i$ to calibrated probabilities:
    $$p_i = \sigma(a \cdot s_i + b)$$
2.  **Calibrated Fact Generation**: Instead of exporting the raw confidence score $s_i$ as the fact probability, we export the Platt-calibrated probability $p_i$:
    ```python
    facts.append(f"{calibrated_score}::det({cat_id}, {det_idx}).")
    ```
3.  **Independence Assumption**: Because Platt scaling is a monotonic, element-wise scaling function, it preserves the independence of the candidate detections, maintaining the exact mathematical foundation of ProbLog's Distribution Semantics.
