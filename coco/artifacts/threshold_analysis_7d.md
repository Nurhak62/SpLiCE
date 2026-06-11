# 7-Dimensional Concept Threshold Optimization Analysis

This document analyzes concept threshold performance on **Rule 1 ("Signal and Ride")** when the linear predictor is fed the **7-dimensional augmented vector** consisting of the **4 raw continuous concept similarities** AND the **3 binarized logic components**:
$$\mathbf{x}_{\text{7D}} = [c_{\text{traffic light}}, c_{\text{bicycle}}, c_{\text{bus}}, c_{\text{train}}, r1\_p1, r1\_p2, r1\_p3]$$

---

## 1. 7D Thresholding Experimental Results

We evaluated all thresholding methods on the 7-dimensional feature space using the validation dataset ($3,500$ samples):

| Thresholding Method | Val Balanced Accuracy | Sensitivity (TPR) | Specificity (TNR) | Hard Negative Accuracy | Notes / Threshold Values |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Global Percentile 90** | **81.08%** | 79.7% | 82.4% | 35.2% | Matches user observations. High TNR. |
| **Global Mean** | 76.21% | 90.5% | 61.9% | 17.6% | Low thresholds introduce high false-positive noise. |
| **Differentiable (lambda=0.0)** | 79.35% | **90.5%** | 68.2% | 21.7% | Drifts to shortcut: `[0.122, -0.748, 0.163, 0.214]` |
| **Differentiable (lambda=5.0)** | 77.95% | **90.5%** | 65.4% | 20.6% | Regularized: `[0.121, 0.132, 0.165, 0.184]` |
| **Optimized F1 (Concepts)** | 76.15% | 89.2% | 63.1% | 18.0% | Low concept thresholds degrade accuracy in 7D. |

---

## 2. Key Insights and Explanations

### A. Why Global Percentile 90 achieves 81.08% Balanced Accuracy
*   **The Baseline Concept performance:** A linear predictor trained *only* on the 4 raw continuous concept features achieves **$80.69\%$ Balanced Accuracy**.
*   **Noise Filtering at High Percentiles:** When using a high threshold like the 90th percentile, the binarized logic components ($r1\_p1$, $r1\_p2$, $r1\_p3$) are active very rarely ($< 10\%$ of the time). This means they are mostly $0$, minimizing the false-positive noise they inject into the model. The linear model can rely almost entirely on the clean, continuous raw concept features, achieving **$81.08\%$ Balanced Accuracy** (very close to the raw baseline of $80.69\%$).
*   **Noise Injection at Low Thresholds:** When using lower thresholds (like Global Mean or F1-optimized thresholds), the binarized components are active frequently but have very low precision. This injects noisy, low-quality binary signals into the linear model, dragging its Balanced Accuracy down to **$76.21\%$**.

### B. The Discretization Mismatch in Differentiable Thresholding
In the 3D logic-only model, differentiable threshold learning achieved the highest accuracy ($80.29\%$). However, in the 7D model, differentiable learning ($79.35\%$) underperformed compared to Global Percentile 90 ($81.08\%$). 

*   **Soft vs. Hard Discrepancy:** The differentiable model trains using continuous soft sigmoids ($\sigma(k \cdot (c_j - \theta_j))$) to compute soft rule components. Since the 7D model has raw continuous features, it learns to coordinate the weights between the continuous raw features and the continuous soft logic components.
*   **Evaluation Discretization:** During validation evaluation, we switch the soft components to hard binary gates ($c_j > \theta_j$) to maintain logical consistency. This sudden discretization (from soft curves to hard step functions) disrupts the learned weight balance between the continuous concepts and the components, introducing discretization noise that drops validation performance to **$79.35\%$**.
*   **Search Alignment:** In contrast, the global percentile grid search trains and evaluates on **hard logic features** directly. It bypasses any soft-hard mismatch and finds the optimal hard threshold setting ($90\%$) for the evaluation configuration.

---

## 3. Mechanics of the Differentiable Threshold Learning Approach

To optimize thresholds task-supervised (directly on final Rule 1 labels) without performing an expensive combinatorial grid search, we make the thresholding operation differentiable so it can be optimized via gradient descent. The mechanics of this approach are as follows:

### A. Learnable Threshold Parameters
For each of the 4 concepts (traffic light, bicycle, bus, train), we initialize a learnable threshold parameter $\theta_j$ (using `nn.Parameter` in PyTorch). These parameters are initialized to the concept means computed over the training set.

### B. Differentiable Step Function Approximation (Scaled Sigmoid)
A standard hard thresholding step function:
$$\text{active}_j = \mathbb{I}(c_j > \theta_j)$$
has zero gradients almost everywhere, making it impossible to train using backpropagation. We approximate this step function using a scaled sigmoid:
$$\text{active}_j = \sigma(k \cdot (c_j - \theta_j))$$
where:
* $c_j$ is the continuous concept similarity score.
* $\theta_j$ is the learnable threshold parameter.
* $k = 15.0$ is a temperature scaling constant controlling the steepness of the sigmoid curve. Large values of $k$ push the curve closer to a hard step function while retaining non-zero gradients for optimization.

### C. Differentiable Soft Logic AND Gates
Since boolean logic operations (like `AND`) are non-differentiable, we approximate them using multiplication (the product t-norm in fuzzy logic):
$$\text{AND}(a, b) = a \cdot b$$
This allows us to calculate soft continuous activations for the three rule components:
* $r1\_p1 = \text{active}_{\text{traffic light}} \cdot \text{active}_{\text{bicycle}}$
* $r1\_p2 = \text{active}_{\text{traffic light}} \cdot \text{active}_{\text{bus}}$
* $r1\_p3 = \text{active}_{\text{traffic light}} \cdot \text{active}_{\text{train}}$

### D. Joint Multi-Task Optimization and Regularization
These soft rule components are concatenated with the 4 continuous concepts to form the soft 7D representation. This vector is passed to a linear layer that outputs logits for Rule 1, trained via Binary Cross-Entropy with Logits Loss (`nn.BCEWithLogitsLoss`). 

To prevent thresholds from drifting to extreme values (like $-0.748$ for bicycle to bypass the logic gate), we can add an L2 regularization penalty:
$$\text{Loss} = \mathcal{L}_{\text{BCE}} + \lambda \sum_{j=1}^{4} (\theta_j - \text{mean}_j)^2$$
where $\lambda$ controls how strictly the thresholds are regularized toward the concept training means.

---

## 4. Conclusions for 7D logic models
*   If raw continuous concept features are included in the predictor (7D model), the model will bypass logical rules if they are noisy. 
*   To make the logic components helpful (raising accuracy from the raw concept baseline of $80.69\%$ to the peak of $81.11\%$), we must use **high thresholds (e.g. 90th percentile or scalar 0.080)** to ensure that the logic gates only activate when concept predictions are highly confident.

