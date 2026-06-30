# Riemannian Updates cho Policy Transfer trong HIL-SERL — Feasibility & Design

> **Tài liệu hai phần.** Phần A (Sections 1-5) là **proposal/feasibility**: đặt giả thuyết, khảo sát literature, đánh giá khả thi, liệt kê rủi ro. Phần B (Sections 6-10) là **design tiền-implementation**: định nghĩa hình thức bài toán, bốn variants Riemannian, công thức cập nhật, roadmap, điểm tích hợp cụ thể trong codebase. Phần C (Sections 11-12) là **verification protocol**: cách đo "30%-claim" defensibly và sanity checks trước khi tin số đo.
>
> Tài liệu này **không** chứa code thực thi — chỉ pseudo-code/công thức. Nó được viết để (i) submit như một research proposal cho luận văn, (ii) làm bản thiết kế trước khi vào phase code.
>
> **Đọc trước**: [docs/ram_insertion_buffer_reward.md](ram_insertion_buffer_reward.md) — đặc biệt Section 9 "Cấu trúc mạng Actor – Critic", vì tài liệu hiện tại tham chiếu nhiều tới param layout đã mô tả ở đó.

---

## Phần A — Proposal / Feasibility

## 1. Tóm tắt giả thuyết & success criteria

**Hypothesis (H1).** *Thay các phép cập nhật Euclidean (Adam) bằng các phép cập nhật Riemannian (Riemannian Adam, geodesic interpolation) trong giai đoạn policy transfer sẽ giảm số env interactions cần để đạt 90% success rate trên target task ít nhất 30% trung bình trên benchmark suite.*

**Null hypothesis (H0).** Sai khác `ITT_eucl − ITT_riem` ≤ 0 hoặc < 30% với mọi mức ý nghĩa thống kê.

### 1.1. Định nghĩa hình thức các thuật ngữ trong H1

| Thuật ngữ | Định nghĩa hình thức |
|---|---|
| "Policy transfer" | Khởi tạo policy mới `π_t` cho target task `t` từ checkpoint `θ_s` của một source task `s ≠ t` thông qua operator `T: θ_s ↦ θ_0^t`. Cùng kiến trúc actor/critic, cùng action/obs dim. |
| "Env interactions" | Tổng số `env.step()` từ lúc bắt đầu fine-tune trên target tới điểm dừng. Trùng định nghĩa với biến `step` ở [`examples/train_rlpd.py:152`](../examples/train_rlpd.py#L152). |
| "90% success rate" | Rolling-window 20 episode gần nhất, tỉ lệ `info['succeed']==True` ≥ 0.9. |
| "Benchmark suite" | ≥ 6 cặp `(s, t)` cố định, mỗi cặp ≥ 3 seeds. Đối tượng benchmark được khoá ở M0 (Section 9). |
| "30% giảm" | Metric chính `R = (ITT_eucl − ITT_riem) / ITT_eucl` trung bình trên toàn bộ `(cặp × seed)`. Yêu cầu `R ≥ 0.30` với khoảng tin cậy 95% loại trừ 0. |

### 1.2. Metrics đo lường

- **ITT₉₀** (Interactions-To-Threshold at 90%): biến chính. Đơn vị: env steps.
- **AUC-success(N)**: diện tích dưới đường success-rate-vs-step, tích phân từ 0 tới N=50k steps. Bổ sung để phát hiện gain "early-phase" mà không tới được 90%.
- **Transferability matrix** `M ∈ ℝ^{|S|×|T|}`: `M_{s,t} = ITT₉₀(s → t)`. Heat-map matrix cho cả Euclid và Riemann ⇒ kiểm tra Riemann đều thắng trên ô nào.

### 1.3. Success criteria được phân tách

- **Strong claim (H1 nguyên bản)**: `R ≥ 0.30` average, p < 0.05 — đây là target paper-grade.
- **Weak claim**: `R > 0` significant — vẫn là contribution publishable.
- **Failure**: `R ≤ 0` hoặc CI bao gồm 0 — kết quả negative, vẫn nên báo cáo.

---

## 2. Lý do nghi ngờ Euclidean Adam là bottleneck cho transfer

Adam ngầm giả định không gian tham số là `ℝ^n` phẳng với metric `‖·‖_2`. Ba lý do lý thuyết để nghi ngờ giả định này tệ trong bối cảnh policy transfer của SAC + image obs:

### 2.1. SAC policy là statistical manifold, không phải `ℝ^n` phẳng

Output của actor là `TanhMultivariateNormalDiag(means, stds)` ([actor_critic_nets.py:117-177](../serl_launcher/serl_launcher/networks/actor_critic_nets.py#L117-L177)). Khoảng cách "tự nhiên" giữa hai distribution là KL-divergence, mà Fisher information matrix `F(θ) = E_π[∇_θ log π · ∇_θ log π^T]` chính là local Riemannian metric trên statistical manifold (Amari 1998). Khoảng cách Euclid `‖θ_1 - θ_2‖_2` không tương quan đơn điệu với `KL(π_{θ_1} ‖ π_{θ_2})`: hai params gần nhau theo `ℓ_2` có thể tạo ra hai policy rất khác nhau (ví dụ: hai network sai khác nhau bằng một permutation phép hoán vị neuron đầu ra giống hệt nhau).

**Hệ quả cho transfer**: nếu copy `θ_s` sang task `t` và optimizer tiếp tục theo gradient Euclid `∇L_t(θ_s)`, mỗi update kéo policy đi xa `π_s` không kiểm soát — value collapse và phải tốn updates để khôi phục lại entropy & cấu trúc đã học.

### 2.2. Adam moments mang theo "curvature memory" của source task

Adam dùng `m_t = β_1 m_{t-1} + (1-β_1) g_t` và `v_t = β_2 v_{t-1} + (1-β_2) g_t^2`. Khi resume từ source-task optimizer state, các moments này tích lũy curvature **của loss landscape source**. Khi chuyển sang target, gradient `g_t` có scale/anisotropy khác nhưng `v_{t-1}` vẫn từ source — bước đầu tiên trên target dùng learning-rate-per-coordinate sai. Phải mất ~`1/(1-β_2) ≈ 1000` update để `v` "tẩy" về thông tin target.

**Lưu ý cho thiết kế baseline**: optimizer state thường **không** được save cùng `flax.training.checkpoints.save_checkpoint` mặc định — `restore_checkpoint` ([`examples/train_rlpd.py:75-80`](../examples/train_rlpd.py#L75-L80)) chỉ khôi phục `agent.state` (params + opt state nếu được lưu). Phải kiểm tra xem `JaxRLTrainState` ([common.py:81-230](../serl_launcher/serl_launcher/common/common.py)) có serialize `opt_state` không. Nếu có ⇒ vấn đề 2.2 tồn tại; nếu không ⇒ Adam reset moments, vấn đề 2.2 biến mất (nhưng 2.1 và 2.3 vẫn còn).

### 2.3. Straight-line interpolation đi qua high-loss barrier

Frankle et al. 2020 ("Linear Mode Connectivity and the Lottery Ticket Hypothesis") chỉ ra: hai mode tốt của một mạng thường **không** được nối bởi đường thẳng low-loss trong không gian Euclid; nhưng được nối bởi **path low-loss có cong** (mode connectivity). Trong transfer:

```
                     loss landscape (cross-section)
                          ┌──────────────────┐
   ────●─────────────────×────────────────●──── (θ_s, θ_t* hai optimum)
       θ_s                                  θ_t*
         \                                    /
          \   Euclid straight-line          /
           \    (đi qua barrier ×)        /
            \                            /
             ●——————————————————————————●
              ↑                          ↑
              geodesic men theo manifold low-loss
```

Riemannian interpolation (geodesic theo metric Fisher hoặc theo Stiefel) có thể tránh barrier × ⇒ điểm khởi tạo `θ_0^t` ở vùng loss thấp hơn ⇒ ít updates đầu để "leo ra khỏi" peak loss.

### 2.4. Tóm lược

Cả ba lý do (2.1, 2.2, 2.3) đều **plausible nhưng không tự động chứng minh 30% gain**. Đây là motivation, không phải bằng chứng. Bằng chứng phải đến từ thực nghiệm có power analysis (Section 11).

---

## 3. Literature support

Trích dẫn dưới đây đều là paper đã xuất bản, không hư cấu. Không phải tất cả đều support thẳng H1; một số được nêu để hiệu chỉnh kỳ vọng.

### 3.1. Pro: nền tảng Riemannian optimization

1. **Kakade (2002), *"A Natural Policy Gradient"*.** Đề xuất natural gradient `F^{-1} ∇L` cho policy. Cơ sở lý thuyết cho V1.
2. **Schulman et al. (2015), *"Trust Region Policy Optimization" (TRPO)*.** Update bị bound bởi KL ball — chính là một step Riemannian trên statistical manifold. Cơ sở cho V2.
3. **Martens & Grosse (2015), *"Optimizing Neural Networks with Kronecker-factored Approximate Curvature" (K-FAC)*.** Approx Fisher tractable cho deep nets. Tool chính của V1.
4. **Bécigneul & Ganea (2019), *"Riemannian Adaptive Optimization Methods"* (ICLR).** Định nghĩa **Riemannian Adam** chính danh cho manifold tổng quát. Đây là method được tên trong H1.
5. **Arjovsky et al. (2016), *"Unitary Evolution Recurrent Neural Networks"*.** Stiefel manifold optimization cho RNN. Cơ sở cho V3.
6. **Li et al. (2020), *"Efficient Riemannian Optimization on the Stiefel Manifold via the Cayley Transform"* (ICLR).** "Cayley Adam" — practical Stiefel Adam. V3.

### 3.2. Pro: geodesic / manifold-aware model fusion

7. **Lin et al. (2020), *"Model Fusion via Optimal Transport"* (NeurIPS).** Wasserstein-OT alignment giữa hai mạng trước khi average — chính là một geodesic Wasserstein. Inspiration cho V2 geodesic init.
8. **Wortsman et al. (2022), *"Model Soups"* (ICML).** Linear interp giữa fine-tunes thắng single model. **Đối lập với** geodesic claim — cho thấy ngay cả Euclid interp cũng tốt khi mode connectivity hold.

### 3.3. Hiệu chỉnh kỳ vọng (counterpoint)

9. **Frankle et al. (2020), *"Linear Mode Connectivity and the Lottery Ticket Hypothesis"* (ICML).** Khi mạng đủ overparameterized và train cùng init, mode connectivity gần linear — geodesic gain biến mất. Hàm ý: gain của V1-V3 có thể nhỏ trên SAC (overparameterized) và lớn trên small MLP.
10. **Henderson et al. (2018), *"Deep RL That Matters"*.** Variance cao trong deep RL benchmark ⇒ effect size 30% không đủ lớn nếu σ noise lớn. Cần seeds ≥ 5 thì mới detect.

### 3.4. Khoảng trống literature

- **Riemannian optimization × image-based deep RL (SAC, DrQ)**: gần như không có paper trực diện. K-FAC trong RL thường được áp dụng cho PPO/TRPO trên state-vector (Mujoco), không trên pixel SAC.
- **Manifold-aware transfer trong robotic manipulation**: chưa thấy. Đây vừa là **cơ hội** (novelty) vừa là **rủi ro** (không có guidance).

---

## 4. Đánh giá khả thi (Feasibility verdict)

| Khía cạnh | Khả thi | Rủi ro | Mitigation |
|---|---|---|---|
| **Lý thuyết V1 (Fisher/natural grad)** | Cao | Fisher empirical noisy khi batch nhỏ (256) | Damping schedule, EMA Fisher |
| **Lý thuyết V2 (KL trust region)** | Cao | β annealing dễ sai → policy mất exploration | Anneal β theo entropy actual, không theo step |
| **Lý thuyết V3 (Stiefel)** | Trung bình | MLP Dense `(256→256)` là vuông, OK; nhưng `(576→256)`, `(256→6)` không vuông ⇒ phải dùng Oblique manifold thay | Chuyển sang `Oblique(n,p)` (unit-norm rows) cho non-square |
| **Lý thuyết V4 (SE(3) action)** | Thấp cho sample efficiency | Action delta 6-DoF dùng phép cộng là gần đúng tốt với scale nhỏ (`ACTION_SCALE=0.01`) — SE(3) exp-map chỉ đem lại lợi thế khi delta lớn | Defer V4 hoặc chỉ test orthogonally |
| **Kỹ thuật JAX** | Cao | `kfac-jax` API nặng, học cost ~1 tuần | Tham khảo example trong `kfac-jax/examples/` |
| **Compute** | Trung bình | K-FAC ~3-5× Adam wallclock; 6 cặp × 3 seeds × 2 method × 50k steps ≈ 720 GPU-hours | Giảm scope: 3 cặp pilot trước khi full 6 |
| **Benchmark** | Trung bình | Repo không có sim ⇒ phải dựng harness | M0 = 2 tuần, recommend Meta-World ML10 |
| **30%-claim** | **Aggressive** | Literature gain natural-grad vs vanilla là **10-40%** trên Mujoco; trên image-SAC chưa rõ | Sẵn sàng weaken H1 thành "≥15%" nếu pilot < 30% |
| **Real-robot transfer** | Ngoài scope | Sim-to-real không tự động | Disclaimer rõ trong paper; real eval optional |

**Verdict tổng**: **GO với điều kiện** (i) chấp nhận M0 + M1 ~3 tuần trước khi thấy gain đầu tiên, (ii) sẵn sàng weaken claim từ 30% xuống 15-20% nếu pilot cho thấy, (iii) chấp nhận negative result là output hợp lệ. Hypothesis có defensible theoretical basis nhưng empirical 30% trên image-SAC transfer là điểm chưa có precedent.

---

## 5. Rủi ro & failure modes

### 5.1. Confounding (gain đến từ đâu?)

Nếu V3 (Stiefel) win, có thể không phải do manifold mà do **orthogonal weight matrices có conditioning tốt hơn** ⇒ ablation cần Adam + spectral norm reg matched. Tương tự V2 (KL): gain có thể từ behavioral cloning implicit (KL với `π_s` ≈ BC loss), không từ geodesic.

**Ablation cần**:
- **A1**: Adam + L2 weight decay với norm matched với Stiefel constraint.
- **A2**: Adam + BC loss `‖π_θ - π_s‖²` thay vì KL trust region.
- **A3**: Adam + reset optimizer state (`m, v ← 0`) ngay khi transfer — kiểm tra giả thuyết 2.2.
- **A4**: K-FAC nhưng **không** geodesic init — tách hiệu ứng optimizer vs init.
- **A5**: Geodesic init nhưng **Adam** tiếp tục — tách hiệu ứng init vs optimizer.

### 5.2. Curvature estimation error

Fisher empirical `F̂ = (1/B) Σ ∇log π ∇log π^T` với batch B=256 có rank ≤ 256 << dim(θ) ≈ 10⁶. K-FAC mitigate bằng Kronecker factor nhưng vẫn cần damping `λ` đủ lớn:

```
F_damped = F̂ + λ · I,    λ ∈ [0.001, 0.1] adaptive
```

Damping quá nhỏ ⇒ noise dominate; quá lớn ⇒ K-FAC ≈ Adam scaled. `kfac-jax` có auto-damping; theo dõi `λ` trong log.

### 5.3. Negative transfer

Nếu source task `s` rất khác target `t` (vd. `egg_flip → ram_insertion`), `θ_s` có thể là **bad init** — Riemannian transfer KHÔNG thể cứu. Failure mode: success rate sau init thấp hơn random init.

**Mitigation**:
- **Critic warmup**: train chỉ critic với data từ target demo (đã có 20 demo theo HIL-SERL) trước khi mở actor.
- **Geodesic with α ∈ [0.5, 0.8]**: không full transfer, blend với random init.
- **Source selection**: chỉ chọn source-target có "task affinity score" cao (đo qua similarity của reward classifier feature, hoặc demo trajectory).

### 5.4. Sim-to-real gap

Mọi kết quả sim **không** tự động kết luận cho Franka real. Đây là disclaimer cần đặt rõ trong abstract paper.

**Optional real-validation** (out of scope feasibility): nếu có chỉ 1-2 GPU-day budget cho real, test 1 cặp (vd. `usb_pickup → ram_insertion`) trên Franka — đủ để chứng minh "không catastrophic regression", không đủ để chứng minh 30%.

### 5.5. Reproducibility & seed sensitivity

Henderson 2018 cho thấy deep RL kết quả dễ biến động theo seed. Mitigation: minimum 5 seeds (không 3 như default), confidence interval bootstrap với BCa method, không dùng standard t-test.

---

## Phần B — Design / Method

## 6. Định nghĩa hình thức policy transfer trong HIL-SERL

### 6.1. Notation

- Tập task `T = {ram_insertion, usb_pickup_insertion, object_handover, egg_flip}` (4 task của hil-serl, sẽ replace bằng Meta-World ML10 cho benchmark sim).
- Cho mỗi task `t ∈ T`: SAC tuple `(π_θ^t, Q_φ^t, α_t)` với param tree theo Section 9.5 của [ram_insertion_buffer_reward.md](ram_insertion_buffer_reward.md#9-cấu-trúc-mạng-actor--critic).
- Source task `s`: train tới hội tụ ⇒ checkpoint `Θ_s = {θ_s^actor, φ_s^critic, α_s, θ_s^encoder}`. Lưu ý encoder ResNet-10 frozen ([resnet_v1.py:287-289](../serl_launcher/serl_launcher/vision/resnet_v1.py#L287-L289)) — không transfer-relevant.
- Target task `t ≠ s`: bắt đầu với checkpoint `Θ_0^t = T(Θ_s)` qua một operator `T`. SAC update tiếp tục với batch sample 50/50 từ replay+demo buffer của target.

### 6.2. Bốn operator transfer

| Variant | `T(Θ_s)` | Optimizer tiếp tục |
|---|---|---|
| **Euclidean baseline** | Identity copy: `θ_0^t = θ_s^actor`, `φ_0^t = φ_s^critic`, encoder copy | Adam (như hiện tại) |
| **V1 Fisher-geodesic** | `θ_0^t = Exp_{θ_s}(α · Log_{θ_s}(θ_rand))` theo Fisher metric | K-FAC |
| **V2 Wasserstein-geodesic (policy)** | `π_0^t = OT-interp(π_s, π_rand; α)`, params decode-back | Adam + KL penalty `β · KL(π_θ ‖ π_s)` |
| **V3 Stiefel-geodesic** | Mỗi Dense `W`: project vào Stiefel/Oblique trước, sau đó geodesic | Riemannian Adam trên Stiefel |
| **V4 SE(3)-action (orthogonal)** | Identity copy params, nhưng đổi cách action delta được áp dụng | Adam (như hiện tại) — V4 stack lên bất kỳ V0-V3 nào |

Tham số `α ∈ [0, 1]`: `α = 0` full transfer, `α = 1` full random ⇒ `α` là hyperparam tune.

### 6.3. Đo lường

Mỗi run (cấu hình × seed):
- Log `info['succeed']` mỗi episode.
- Rolling success rate window 20: `r_w(N) = (1/20) Σ_{i=N-19}^{N} succeed_i`.
- `ITT₉₀ = min{N : r_w(N) ≥ 0.9}`; nếu không bao giờ đạt trong budget `N_max=100k`, set `ITT₉₀ = ∞` và đếm là censored.
- `AUC = Σ_{N=0}^{N_max} r_w(N)` cho per-step success rate.

---

## 7. Bốn variants Riemannian — bảng tổng hợp

| # | Manifold | Module áp dụng | Optimizer | Geodesic interp init | Compute overhead | Ưu tiên |
|---|---|---|---|---|---|---|
| **V0** (baseline) | `ℝ^n` Euclid | — | Adam | Identity copy | 1.0× | Required baseline |
| **V1** | Fisher / full-params | actor MLP + critic MLP (params trong `modules_actor`, `modules_critic`) | **K-FAC** (`kfac-jax`) | `θ_0 = θ_s + α · F_s^{-1/2}(θ_rand - θ_s)` | ~3-5× | **MAIN** |
| **V2** | KL-ball / policy dist | actor only | Adam + KL trust region penalty | Wasserstein-2 OT giữa `π_s` và `π_rand` | ~1.5× | Strong secondary |
| **V3** | Stiefel/Oblique | mọi `nn.Dense` trong MLP[256,256] và Dense(action_dim) | **Riemannian Adam** (`rieoptax` hoặc Cayley) | Geodesic trên Stiefel (Cayley transform) | ~1.2× | Ablation (cheap) |
| **V4** | SE(3) action | action processing trong wrapper | Adam (không touch optimizer) | Identity init | ~1.05× | Orthogonal — stack lên V0-V3 |

Ghi chú **encoder**: `pretrained_encoder` (ResNet-10) frozen ⇒ không vào Riemannian scope. `EncodingWrapper` Dense(64) cho proprio + Dense(256) bottleneck của `PreTrainedResNetEncoder` ([resnet_v1.py:374-378](../serl_launcher/serl_launcher/vision/resnet_v1.py#L374-L378)) **có** vào scope vì chúng update.

### 7.1. Cách stack V4 với V0-V3

V4 không touch param/optimizer — nó đổi semantics action trong `RelativeFrame` wrapper:

```
V0_baseline = (T_eucl, Adam, action_addition)
V0+V4       = (T_eucl, Adam, action_se3_expmap)
V1+V4       = (T_fisher_geodesic, K-FAC, action_se3_expmap)
...
```

⇒ V4 đôi với mỗi V0-V3 cho **8 combo total** (4 base × 2 action variants). Nhưng để giữ ablation tractable, đề xuất chỉ thêm V4 cho V1 và V0 (2 thêm combo) ⇒ tổng 6 cấu hình.

---

## 8. Công thức cụ thể

### 8.1. V1 — Fisher natural gradient & K-FAC

**Update rule**:
```
g_t = ∇_θ L(θ_t)
F_t ≈ Σ_layer Kron(A_layer, S_layer)        # K-FAC factorization
θ_{t+1} = θ_t - η · (F_t + λI)^{-1} g_t
```
với:
- `A_layer`: covariance của activations đầu vào layer.
- `S_layer`: covariance của pre-activation gradients.
- `λ`: damping, auto-tuned bởi `kfac-jax` qua heuristic Tikhonov.
- `η`: learning rate, default `1e-3` (K-FAC thường > Adam vì step đã preconditioned).

**Fisher-geodesic init**:
```
# Approximate Exp_{θ_s} trên Fisher manifold bằng quadratic interp:
g_rand = sample from N(0, σ² I)              # random direction
v = F_s^{-1/2} · g_rand                       # whiten by source Fisher
θ_0^t = θ_s + α · v,  α ∈ {0, 0.2, 0.5, 0.8, 1.0}
```
Trong thực tế, vì computing `F^{-1/2}` toàn cục đắt, dùng layer-wise Cholesky của Kron factor:
```
F_layer^{-1/2} = (A_layer^{-1/2}) ⊗ (S_layer^{-1/2})
```

**Pseudo-code**:
```python
# serl_launcher/utils/transfer.py (NEW)
def fisher_geodesic_init(theta_s, F_s_kfac, alpha=0.5, seed=0):
    """θ_0 = θ_s + α · F_s^{-1/2} (θ_rand - θ_s)"""
    theta_rand = init_random_params(seed)
    delta = tree_map(sub, theta_rand, theta_s)
    whitened = tree_map(
        lambda d, F: whiten_by_kfac(d, F),  # F = (A, S) Kron factor
        delta, F_s_kfac,
    )
    return tree_map(lambda t, d: t + alpha * d, theta_s, whitened)
```

### 8.2. V2 — Wasserstein/KL trust region

**Loss modification**:
```
L_actor_V2 = L_actor_SAC + β_t · D_KL(π_θ ‖ π_s)
β_t = β_0 · exp(-t / τ),   β_0=1.0, τ=10k steps
```
Khi `t → ∞`, `β_t → 0` ⇒ policy free.

**Wasserstein-2 geodesic init** giữa hai `TanhMultivariateNormalDiag`:
Vì cả hai là diagonal Gaussian sau push qua `tanh`, W2 giữa Gaussian phần (means, stds) có closed form:
```
W2(N(μ_1, Σ_1), N(μ_2, Σ_2))² = ‖μ_1 - μ_2‖² + ‖Σ_1^{1/2} - Σ_2^{1/2}‖_F²
```
McCann-interpolation `α ∈ [0,1]`:
```
μ_α = (1-α) μ_s + α μ_rand
Σ_α^{1/2} = (1-α) Σ_s^{1/2} + α Σ_rand^{1/2}
```
Vì policy output là `Dense(means)`, `Dense(log_stds)` ([actor_critic_nets.py:139-145](../serl_launcher/serl_launcher/networks/actor_critic_nets.py#L139-L145)) — interp trên `(means, stds)` tương đương interp trên bias của Dense layer cuối (khi obs lookup là identity-mean), **không** trùng với interp params toàn bộ. Đây là **policy-distribution interp**, không phải param interp.

### 8.3. V3 — Stiefel/Oblique Riemannian Adam

**Manifold cho mỗi Dense weight `W ∈ ℝ^{m×n}`**:
- Nếu `m = n`: **Stiefel** `St(n,n) = {W : W^T W = I}`.
- Nếu `m ≠ n`: **Oblique** `Ob(m,n) = {W : diag(W^T W) = 1}` (unit-norm columns).

**Update rule (Cayley transform, Li 2020)**:
```
g = ∇_W L                                    # Euclidean gradient
g_R = g - W · sym(W^T g)                     # project to tangent space
A = g_R · W^T - W · g_R^T                    # skew-symmetric
W_new = (I - η/2 · A)^{-1} (I + η/2 · A) · W # Cayley retraction
```
Cayley có ưu điểm: giữ orthogonality exact (đến precision FP32), không cần SVD/QR mỗi step.

**Riemannian Adam** version: Bécigneul & Ganea 2019, dùng parallel transport cho moments `m_t` giữa các tangent space.

**Geodesic init trên Stiefel** giữa `W_s, W_rand`:
```
M = log_Stiefel(W_s, W_rand)              # logarithm map
W_α = exp_Stiefel(α · M, W_s),  α ∈ [0,1]
```
Có closed form cho Stiefel qua SVD.

### 8.4. V4 — SE(3) action interpolation

Hiện tại trong `RelativeFrame` ([relative_env.py](../serl_robot_infra/franka_env/envs/relative_env.py)), action 6-DoF (Δx, Δy, Δz, Δroll, Δpitch, Δyaw) được áp vào pose tuyệt đối qua phép cộng tách rời translation và Euler rotation.

**Đổi sang SE(3) exp-map**:
```
# Hiện tại (Euclid):
new_pos = old_pos + R_old · Δp
new_rot = R_old · expm(skew(Δω))           # đã đúng cho rotation
# Vấn đề: với rotation lớn, hai chiều translation/rotation coupled.

# SE(3) version:
ξ = [Δp; Δω] ∈ ℝ^6                          # twist vector
T_old = SE3(R_old, t_old)
T_new = T_old · expm_SE3(ξ)                # left action of twist
new_R, new_t = SE3.unpack(T_new)
```

**Lý do nghi ngờ V4 không đem lại nhiều gain**: `ACTION_SCALE = (0.01, 0.06, 1)` trong [ram_insertion config.py:47](../examples/experiments/ram_insertion/config.py#L47) cho thấy delta translation rất nhỏ (1cm) — Euclidean approx của SE(3) là chính xác đến O(scale²) = 10⁻⁴, có thể không đủ ảnh hưởng. V4 nên test nhưng kỳ vọng gain thấp.

### 8.5. Intuition diagram

```
         param space (1 cross-section, 2D)
         ↑ θ_2
         │
         │       ╭────────╮
         │      ╱ low-loss ╲
         │     │   region   │── π_s
         │      ╲          ╱
         │       ╰────×───╯               ← Euclid line crosses barrier ×
         │            │ Euclid                                            ●  π_random
         │            │ straight                                         ╱
         │            │                                                 ╱
         │            ●  θ_0 (Euclid init)                              ╱
         │           ╱│                                                ╱
         │          ╱ │   Fisher geodesic                             ╱
         │         ╱  │   (curves around                            ╱
         │        ╱   │    high-curvature ridge)                  ╱
         │       ●────●─────────────────────────────────────────●
         │     π_s    θ_0' (Fisher init)
         └──────────────────────────────────────────────────────────→ θ_1
```

---

## 9. Roadmap implement (M0-M4)

### M0 — Sim harness (2 tuần)

Repo hil-serl **không có sim**. Plan đề xuất 3 options, để user chọn:

| Option | Pro | Con | Effort |
|---|---|---|---|
| **A. Meta-World ML10** (recommended) | Chuẩn cộng đồng transfer-RL; 10 source → 5 target; built-in success metric | Manipulation đơn giản (cube/door), không vision-rich như Franka real | ~1 tuần wrap vào SACAgent interface |
| **B. franka_sim MuJoCo replica** | Relevant với hil-serl real (cùng task RAM/USB); chứng cứ pre-real-robot tốt | Phải dựng MuJoCo XML, reward classifier không có ⇒ dense reward fallback; sim-to-real gap vẫn cần ablation | ~2 tuần |
| **C. DMC + Adroit** | Domain diversity; DMC vision benchmark | Locomotion + dexterous khác xa robotic-arm manipulation; transfer matrix khó interpret | ~1-1.5 tuần |

**Recommendation: Option A** — fast, defensible, có ML10 transfer protocol công bố sẵn (Yu et al. 2019). Folder mới `examples/sim_harness/{metaworld_env.py, run_transfer.py, README.md}`.

### M1 — Baseline transfer (1 tuần)

- Implement `T_eucl` (identity copy + reset Adam).
- Implement metric logging: ITT₉₀, AUC, transferability matrix.
- Chạy 3 cặp pilot × 3 seeds × 50k steps để có baseline numbers.
- Validation: ITT₉₀ phải finite cho ít nhất 2/3 cặp pilot.

### M2 — V1 K-FAC + Fisher geodesic (2-3 tuần)

- Add dependency `kfac-jax` vào [serl_launcher/setup.py](../serl_launcher/setup.py).
- Mở rộng `make_optimizer` ([common/optimizers.py:6-56](../serl_launcher/serl_launcher/common/optimizers.py#L6-L56)) với arg `optimizer_type ∈ {adam, adamw, kfac, riemannian_adam}`.
- Wire qua `SACAgent.create` ([sac.py:348-393](../serl_launcher/serl_launcher/agents/continuous/sac.py#L348-L393)) — đã có `optimizer_kwargs` slot.
- File mới `serl_launcher/utils/transfer.py` với `fisher_geodesic_init`, `wasserstein_init`, `stiefel_init`.
- CLI flag `--optimizer={adam,kfac}` và `--transfer_init={identity,fisher,wasserstein,stiefel}`, `--transfer_alpha=0.5` cho [`train_rlpd.py`](../examples/train_rlpd.py).
- Validation: sanity check 1 từ Section 12.

### M3 — V2/V3/V4 ablations (3-4 tuần)

- V2 (1 tuần): KL penalty trong actor loss + `wasserstein_init`. Lưu vào `results/transfer/v2/`.
- V3 (1 tuần): `rieoptax` hoặc viết Cayley-Adam thuần JAX (~200 lines). Stiefel/Oblique constraint trong `Critic`/`Policy` MLP.
- V4 (1 tuần): chỉ touch `relative_env.py` — đổi `+= Δa` thành SE(3) exp-map. Test isolation (chỉ V0+V4 vs V0).
- Ablation A1-A5 (Section 5.1) chạy song song.

### M4 — Phân tích & paper (2 tuần)

- Transferability matrices (Euclid vs từng variant).
- Ablation table.
- Sensitivity sweep: `α ∈ {0, 0.2, 0.5, 0.8, 1.0}`, damping `λ ∈ {10⁻³, 10⁻², 10⁻¹}`.
- Bootstrap BCa 95% CI cho `R`.
- Power check post-hoc.

**Tổng thời gian thô**: 11-13 tuần FTE.

---

## 10. Điểm tích hợp cụ thể trong codebase

| Việc | File cần sửa | Đặc tính sửa |
|---|---|---|
| Optimizer factory | [`serl_launcher/serl_launcher/common/optimizers.py`](../serl_launcher/serl_launcher/common/optimizers.py) | Mở rộng `make_optimizer` với `optimizer_type` + sub-kwargs. Đây là **single entry-point** — mọi optimizer Adam trong codebase đều qua đây. Không break BC. |
| Agent wiring | [`serl_launcher/serl_launcher/agents/continuous/sac.py:348-393`](../serl_launcher/serl_launcher/agents/continuous/sac.py#L348-L393) | `create()` đã nhận `optimizer_kwargs` — chỉ cần propagate field mới. |
| Apply gradient hook (cho K-FAC) | [`serl_launcher/serl_launcher/common/common.py:137-169`](../serl_launcher/serl_launcher/common/common.py#L137-L169) | `JaxRLTrainState.apply_gradients` dùng `tx.update()` standard. K-FAC cần curvature update song song — đây là **điểm rủi ro nhất**, có thể phải tách flow. |
| CLI | [`examples/train_rlpd.py`](../examples/train_rlpd.py) | Thêm flags: `--optimizer`, `--transfer_init`, `--transfer_alpha`, `--source_ckpt`. |
| Transfer init operator | **NEW** `serl_launcher/serl_launcher/utils/transfer.py` | Tách riêng từ training loop. Pattern theo `load_resnet10_params` ([train_utils.py:103-164](../serl_launcher/serl_launcher/utils/train_utils.py#L103-L164)) — key matching + partial load. |
| Sim harness | **NEW** `examples/sim_harness/` | Mirror cấu trúc `examples/experiments/ram_insertion/` để code RL không đổi. |
| Dependency | [`serl_launcher/setup.py`](../serl_launcher/setup.py) | Thêm `kfac-jax`, `rieoptax`, `metaworld` (Option A), pin `optax>=0.1.7`. |
| V4 action SE(3) | [`serl_robot_infra/franka_env/envs/relative_env.py`](../serl_robot_infra/franka_env/envs/relative_env.py) | Wrapper duy nhất chạm action delta. Touch isolated; V4 không đụng SAC. |

### 10.1. Scope chính xác param tree cho V1/V3

Theo Section 9.5 của [ram_insertion_buffer_reward.md](ram_insertion_buffer_reward.md#9-cấu-trúc-mạng-actor--critic) và xác nhận ở [sac.py:380-401](../serl_launcher/serl_launcher/agents/continuous/sac.py#L380-L401):

```
params:
├── modules_actor:
│   ├── encoder:                   ← KHÔNG vào Riemannian (frozen ResNet)
│   │   └── encoder_{wrist_1,wrist_2}:
│   │       ├── pretrained_encoder ← frozen, skip
│   │       ├── SpatialLearnedEmbeddings_0  ← VÀO scope (kernel)
│   │       ├── Dense_0 (bottleneck 256)    ← VÀO scope
│   │       └── LayerNorm_0
│   ├── network (MLP[256,256]):    ← VÀO scope (V1, V3 chính)
│   │   ├── Dense_0 (576 → 256)
│   │   ├── LayerNorm_0
│   │   ├── Dense_1 (256 → 256)    ← Stiefel-eligible (square)
│   │   └── LayerNorm_1
│   ├── Dense_0 (256 → 6 means)    ← VÀO scope
│   └── Dense_1 (256 → 6 log_stds) ← VÀO scope
├── modules_critic:                ← Tương tự, có thêm critic_ensemble vmap dim
│   └── critic_ensemble:
│       └── ... (mirror actor structure, input 582-D)
└── modules_temperature:
    └── log_alpha (scalar)         ← Không cần Riemannian (1-D)
```

⇒ Riemannian scope chính: **MLP[256,256] của actor + critic** (4 Dense + 4 LayerNorm), cộng các Dense output (means/log_stds/Q-value). Encoder ResNet ngoài scope.

### 10.2. Câu hỏi cần xác minh trước khi code M2

1. `JaxRLTrainState` có serialize `opt_state` khi `save_checkpoint` không? Nếu có ⇒ Section 2.2 hiệu lực; nếu không ⇒ test "Adam moments reset" trivially true.
2. `kfac-jax` có hỗ trợ Flax `nn.LayerNorm`? (LayerNorm có affine params, K-FAC thường skip hoặc treat as Adam.)
3. Liệu Meta-World ML10 obs có dạng tương thích với `SERLObsWrapper` ([wrappers.py](../serl_launcher/serl_launcher/wrappers/serl_obs_wrappers.py))? Nếu không ⇒ cần adapter wrapper.

---

## Phần C — Verification & Đo lường

## 11. Cách đo "30%-claim" defensibly

### 11.1. Power analysis (a priori)

Cho effect size kỳ vọng `μ_R = 0.30`, độ lệch chuẩn σ_R ≈ 0.25 (ước từ literature, ví dụ TRPO vs PPO trên Mujoco), confidence 95%, power 80%:
```
n = (z_{α/2} + z_β)² · σ² / μ² = (1.96 + 0.84)² · 0.0625 / 0.09 ≈ 5.4
```
⇒ cần ≥ 6 đơn vị (cặp × seed). Vì có censored data (`ITT₉₀ = ∞`), inflate factor 3× ⇒ **18-25 đơn vị**.

Plan đề xuất: **6 cặp × 5 seeds = 30 đơn vị** — đủ power với buffer cho censored.

### 11.2. Statistical test

- **Per-pair**: paired bootstrap BCa (Efron 1987) cho `R_pair = mean_seed[(ITT_eucl - ITT_riem)/ITT_eucl]`. 10000 resamples.
- **Aggregate**: hierarchical bootstrap qua pair → seed, report mean `R̄` với 95% CI BCa.
- **Censored ITT₉₀**: dùng Kaplan-Meier estimator nếu > 20% runs censored; nếu không, treat `∞ = N_max` (conservative).
- **Multiple comparison**: nếu so 4 variants (V1-V4) với baseline, Holm-Bonferroni correction.

### 11.3. Decision rule

| Outcome | Action |
|---|---|
| `R̄ ≥ 0.30`, CI loại trừ 0 | **Strong claim confirmed** — submit |
| `0 < R̄ < 0.30`, CI loại trừ 0 | **Weak claim** — re-frame paper: "Riemannian gives statistically significant but modest gain (X%)" |
| CI bao gồm 0 | **Null result** — vẫn report, định khung "Riemannian không cải thiện image-SAC transfer rõ rệt" |
| `R̄ < 0` | **Negative result** — analyze failure modes (Section 5), publish as cautionary |

### 11.4. Reproducibility checklist

- All seeds fixed (5 seeds: 42, 43, 44, 45, 46).
- Wandb logging mọi run.
- Save raw `ITT₉₀` per run trong `results/transfer/{variant}/seed_{i}/itt.json`.
- Release: optimizer code, transfer init code, sim harness.

---

## 12. Verification (sanity checks trước khi tin số đo)

| # | Check | Pass criterion | Failure indicates |
|---|---|---|---|
| **S1** | Riemannian vs Adam **from-scratch** trên cùng task | Performance trong ±5% sau 50k steps | Bug optimizer; Riemannian không phải Adam-equivalent ở `α=1` |
| **S2** | K-FAC Fisher trace `tr(F_t)` qua training | Giảm đơn điệu hoặc plateau | Damping sai; Fisher estimation diverge |
| **S3** | `α=0` full transfer init | Success rate sau 0 step ≥ source-task rate | Transfer operator có bug, params copy sai |
| **S4** | Stiefel constraint sau mỗi update | `‖W^T W - I‖_F < 10⁻⁴` | Cayley retraction sai precision |
| **S5** | KL trust region V2 với β rất nhỏ | Converge cùng tốc độ với Adam baseline | KL term dominate, không decay đúng |
| **S6** | SE(3) action V4: action `(0,0,0,0,0,0)` | TCP không di chuyển (sanity zero-action) | exp_SE3 implementation sai |
| **S7** | Wasserstein init V2: với `α=0` | `π_0 = π_s` exact | OT solver có bug |

Mọi check **phải pass** trước khi chạy full benchmark M2/M3.

---

## Phụ lục — Tham chiếu chéo nhanh

| Chủ đề | Tham chiếu |
|---|---|
| Param tree, actor/critic architecture | [ram_insertion_buffer_reward.md § 9](ram_insertion_buffer_reward.md#9-cấu-trúc-mạng-actor--critic) |
| Buffer/reward pipeline | [ram_insertion_buffer_reward.md § 1-8](ram_insertion_buffer_reward.md) |
| Optimizer factory | [optimizers.py](../serl_launcher/serl_launcher/common/optimizers.py) |
| SAC create/update | [sac.py](../serl_launcher/serl_launcher/agents/continuous/sac.py) |
| TrainState | [common.py](../serl_launcher/serl_launcher/common/common.py) |
| Checkpoint restore | [train_rlpd.py:75-80](../examples/train_rlpd.py#L75-L80) |
| Partial-param loader (template) | [train_utils.py:103-164](../serl_launcher/serl_launcher/utils/train_utils.py#L103-L164) |
| Action wrapper (V4) | [relative_env.py](../serl_robot_infra/franka_env/envs/relative_env.py) |

**Papers đã trích (không hư cấu)**: Kakade 2002 (NPG); Schulman 2015 (TRPO); Martens & Grosse 2015 (K-FAC); Bécigneul & Ganea 2019 (Riemannian Adam); Arjovsky 2016 (Unitary RNN); Li 2020 (Cayley Adam); Lin 2020 (OT Model Fusion); Wortsman 2022 (Model Soups); Frankle 2020 (Linear Mode Connectivity); Henderson 2018 (Deep RL That Matters); Yu 2019 (Meta-World); Amari 1998 (Natural Gradient).

---

## Kết luận một dòng

**Hypothesis defensible về lý thuyết, mức 30% gain là aggressive nhưng có literature gần (10-40% trên Mujoco/PPO) làm precedent; rủi ro chính là (i) chưa ai làm Riemannian-image-SAC transfer trước, (ii) cần dựng sim harness vì repo không có sim. Khuyến nghị: GO với pilot 3 cặp × 3 seeds trước, sẵn sàng weaken claim xuống 15-20% nếu pilot không đạt.**
