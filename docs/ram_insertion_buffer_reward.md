# RAM Insertion — Cấu trúc Buffer và Reward (Data Flow chi tiết)

Tài liệu này bổ sung cho [franka_walkthrough.md](franka_walkthrough.md), tập trung vào **cách dữ liệu chảy qua hệ thống khi train task `ram_insertion`**: từ quan sát của robot → reward classifier → transition → replay/demo buffer → batch huấn luyện SAC. Mọi đường dẫn dưới đây là tương đối tới gốc repo `hil-serl/`.

---

## 1. Tổng quan kiến trúc Actor – Learner

HIL-SERL chạy bất đồng bộ trên hai node, giao tiếp qua `agentlace` (TrainerServer/TrainerClient):

```
                ┌─────────────────────────────────────────────┐
                │                 ACTOR node                  │
                │  (examples/train_rlpd.py :: actor)          │
                │                                             │
                │  Franka env  ──►  policy / spacemouse       │
                │       │                 │                   │
                │       ▼                 ▼                   │
                │   transition       intervened?              │
                │       │                 │                   │
                │       ▼                 ▼                   │
                │  QueuedDataStore   QueuedDataStore (intvn)  │
                └──────────┬──────────────┬───────────────────┘
                           │ TCP/agentlace│
                           ▼              ▼
                ┌─────────────────────────────────────────────┐
                │                LEARNER node                 │
                │  (examples/train_rlpd.py :: learner)        │
                │                                             │
                │   replay_buffer ◄──"actor_env"              │
                │   demo_buffer   ◄──"actor_env_intvn"        │
                │       + demos đã ghi sẵn (--demo_path)      │
                │                                             │
                │   sample 50/50  ──►  SACAgent.update()      │
                │       ▲                  │                  │
                │       │                  ▼                  │
                │       │            new params  ──► publish ─┘ (→ actor)
                │       └─── checkpoint mỗi 5000 step
                └─────────────────────────────────────────────┘
```

Hai script khởi chạy hai node:
- [examples/experiments/ram_insertion/run_actor.sh](../examples/experiments/ram_insertion/run_actor.sh) — chỉ chạy `--actor`.
- [examples/experiments/ram_insertion/run_learner.sh](../examples/experiments/ram_insertion/run_learner.sh) — chạy `--learner` kèm `--demo_path=...`.

Cả hai cùng gọi vào [examples/train_rlpd.py](../examples/train_rlpd.py).

---

## 2. Cấu hình điều khiển luồng dữ liệu

Toàn bộ hyperparams điều phối buffer/learner được định nghĩa ở:

- [examples/experiments/config.py](../examples/experiments/config.py) — `DefaultTrainingConfig` (mặc định chung).
- [examples/experiments/ram_insertion/config.py](../examples/experiments/ram_insertion/config.py) — `TrainConfig` riêng cho RAM insertion (override).

Các trường quan trọng:

| Trường | Giá trị (RAM insertion) | Vai trò |
|---|---|---|
| `batch_size` | 256 | mỗi update SAC dùng 256 transitions |
| `replay_buffer_capacity` | 200_000 | dung lượng replay + demo buffer |
| `training_starts` | 100 | learner chờ tới khi replay đủ 100 transitions |
| `random_steps` | 0 | actor không sample ngẫu nhiên trước |
| `steps_per_update` | 50 | mỗi 50 step learner publish param mới cho actor |
| `cta_ratio` | 2 | critic-to-actor update ratio (1 actor update / 2 critic update) |
| `discount` | 0.97 | γ của SAC |
| `buffer_period` | 1000 | mỗi 1000 step actor dump transition ra `.pkl` |
| `checkpoint_period` | 5000 | mỗi 5000 step learner lưu checkpoint |
| `max_episode_length` | 100 | trong `EnvConfig`, giới hạn 1 episode |
| `image_keys` | `["wrist_1", "wrist_2"]` | ảnh đưa vào policy |
| `classifier_keys` | `["wrist_1", "wrist_2"]` | ảnh đưa vào reward classifier |
| `proprio_keys` | `tcp_pose, tcp_vel, tcp_force, tcp_torque, gripper_pose` | proprio đưa vào policy |
| `setup_mode` | `single-arm-fixed-gripper` | gripper luôn đóng → action 6 DoF, không có grasp critic |

---

## 3. Reward — từ ảnh đến số 0/1

Reward của RAM insertion **không lấy trực tiếp từ Franka env**: env trả `rew=0` mặc định, sau đó một wrapper sẽ ghi đè reward bằng đầu ra của reward classifier.

### 3.1. Chuỗi wrapper bao quanh env

`TrainConfig.get_environment()` ([examples/experiments/ram_insertion/config.py:102-128](../examples/experiments/ram_insertion/config.py#L102-L128)) bọc env theo thứ tự (từ trong ra ngoài):

1. `RAMEnv` ([wrapper.py](../examples/experiments/ram_insertion/wrapper.py)) — thừa kế `FrankaEnv`, override `reset()`/`regrasp()`. Phím **F1** đặt cờ `should_regrasp` để chu kỳ reset tiếp theo thả/grasp lại RAM stick.
2. `GripperCloseEnv` — đóng cứng gripper, action giảm còn 6 DoF (xyz + rpy delta).
3. `SpacemouseIntervention` — nếu spacemouse được đẩy (norm > 0.001) thì action của policy bị thay bằng action của người, và `info["intervene_action"]` chứa action người. Đây là tín hiệu HIL.
4. `RelativeFrame` — chuyển frame về quanh `TARGET_POSE`.
5. `Quat2EulerWrapper` — đổi tcp pose từ quaternion sang euler.
6. `SERLObsWrapper` — gom obs thành dict `{state, wrist_1, wrist_2}` với `state` là concat các `proprio_keys`.
7. `ChunkingWrapper(obs_horizon=1, act_exec_horizon=None)` — thêm trục thời gian (T=1) vào obs, cần thiết cho buffer khung-xếp-chồng.
8. `MultiCameraBinaryRewardClassifierWrapper` — **chỗ reward được tính** (xem dưới).

### 3.2. Reward classifier

Được nạp bằng `load_classifier_func` ([serl_launcher/networks/reward_classifier.py:136-156](../serl_launcher/serl_launcher/networks/reward_classifier.py#L136-L156)):

- Kiến trúc: `BinaryClassifier` = `EncodingWrapper` (ResNet-10 pretrained, frozen) → Dense 256 → LayerNorm → ReLU → Dense 1. Output là **logit** (chưa sigmoid).
- Mỗi ảnh trong `classifier_keys` có riêng một encoder (`encoder_wrist_1`, `encoder_wrist_2`); features được concat trước Dense.
- Trọng số nạp từ `experiments/ram_insertion/classifier_ckpt/` (được train bằng [examples/train_reward_classifier.py](../examples/train_reward_classifier.py) trên dữ liệu thu bằng [examples/record_success_fail.py](../examples/record_success_fail.py)).

Hàm reward thực tế (config.py:123-126):

```python
def reward_func(obs):
    sigmoid = lambda x: 1 / (1 + jnp.exp(-x))
    return int(sigmoid(classifier(obs)) > 0.85 and obs['state'][0, 6] > 0.04)
```

Tức là **reward = 1** chỉ khi đồng thời:
1. Sigmoid(logit) > **0.85** (ngưỡng cao để giảm false-positive).
2. Z của TCP > **0.04** so với gốc relative frame — chốt chặn vật lý, đảm bảo cánh tay không ở quá thấp (tránh classifier nhầm tư thế).

`obs['state'][0, 6]` là chỉ số 6 của vector state đã chunk; với `proprio_keys = (tcp_pose=7 dim, tcp_vel=6, tcp_force=3, tcp_torque=3, gripper_pose=1)` thì index 6 ứng với phần tử cuối của `tcp_pose` (sau khi `Quat2EulerWrapper` thay 4 thành phần quaternion bằng 3 euler thì pose còn 6 dim → index 6 thực tế là phần tử đầu của `tcp_vel`, cụ thể vx; **trong code RAM insertion, sau `Quat2EulerWrapper` pose là 6 dim nên `state[0,6]` chính là chiều z của vận tốc**). Trên hệ relative frame các chỉ số có thể đổi; ý đồ tác giả ghi rõ: "added check for z position to further robustify classifier".

### 3.3. Lan toả reward + done

Trong `MultiCameraBinaryRewardClassifierWrapper.step` ([serl_robot_infra/franka_env/envs/wrappers.py:52-61](../serl_robot_infra/franka_env/envs/wrappers.py#L52-L61)):

```python
obs, rew, done, truncated, info = self.env.step(action)
rew = self.compute_reward(obs)       # ghi đè bằng classifier
done = done or rew                   # reward=1 ⇒ episode kết thúc
info['succeed'] = bool(rew)
```

Nghĩa là **episode kết thúc khi**:
- `MAX_EPISODE_LENGTH = 100` step đã trôi (done từ FrankaEnv), **hoặc**
- Classifier trả 1.

`truncated` (gymnasium): nếu hết max steps mà chưa thành công, đây là một truncated episode. Đáng chú ý là `masks` trong transition (xem mục 4) chỉ dùng `done`, không dùng `truncated`, để bootstrap đúng cho terminal-by-success vs. time-out.

---

## 4. Transition — đơn vị dữ liệu được lưu

Tại actor loop ([train_rlpd.py:188-202](../examples/train_rlpd.py#L188-L202)):

```python
transition = dict(
    observations=obs,           # {state, wrist_1, wrist_2}
    actions=actions,            # 6-DoF (đã override nếu có intervention)
    next_observations=next_obs,
    rewards=reward,             # 0 hoặc 1
    masks=1.0 - done,           # 0 nếu terminal-by-success, 1 nếu vẫn tiếp tục
    dones=done,
)
data_store.insert(transition)               # luôn vào replay
if already_intervened:
    intvn_data_store.insert(transition)     # đồng thời vào demo buffer
```

Điểm cốt lõi:

- Khi spacemouse can thiệp, `info["intervene_action"]` đè lên `actions` **trước khi** transition được tạo → buffer luôn lưu action **thực thi**, không phải action của policy.
- Cùng một transition do người can thiệp được nhân đôi: vào cả replay buffer (`actor_env`) **lẫn** demo buffer (`actor_env_intvn`).
- `masks = 1 - done`: dùng để dập bootstrap value ở terminal. Khi reward=1, `done=1` ⇒ `mask=0` ⇒ target Q = `r + γ·0·Q' = 1`.
- RAM insertion dùng `setup_mode = single-arm-fixed-gripper` nên `grasp_penalty` không tồn tại (chỉ các task `*-learned-gripper` mới có).

---

## 5. Hai buffer: Replay và Demo

Cả hai buffer đều là `MemoryEfficientReplayBufferDataStore` ([serl_launcher/data/data_store.py:44-77](../serl_launcher/serl_launcher/data/data_store.py#L44-L77)), wrap `MemoryEfficientReplayBuffer` ([serl_launcher/data/memory_efficient_replay_buffer.py](../serl_launcher/serl_launcher/data/memory_efficient_replay_buffer.py)) + lock thread-safe + interface `DataStoreBase` cho agentlace.

### 5.1. Vì sao "memory-efficient"?

Buffer lưu ảnh **không lặp lại** giữa `observations` và `next_observations`. Thay vào đó, mỗi step chỉ lưu *một* ảnh mới (ảnh của `next_obs`); khi sample, dùng `np.lib.stride_tricks.sliding_window_view` để lấy cửa sổ `[t-k, ..., t, t+1]` tái tạo cặp `(obs, next_obs)`. Hệ quả:

- Tốn ~½ bộ nhớ pixel so với cách lưu cả hai.
- Trường `pack_obs_and_next_obs=True` khi sample sẽ trả ảnh đã ghép sẵn `(B, T+1, H, W, C)` để mạng feed-forward một lần — tiết kiệm transfer CPU→GPU.

### 5.2. Cách điền dữ liệu

**Replay buffer** (online experience):
- Actor đẩy từng transition qua `agentlace` → server `register_data_store("actor_env", replay_buffer)` ([train_rlpd.py:266](../examples/train_rlpd.py#L266)) — đó chính là điểm gắn replay buffer vào pipeline.
- Khi resume training, các file `.pkl` trong `checkpoint_path/buffer/` được nạp lại ([train_rlpd.py:469-479](../examples/train_rlpd.py#L469-L479)).

**Demo buffer**:
1. Trước khi train, các file demo (`--demo_path`) được load và insert ([train_rlpd.py:458-466](../examples/train_rlpd.py#L458-L466)). Đây là 20 demo người dùng đã thu bằng [examples/record_demos.py](../examples/record_demos.py).
2. Trong khi train, mỗi transition mà người can thiệp (spacemouse) cũng được đẩy về demo buffer thông qua kênh `actor_env_intvn` ([train_rlpd.py:267](../examples/train_rlpd.py#L267)) — demo buffer "tự lớn lên" cùng tiến trình HIL.
3. Khi resume, file trong `checkpoint_path/demo_buffer/` cũng được nạp ([train_rlpd.py:481-493](../examples/train_rlpd.py#L481-L493)).

### 5.3. Persist & resume

Mỗi `buffer_period=1000` step ở actor ([train_rlpd.py:218-233](../examples/train_rlpd.py#L218-L233)):

```
checkpoint_path/
├── buffer/
│   ├── transitions_1000.pkl
│   ├── transitions_2000.pkl
│   └── ...
├── demo_buffer/
│   ├── transitions_1000.pkl     # chỉ chứa transition do người can thiệp
│   └── ...
└── checkpoint_<step>/           # do learner ghi mỗi 5000 step
```

`start_step` của actor được suy ra từ tên file `transitions_*.pkl` mới nhất → resume liền mạch.

---

## 6. Sampling — luật 50/50 của RLPD

Learner tạo hai iterator riêng ([train_rlpd.py:289-302](../examples/train_rlpd.py#L289-L302)):

```python
replay_iterator = replay_buffer.get_iterator(
    sample_args={"batch_size": config.batch_size // 2,    # 128
                 "pack_obs_and_next_obs": True}, ...)
demo_iterator  = demo_buffer.get_iterator(
    sample_args={"batch_size": config.batch_size // 2,    # 128
                 "pack_obs_and_next_obs": True}, ...)
```

Mỗi update SAC:

```python
batch      = next(replay_iterator)            # 128 từ online
demo_batch = next(demo_iterator)              # 128 từ demo + intervention
batch      = concat_batches(batch, demo_batch, axis=0)   # 256 tổng
agent, info = agent.update(batch, networks_to_update=...)
```

Đây chính là điểm cốt lõi của **RLPD (RL with Prior Data)**: nửa batch luôn rút từ demo/intervention để propagate giá trị nhanh, nửa kia từ trải nghiệm online để tránh distribution shift.

`cta_ratio = 2` nghĩa là mỗi vòng có (cta_ratio − 1) = 1 update **chỉ critic** rồi 1 update **đủ {critic, actor, temperature}** ([train_rlpd.py:319-338](../examples/train_rlpd.py#L319-L338)). Tổng cộng 2 critic updates : 1 actor update.

---

## 7. Vòng đời một step — sơ đồ tóm tắt

```
[Robot/RealSense]
      │ images + proprio
      ▼
FrankaEnv.step ──► chuỗi wrapper ──► (obs, 0, done_time, …)
                                          │
                  spacemouse?  ──► nếu có, override actions, set info["intervene_action"]
                                          │
                  MultiCameraBinaryRewardClassifierWrapper:
                       rew = (sigmoid(classifier(obs)) > 0.85) & (z > 0.04)
                       done = done_time or rew
                                          │
                          ┌───────────────┴───────────────┐
                          ▼                               ▼
                  transition dict                    info[succeed], info[episode]
                          │
       ┌──────────────────┴──────────────────┐
       ▼                                     ▼
   replay (actor_env)              demo (actor_env_intvn)  ← chỉ khi intervened
       │                                     │
       │   ─── agentlace TCP ───►            │
       ▼                                     ▼
   replay_buffer                       demo_buffer (+ 20 demo file)
       │                                     │
       └──────────► sample 128 + 128 ◄───────┘
                       │
                       ▼
                  SACAgent.update()
                       │  cứ 50 step
                       ▼
                  publish params ──► actor cập nhật
```

---

## 8. Mẹo đọc code khi debug

- Muốn xem reward thật sự được tính ở đâu: đặt break tại `MultiCameraBinaryRewardClassifierWrapper.compute_reward` ([serl_robot_infra/franka_env/envs/wrappers.py:47](../serl_robot_infra/franka_env/envs/wrappers.py#L47)).
- Muốn kiểm tra dạng transition đang vào buffer: in `transition.keys()` ngay sau dòng `data_store.insert(transition)` ([train_rlpd.py:198](../examples/train_rlpd.py#L198)).
- Muốn kiểm size hai buffer khi resume: ngay sau khi load, log `len(replay_buffer)`/`len(demo_buffer)` ([train_rlpd.py:466-493](../examples/train_rlpd.py#L466-L493)).
- Muốn đổi tỉ lệ 50/50: chỉnh `batch_size // 2` ở [train_rlpd.py:291,298](../examples/train_rlpd.py#L291-L298) (giữ tổng = `config.batch_size`).
- Muốn ngưỡng classifier khắt khe/lỏng hơn: đổi `0.85` và `0.04` ở [config.py:126](../examples/experiments/ram_insertion/config.py#L126). **Khuyến nghị** thu thêm classifier data trước khi nới ngưỡng.

---

## 9. Cấu trúc mạng Actor – Critic

RAM insertion dùng `setup_mode = "single-arm-fixed-gripper"` → khởi tạo qua [`make_sac_pixel_agent`](../serl_launcher/serl_launcher/utils/launcher.py#L50-L92) → bên trong gọi [`SACAgent.create_pixels`](../serl_launcher/serl_launcher/agents/continuous/sac.py#L434-L549). Toàn bộ params actor + critic + temperature nằm trong **một `TrainState` duy nhất** (`agent.state.params`), apply qua tên: `name="actor"`, `name="critic"`, `name="temperature"`.

### 9.1. Khối dùng chung — Encoder ảnh + proprio

**Encoder ảnh** (cho `encoder_type = "resnet-pretrained"`, mặc định của RAM insertion):

- `pretrained_encoder` = **ResNetV1-10** (`stage_sizes=(1,1,1,1)`, block `ResNetBlock`) với cờ `pre_pooling=True` ⇒ **frozen, không tính grad** ([resnet_v1.py:386-388](../serl_launcher/serl_launcher/vision/resnet_v1.py#L386-L388), [resnet_v1.py:287-289](../serl_launcher/serl_launcher/vision/resnet_v1.py#L287-L289)). Trọng số nạp từ ImageNet-1K (file `~/.serl/resnet10_params.pkl`).
- Mỗi `image_key` (`wrist_1`, `wrist_2`) có một `PreTrainedResNetEncoder` riêng (`encoder_wrist_1`, `encoder_wrist_2`) bọc cùng `pretrained_encoder` này ([resnet_v1.py:327-379](../serl_launcher/serl_launcher/vision/resnet_v1.py#L327-L379)).
- Sau ResNet: `SpatialLearnedEmbeddings(num_features=8)` → `Dropout(0.1)` → `Dense(256)` → `LayerNorm` → `tanh` → vector 256-D *cho mỗi camera*.

**`EncodingWrapper`** ([encoding.py](../serl_launcher/serl_launcher/common/encoding.py)) gom mọi modality:

```
images {wrist_1, wrist_2}: (B, T=1, H, W, C)
    │  rearrange  "B T H W C -> B H W (T C)"
    ▼
[encoder_wrist_1] → 256-D ─┐
[encoder_wrist_2] → 256-D ─┼─► concat axis=-1 ──► 512-D
                           │
state (proprio, 20-D):     │
  Dense(64) → LayerNorm → tanh → 64-D ─►─────────┘
                                                  │
                                          concat = 576-D  ──►  encoded
```

Vector `encoded` (576-D) là **đầu vào chung** cho cả actor và critic. Lưu ý:
- Encoder dùng cho actor luôn được gọi với `stop_gradient=True` ([actor_critic_nets.py:135](../serl_launcher/serl_launcher/networks/actor_critic_nets.py#L135)) ⇒ gradient của actor không thấm xuống ResNet/spatial embed; chỉ critic mới tinh chỉnh các lớp này.
- Tuy là cùng một `EncodingWrapper` instance, nó được đăng ký hai lần dưới tên `critic` và `actor` ([sac.py:508-511](../serl_launcher/serl_launcher/agents/continuous/sac.py#L508-L511)) nên Flax sinh hai bộ params độc lập.

### 9.2. Actor (Policy) — `Policy` head

[`Policy`](../serl_launcher/serl_launcher/networks/actor_critic_nets.py#L117-L181) (`name="actor"`):

```
encoded (576-D)
    │
    ▼ MLP(hidden_dims=[256, 256], activations=tanh, layer_norm=True, activate_final=True)
       Dense(256) → LayerNorm → tanh
       Dense(256) → LayerNorm → tanh                ← outputs (256-D)
    │
    ├─► Dense(action_dim=6)             → means
    └─► Dense(action_dim=6)             → log_stds  (vì std_parameterization="exp")
                                          stds = exp(log_stds), clip [1e-5, 5] × sqrt(temp)
    │
    ▼
TanhMultivariateNormalDiag(loc=means, scale_diag=stds)
    └── sample: a = tanh(z),  z ~ N(means, diag(stds²))  ∈ (-1, 1)^6
```

Vì `action_dim = 6` (sau `GripperCloseEnv`), policy chỉ output **6 chiều: Δx, Δy, Δz, Δroll, Δpitch, Δyaw**. Khi `sample_actions(argmax=True)` ở chế độ eval, lấy luôn `tanh(means)`.

### 9.3. Critic — ensemble 2× Q-network

Critic được "ensemblize" bằng `nn.vmap` ([actor_critic_nets.py:99-115](../serl_launcher/serl_launcher/networks/actor_critic_nets.py#L99-L115)) — `critic_ensemble_size = 2`. Tên module Flax: `critic` → `critic_ensemble` (bên trong là 2 bản sao Q-net).

[`Critic`](../serl_launcher/serl_launcher/networks/actor_critic_nets.py#L44-L68) (mỗi bản trong ensemble, `name="critic_ensemble"`):

```
encoded (576-D)  +  actions (6-D)
    │   concat axis=-1
    ▼
inputs (582-D)
    │
    ▼ MLP(hidden_dims=[256, 256], activations=tanh, layer_norm=True, activate_final=True)
       Dense(256) → LayerNorm → tanh
       Dense(256) → LayerNorm → tanh
    │
    ▼ Dense(1) → squeeze
   Q(s, a) ∈ ℝ
```

Sau khi `vmap`: output là `(2, batch)` — hai Q-value song song. SAC dùng `min` của 2 head để giảm overestimation. Có một bản **target critic** với cùng kiến trúc và params (`state.target_params`) được EMA-update.

### 9.4. Temperature (entropy coefficient)

`temperature_def = GeqLagrangeMultiplier(init_value=1e-2, constraint_type="geq")` (`name="temperature"`) — một scalar α học theo gradient để duy trì entropy mục tiêu. Không có lớp ẩn nào, chỉ một tham số.

### 9.5. Sơ đồ tổng — End-to-end forward

```
                 ┌─────────────── observations ───────────────┐
                 │  wrist_1 (T,H,W,C)  wrist_2 (T,H,W,C)      │
                 │            state (T, 20)                   │
                 └─┬─────────────────────────────────────────┬─┘
                   │                                         │
                   ▼                                         ▼
        ┌──────── batched_random_crop (data aug, train)─────┐
        │   (chỉ áp lên images, không đụng state)           │
        └────────┬─────────────────────────────────────────┬┘
                 │                                         │
   (frozen)  ResNetV1-10 ──► SpatialLearnedEmbeddings(8)   │
                 │           Dropout(0.1) → Dense(256)     │
                 │           → LayerNorm → tanh            │
                 │   [riêng cho từng camera]               │
                 ▼                                         │
       wrist_1: 256-D  wrist_2: 256-D                      │
                 │                                         │
                 └──► concat ──► 512-D                     │
                                                           │
                       state (20-D) ─► Dense(64) ─► LayerNorm ─► tanh ─► 64-D
                                                           │
                                  ────► concat ────► encoded 576-D ◄────
                                                           │
                ┌──────────────────────────┬───────────────┴──────────┐
                ▼                          ▼                          ▼
         ACTOR (stop_grad encoder)   CRITIC (train encoder)      TEMPERATURE
                │                          │                          │
   MLP[256,256]+LN+tanh             concat actions (6)              scalar α
                │                          │                          │
   Dense(6)→means                  MLP[256,256]+LN+tanh                │
   Dense(6)→log_stds → exp → clip          │                           │
                │                  Dense(1)→squeeze                    │
                ▼                          │                           │
      Tanh(MVN(means, stds))               ▼                           │
                │                  Q1, Q2  (vmap ensemble=2)           │
                ▼                          │                           │
            action ∈ (-1, 1)^6     min(Q1, Q2) cho target              │
                                                                       │
   Loss SAC = critic_loss(Q1,Q2; target = r + γ·mask·(min(Q'1,Q'2) − α·logπ))
            + actor_loss(α·logπ − min(Q1,Q2))
            + temp_loss(α·(target_entropy − E[logπ]))                  ◄┘
```

### 9.6. Số tham số tham khảo

- **ResNet-10 backbone**: ~5M params (frozen, pretrained ImageNet). Không vào optimizer của RL nhưng vẫn nằm trong `state.params`.
- **Spatial embedding + bottleneck/camera**: `H×W×C×8` (kernel) + `C·8 → 256` + LayerNorm. Phụ thuộc kích thước feature map sau ResNet (khoảng 10×10×512 với ảnh crop ~300×750 sau resize).
- **MLP actor/critic**: mỗi MLP `(in_dim → 256 → 256)` ≈ 0.2M params. Critic ×2 (ensemble) ×2 (online + target).
- **Proprio**: `20 → 64` ≈ 1.3K params.

Toàn bộ params actor + critic (không tính ResNet frozen) ≲ 2M — đủ nhẹ để train trên 1 GPU.

### 9.7. Khác biệt khi đổi `setup_mode`

| setup_mode | Có grasp critic? | Action dim | File agent |
|---|---|---|---|
| `single-arm-fixed-gripper` (RAM insertion) | Không | 6 | [sac.py](../serl_launcher/serl_launcher/agents/continuous/sac.py) |
| `single-arm-learned-gripper` (USB) | Có (`GraspCritic`, out_dim=3) | 7 | [sac_hybrid_single.py](../serl_launcher/serl_launcher/agents/continuous/sac_hybrid_single.py) |
| `dual-arm-*` | Tuỳ | 12–14 | [sac_hybrid_dual.py](../serl_launcher/serl_launcher/agents/continuous/sac_hybrid_dual.py) |

`GraspCritic` ([actor_critic_nets.py:71-96](../serl_launcher/serl_launcher/networks/actor_critic_nets.py#L71-L96)) là head **discrete Q** (Dense → out_dim=3: open / hold / close) chạy song song với continuous critic và dùng grasp_penalty trong transition. RAM insertion **không** dùng head này.

---

## 10. Tham chiếu nhanh tới các file

| Mục đích | File |
|---|---|
| Hyperparams chung | [examples/experiments/config.py](../examples/experiments/config.py) |
| Cấu hình task & env | [examples/experiments/ram_insertion/config.py](../examples/experiments/ram_insertion/config.py) |
| Env wrapper riêng RAM | [examples/experiments/ram_insertion/wrapper.py](../examples/experiments/ram_insertion/wrapper.py) |
| Vòng lặp actor/learner | [examples/train_rlpd.py](../examples/train_rlpd.py) |
| Reward classifier (load) | [serl_launcher/serl_launcher/networks/reward_classifier.py](../serl_launcher/serl_launcher/networks/reward_classifier.py) |
| Train reward classifier | [examples/train_reward_classifier.py](../examples/train_reward_classifier.py) |
| Wrapper reward + intervention | [serl_robot_infra/franka_env/envs/wrappers.py](../serl_robot_infra/franka_env/envs/wrappers.py) |
| Buffer (memory-efficient) | [serl_launcher/serl_launcher/data/memory_efficient_replay_buffer.py](../serl_launcher/serl_launcher/data/memory_efficient_replay_buffer.py) |
| Data store wrapper (lock + agentlace) | [serl_launcher/serl_launcher/data/data_store.py](../serl_launcher/serl_launcher/data/data_store.py) |
| Thu demo người | [examples/record_demos.py](../examples/record_demos.py) |
| Thu data classifier | [examples/record_success_fail.py](../examples/record_success_fail.py) |
